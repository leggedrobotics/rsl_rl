# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import torch.nn as nn

from rsl_rl.modules.rnn import HiddenState
from rsl_rl.utils import unpad_trajectories


class GatedDeltaNet(nn.Module):
    r"""Gated DeltaNet recurrent module.

    A pure-PyTorch variant based on the gated delta rule of Yang et al., "Gated Delta Networks: Improving Mamba2
    with Delta Rule" (arXiv:2412.06464); it is not a reproduction of the paper's full architecture or training
    recipe. Each head maintains a matrix-valued memory :math:`S_t \in \mathbb{R}^{d_k \times d_v}` updated by

    .. math::
        S_t = \alpha_t (I - \beta_t k_t k_t^T) S_{t-1} + \beta_t k_t v_t^T, \qquad o_t = S_t^T q_t

    where :math:`\alpha_t \in (0, 1)` is a data-dependent gated forget factor (Mamba2-style discretization),
    :math:`\beta_t \in (0, 1)` is a data-dependent delta-rule write strength, and :math:`k_t` is L2-normalized
    with the norm floored at 1e-6, so :math:`\|k_t\| \le 1`. The readout is RMS-normalized per head, multiplied
    with a SiLU output gate, and projected back to the hidden dimension.

    Stability properties, distinguished carefully:

    - For a single head with identical current-step inputs, the linear part of the update,
      :math:`\alpha_t (I - \beta_t k_t k_t^T)`, is symmetric with eigenvalue
      :math:`\alpha_t (1 - \beta_t \|k_t\|^2)` along :math:`k_t` and :math:`\alpha_t` in the orthogonal
      directions, all of magnitude at most :math:`\alpha_t < 1`. Its spectral norm is therefore at most
      :math:`\alpha_t`, and the Frobenius norm of the difference between two memories driven by the same
      input is at most :math:`\alpha_t` times its previous value. This is a per-step, per-head statement
      about the linear update; it is not a global contraction claim for the full multi-layer network with
      its normalization, gating, and residual connections.
    - This per-step contraction does not imply bounded memory for arbitrary inputs. With unbounded values
      :math:`v_t` the memory can grow without bound; e.g. the scalar case :math:`k = 1`,
      :math:`\alpha = \beta = 0.5`, :math:`v_t = t` gives :math:`S_t = 0.25 S_{t-1} + 0.5 t`, which grows
      linearly.
    - A sufficient condition for a uniform bound is :math:`\|v_t\| \le V` and :math:`\alpha_t \le \rho < 1`
      for all steps, under which
      :math:`\|S_t\|_F \le \rho^t \|S_0\|_F + V (1 - \rho^t) / (1 - \rho) \le \rho^t \|S_0\|_F + V / (1 - \rho)`.
      The condition is not necessary: bounded memory can persist even as :math:`\alpha_t \to 1`, e.g. the
      scalar case :math:`k = v = 1`, :math:`\beta = 1/2`, :math:`\alpha_t = 1 / (1 + e^{-t})` keeps
      :math:`S_t \in [0, 1]` from zero initialization.

    These statements are in exact arithmetic; floating-point rounding is not covered by them.

    The module exposes the same interface as :class:`~rsl_rl.modules.RNN`: internal hidden-state storage for
    rollout inference, explicit hidden states and trajectory masks for batched policy updates, per-environment
    resets on done, and hidden-state detachment for truncated backpropagation.

    The hidden state is a single tensor of shape ``[num_layers, num_envs, state_dim]`` with
    ``state_dim = num_heads * head_k_dim * head_v_dim``, matching the GRU convention expected by
    :class:`~rsl_rl.storage.RolloutStorage`. Internally it is reshaped to
    ``[num_layers, num_envs, num_heads, head_k_dim, head_v_dim]``. States are initialized to zeros. The hidden
    state is a plain attribute: call :meth:`reset` before moving the module to another device or dtype (e.g.
    ``.double()``), otherwise an existing state keeps its old device and dtype.

    Precision: under mixed precision (e.g. CPU bfloat16 autocast with float32 weights) the projections run in
    bfloat16 while ``A_log`` and ``dt_bias`` remain float32, so the decay factor and the memory update are
    promoted to float32. The recurrence is mixed precision, not uniformly bfloat16, and the stored state is
    kept in the module parameter dtype.

    Overhead: the recurrence is a sequential per-step Python scan without chunked or fused kernels, so training
    throughput is lower than the fused GRU/LSTM path, and the per-environment memory holds
    ``num_heads * head_k_dim * head_v_dim`` floats per layer, more than a GRU hidden vector.
    """

    def __init__(
        self,
        input_size: int,
        hidden_dim: int = 256,
        num_layers: int = 1,
        num_heads: int = 4,
        head_k_dim: int | None = None,
    ) -> None:
        """Initialize the Gated DeltaNet module.

        Args:
            input_size: Dimension of the input features.
            hidden_dim: Output dimension of each layer, equal to the total value width ``num_heads * head_v_dim``.
            num_layers: Number of stacked layers. Layers after the first use residual connections.
            num_heads: Number of independent memory heads per layer. Must divide ``hidden_dim``, which must be
                at least ``num_heads``.
            head_k_dim: Key/query dimension per head. Defaults to ``head_v_dim = hidden_dim // num_heads``.
        """
        super().__init__()
        if num_layers < 1 or num_heads < 1 or hidden_dim < num_heads or hidden_dim % num_heads != 0:
            raise ValueError(
                "num_layers and num_heads must be positive, num_heads must divide hidden_dim, "
                "and hidden_dim must be at least num_heads."
            )
        head_v_dim = hidden_dim // num_heads
        head_k_dim = head_k_dim if head_k_dim is not None else head_v_dim
        if head_k_dim < 1:
            raise ValueError("head_k_dim must be positive.")
        self.input_size = input_size
        self.hidden_dim = hidden_dim
        self.core = _GatedDeltaNetCore(input_size, hidden_dim, num_layers, num_heads, head_k_dim, head_v_dim)
        self.hidden_state: HiddenState = None

    @property
    def num_layers(self) -> int:
        """Number of stacked layers."""
        return self.core.num_layers

    @property
    def num_heads(self) -> int:
        """Number of memory heads per layer."""
        return self.core.num_heads

    @property
    def head_k_dim(self) -> int:
        """Key/query dimension per head."""
        return self.core.head_k_dim

    @property
    def head_v_dim(self) -> int:
        """Value dimension per head."""
        return self.core.head_v_dim

    @property
    def state_dim(self) -> int:
        """Flattened per-environment memory width ``num_heads * head_k_dim * head_v_dim``."""
        return self.core.state_dim

    @property
    def layers(self) -> nn.ModuleList:
        """The per-layer cells, in stack order."""
        return self.core.layers

    def forward(
        self,
        input: torch.Tensor,
        masks: torch.Tensor | None = None,
        hidden_state: HiddenState = None,
    ) -> torch.Tensor:
        """Run recurrent inference in rollout mode or batched update mode.

        Args:
            input: Input features of shape ``[num_envs, input_size]`` in rollout mode or padded trajectories of
                shape ``[time, num_trajectories, input_size]`` in batched update mode.
            masks: Trajectory masks of shape ``[time, num_trajectories]``. Selects batched update mode. Padded steps
                do not modify the memory and produce zero outputs, which are removed before returning.
            hidden_state: Initial memory of shape ``[num_layers, num_trajectories, state_dim]``, required in batched
                update mode.

        Returns:
            Rollout mode: outputs of shape ``[1, num_envs, hidden_dim]``, updating the internal hidden state.
            Batched update mode: unpadded outputs of shape ``[time, num_envs, hidden_dim]``. The internal hidden
            state is not modified.
        """
        if masks is not None:
            if hidden_state is None:
                raise ValueError("Hidden states not passed to GatedDeltaNet module during policy update")
            state: torch.Tensor = hidden_state  # type: ignore
            outputs = []
            for t in range(input.shape[0]):
                out, new_state = self.core(input[t], state)
                valid = masks[t].bool()
                state = torch.where(valid[None, :, None], new_state, state)
                outputs.append(torch.where(valid[:, None], out, torch.zeros_like(out)))
            return unpad_trajectories(torch.stack(outputs), masks)
        if self.hidden_state is None:
            state = input.new_zeros(self.num_layers, input.shape[0], self.state_dim)
        else:
            state = self.hidden_state  # type: ignore
        out, new_state = self.core(input, state)
        self.hidden_state = new_state.to(dtype=next(self.core.parameters()).dtype)
        return out.unsqueeze(0)

    def step(self, x: torch.Tensor, hidden_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run a single recurrent step with explicit memory, suitable for export.

        Args:
            x: Input features of shape ``[batch, input_size]``.
            hidden_state: Memory of shape ``[num_layers, batch, state_dim]``.

        Returns:
            Outputs of shape ``[batch, hidden_dim]`` and updated memory of shape ``[num_layers, batch, state_dim]``.
        """
        return self.core(x, hidden_state)

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        """Reset hidden states for all or done environments."""
        if dones is None:
            self.hidden_state = hidden_state
        elif self.hidden_state is not None:
            if hidden_state is None:
                self.hidden_state[..., dones == 1, :] = 0.0  # type: ignore
            else:
                raise NotImplementedError(
                    "Resetting the hidden state of done environments with a custom hidden state is not implemented"
                )

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Detach hidden states for all or done environments from the computation graph."""
        if self.hidden_state is not None:
            if dones is None:
                self.hidden_state = self.hidden_state.detach()  # type: ignore
            else:
                self.hidden_state[..., dones == 1, :] = self.hidden_state[..., dones == 1, :].detach()  # type: ignore


class _GatedDeltaNetCore(nn.Module):
    """Scriptable single-step core of the Gated DeltaNet.

    Separated from :class:`GatedDeltaNet` so that export wrappers can script the step without the Python-only
    rollout and trajectory-batch logic, mirroring how the RNN export wrappers copy the underlying torch RNN.
    """

    def __init__(
        self, input_size: int, hidden_dim: int, num_layers: int, num_heads: int, head_k_dim: int, head_v_dim: int
    ) -> None:
        """Initialize the stacked gated delta rule cells."""
        super().__init__()
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.state_dim = num_heads * head_k_dim * head_v_dim
        self.layers = nn.ModuleList([
            _GatedDeltaNetCell(
                input_size if layer == 0 else hidden_dim,
                hidden_dim,
                num_heads,
                head_k_dim,
                head_v_dim,
            )
            for layer in range(num_layers)
        ])

    def forward(self, x: torch.Tensor, hidden_state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one recurrent step with explicit flattened memory."""
        batch_size = x.shape[0]
        state = hidden_state.reshape(self.num_layers, batch_size, self.num_heads, self.head_k_dim, self.head_v_dim)
        new_states = hidden_state.new_zeros(0, batch_size, self.num_heads, self.head_k_dim, self.head_v_dim)
        for layer, cell in enumerate(self.layers):
            out, layer_state = cell(x, state[layer])
            if layer > 0:
                out = out + x
            x = out
            new_states = torch.cat((new_states, layer_state.unsqueeze(0)), dim=0)
        return x, new_states.reshape(self.num_layers, batch_size, self.state_dim)


class _GatedDeltaNetCell(nn.Module):
    """Single Gated DeltaNet layer with per-head matrix memory."""

    def __init__(self, input_dim: int, output_dim: int, num_heads: int, head_k_dim: int, head_v_dim: int) -> None:
        """Initialize projections, gates, and per-head normalization for one layer."""
        super().__init__()
        self.num_heads = num_heads
        self.head_k_dim = head_k_dim
        self.head_v_dim = head_v_dim
        self.scale = head_k_dim**-0.5
        self.q_proj = nn.Linear(input_dim, num_heads * head_k_dim)
        self.k_proj = nn.Linear(input_dim, num_heads * head_k_dim)
        self.v_proj = nn.Linear(input_dim, num_heads * head_v_dim)
        self.beta_proj = nn.Linear(input_dim, num_heads)
        self.dt_proj = nn.Linear(input_dim, num_heads)
        self.gate_proj = nn.Linear(input_dim, num_heads * head_v_dim)
        self.out_proj = nn.Linear(num_heads * head_v_dim, output_dim)
        self.A_log = nn.Parameter(torch.log(torch.empty(num_heads).uniform_(1.0, 16.0)))
        self.dt_bias = nn.Parameter(torch.log(torch.expm1(torch.empty(num_heads).uniform_(0.001, 0.1))))
        self.norm_weight = nn.Parameter(torch.ones(head_v_dim))

    def forward(self, x: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply the gated delta rule to one batch of inputs and per-head memories."""
        batch_size = x.shape[0]
        q = self.q_proj(x).view(batch_size, self.num_heads, self.head_k_dim) * self.scale
        k = torch.nn.functional.normalize(
            self.k_proj(x).view(batch_size, self.num_heads, self.head_k_dim), dim=-1, eps=1e-6
        )
        v = self.v_proj(x).view(batch_size, self.num_heads, self.head_v_dim)
        state = state.to(q.dtype)
        beta = torch.sigmoid(self.beta_proj(x))
        alpha = torch.exp(-torch.exp(self.A_log) * torch.nn.functional.softplus(self.dt_proj(x) + self.dt_bias))
        state = alpha.unsqueeze(-1).unsqueeze(-1) * state
        kv_mem = (state * k.unsqueeze(-1)).sum(dim=-2)
        state = state + beta.unsqueeze(-1).unsqueeze(-1) * k.unsqueeze(-1) * (v - kv_mem).unsqueeze(-2)
        o = (state * q.unsqueeze(-1)).sum(dim=-2)
        o = o * torch.rsqrt(o.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * self.norm_weight
        o = o * torch.nn.functional.silu(self.gate_proj(x).view(batch_size, self.num_heads, self.head_v_dim))
        return self.out_proj(o.reshape(batch_size, self.num_heads * self.head_v_dim)), state
