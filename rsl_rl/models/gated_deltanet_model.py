# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import copy
import torch
import torch.nn as nn
from tensordict import TensorDict

from rsl_rl.models.mlp_model import MLPModel
from rsl_rl.modules import GatedDeltaNet, HiddenState


class GatedDeltaNetModel(MLPModel):
    """Gated DeltaNet-based neural model.

    This model uses a :class:`~rsl_rl.modules.GatedDeltaNet` recurrent module to process 1D observation groups before
    passing the resulting latent to an MLP. It is an alternative to :class:`~rsl_rl.models.RNNModel` for partially
    observable settings, replacing the GRU/LSTM memory with a pure-PyTorch variant based on the gated delta rule of
    Yang et al., "Gated Delta Networks: Improving Mamba2 with Delta Rule" (arXiv:2412.06464); it is not a reproduction
    of the paper's full architecture or training recipe. Observations can be normalized before being passed to the
    recurrent module. The output of the model can be either deterministic or stochastic, in which case a
    distribution module is used to sample the outputs.

    The recurrent memory is carried explicitly through the same hidden-state interface as the RNN model, so the
    model works with the existing PPO rollout storage, per-environment resets, and truncated backpropagation without
    changes to the algorithm. Like :class:`~rsl_rl.models.RNNModel`, batched policy updates require at least two
    steps per environment (``num_steps_per_env >= 2``); single-step rollouts are not supported by the shared
    recurrent storage and latent-squeezing semantics. Call :meth:`reset` before moving the model to another device
    or dtype so the carried state does not keep its old device/dtype.

    Overhead: the recurrent module is a sequential per-step Python scan without chunked or fused kernels, so
    training throughput is lower than the fused GRU/LSTM path, and the per-environment hidden state holds
    ``gdn_num_heads * head_k_dim * head_v_dim`` floats per layer, more than a GRU hidden vector. JIT export relies
    on ``torch.jit.script``, which is removed in torch 2.16; ONNX and ``torch.export`` paths do not.
    """

    is_recurrent: bool = True
    """Whether the model contains a recurrent module."""

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        network_cfg: dict | None = None,
        distribution_cfg: dict | None = None,
        gdn_hidden_dim: int = 256,
        gdn_num_layers: int = 1,
        gdn_num_heads: int = 4,
        gdn_head_k_dim: int | None = None,
    ) -> None:
        """Initialize the Gated DeltaNet-based model.

        Args:
            obs: Observation Dictionary.
            obs_groups: Dictionary mapping observation sets to lists of observation groups.
            obs_set: Observation set to use for this model (e.g., "actor" or "critic").
            output_dim: Dimension of the output.
            hidden_dims: Hidden dimensions of the MLP.
            activation: Activation function of the MLP.
            obs_normalization: Whether to normalize the observations before feeding them to the MLP.
            network_cfg: Configuration dictionary for the network after the recurrent module. ``None`` uses the
                default MLP.
            distribution_cfg: Configuration dictionary for the output distribution.
            gdn_hidden_dim: Output dimension of the recurrent module, equal to its total value width.
            gdn_num_layers: Number of stacked Gated DeltaNet layers.
            gdn_num_heads: Number of memory heads per layer. Must divide ``gdn_hidden_dim``.
            gdn_head_k_dim: Key/query dimension per head. Defaults to ``gdn_hidden_dim // gdn_num_heads``.
        """
        self.latent_dim = gdn_hidden_dim

        # Initialize the parent MLP model
        super().__init__(
            obs,
            obs_groups,
            obs_set,
            output_dim,
            hidden_dims,
            activation,
            obs_normalization,
            network_cfg,
            distribution_cfg,
        )

        # Gated DeltaNet
        self.gdn = GatedDeltaNet(self.obs_dim, gdn_hidden_dim, gdn_num_layers, gdn_num_heads, gdn_head_k_dim)

    def get_latent(
        self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: HiddenState = None
    ) -> torch.Tensor:
        """Build the model latent by passing normalized observation groups through the Gated DeltaNet."""
        # Extract and concatenate observation groups and normalize
        latent = super().get_latent(obs)
        # Pass through the Gated DeltaNet
        latent = self.gdn(latent, masks, hidden_state).squeeze(0)
        return latent

    def reset(self, dones: torch.Tensor | None = None, hidden_state: HiddenState = None) -> None:
        """Reset the recurrent hidden state of the Gated DeltaNet."""
        self.gdn.reset(dones, hidden_state)

    def get_hidden_state(self) -> HiddenState:
        """Return the recurrent hidden state of the Gated DeltaNet."""
        return self.gdn.hidden_state  # type: ignore

    def detach_hidden_state(self, dones: torch.Tensor | None = None) -> None:
        """Detach the recurrent hidden state for truncated backpropagation."""
        self.gdn.detach_hidden_state(dones)

    def as_jit(self) -> nn.Module:
        """Return a version of the model compatible with Torch JIT export."""
        return _TorchGatedDeltaNetModel(self)

    def as_onnx(self) -> nn.Module:
        """Return a version of the model compatible with ONNX export."""
        return _OnnxGatedDeltaNetModel(self)

    def _get_latent_dim(self) -> int:
        """Return the latent dimensionality consumed by the MLP head."""
        return self.latent_dim


class _TorchGatedDeltaNetModel(nn.Module):
    """Exportable Gated DeltaNet model for JIT."""

    def __init__(self, model: GatedDeltaNetModel) -> None:
        """Create a TorchScript-friendly copy of a GatedDeltaNetModel."""
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.gdn = copy.deepcopy(model.gdn.core)  # Access the scriptable core to avoid wrapper logic during export
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.register_buffer(
            "hidden_state",
            self.gdn.layers[0].q_proj.weight.new_zeros((self.gdn.num_layers, 1, self.gdn.state_dim)),  # type: ignore
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run one Gated DeltaNet inference step and update the hidden state."""
        x = self.obs_normalizer(x)
        out, state = self.gdn(x, self.hidden_state)
        self.hidden_state[:] = state  # type: ignore
        out = self.mlp(out)
        return self.deterministic_output(out)

    @torch.jit.export
    def reset(self) -> None:
        """Reset exported Gated DeltaNet hidden states to zeros."""
        self.hidden_state[:] = 0.0  # type: ignore


class _OnnxGatedDeltaNetModel(nn.Module):
    """Exportable Gated DeltaNet model for ONNX."""

    is_recurrent: bool = True

    def __init__(self, model: GatedDeltaNetModel) -> None:
        """Create an ONNX-export wrapper around a GatedDeltaNetModel."""
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        self.gdn = copy.deepcopy(model.gdn.core)  # Access the scriptable core to avoid wrapper logic during export
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.input_size = model.obs_dim
        self.num_layers = model.gdn.num_layers
        self.state_dim = model.gdn.state_dim

    def forward(self, obs: torch.Tensor, s_in: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run deterministic inference for ONNX export."""
        x = self.obs_normalizer(obs)
        out, s_out = self.gdn(x, s_in)
        out = self.mlp(out)
        out = self.deterministic_output(out)
        return out, s_out

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return representative dummy inputs for ONNX tracing."""
        obs = self.gdn.layers[0].q_proj.weight.new_zeros(1, self.input_size)  # type: ignore
        s_in = self.gdn.layers[0].q_proj.weight.new_zeros(self.num_layers, 1, self.state_dim)  # type: ignore
        return (obs, s_in)

    @property
    def input_names(self) -> list[str]:
        """ONNX input tensor names."""
        return ["obs", "s_in"]

    @property
    def output_names(self) -> list[str]:
        """ONNX output tensor names."""
        return ["actions", "s_out"]
