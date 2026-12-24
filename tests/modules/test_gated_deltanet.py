# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the GatedDeltaNet module."""

from __future__ import annotations

import copy
import torch

import pytest

from rsl_rl.modules import GatedDeltaNet
from rsl_rl.utils import split_and_pad_trajectories

INPUT_SIZE = 6
HIDDEN_DIM = 16
NUM_HEADS = 4
NUM_ENVS = 3


def _make_module(num_layers: int = 1, dtype: torch.dtype = torch.float64) -> GatedDeltaNet:
    """Create a small GatedDeltaNet module in the given dtype."""
    torch.manual_seed(0)
    module = GatedDeltaNet(INPUT_SIZE, HIDDEN_DIM, num_layers, NUM_HEADS)
    return module.to(dtype=dtype)


def _reference_scan(
    module: GatedDeltaNet,
    inputs: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    dones: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent per-env, per-head reference of the gated delta rule using explicit matrix operations.

    Args:
        module: Module whose parameters are used.
        inputs: Sequence of shape ``[time, batch, input_size]``.
        initial_state: Optional flattened initial memory ``[num_layers, batch, state_dim]``.
        dones: Optional done flags ``[time, batch]``. Memory is zeroed after a done step, matching episode resets.

    Returns:
        Outputs ``[time, batch, hidden_dim]`` and final flattened memory ``[num_layers, batch, state_dim]``.
    """
    num_layers, num_heads = module.num_layers, module.num_heads
    dk, dv = module.head_k_dim, module.head_v_dim
    time, batch = inputs.shape[0], inputs.shape[1]
    states = torch.zeros(num_layers, batch, num_heads, dk, dv, dtype=inputs.dtype)
    if initial_state is not None:
        states = initial_state.reshape(states.shape).clone()
    outputs = []
    for t in range(time):
        step_outputs = []
        for b in range(batch):
            x = inputs[t, b]
            for layer in range(num_layers):
                cell = module.layers[layer]
                q = (cell.q_proj.weight @ x + cell.q_proj.bias).view(num_heads, dk) * (dk**-0.5)
                k = (cell.k_proj.weight @ x + cell.k_proj.bias).view(num_heads, dk)
                k = k / k.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                v = (cell.v_proj.weight @ x + cell.v_proj.bias).view(num_heads, dv)
                beta = torch.sigmoid(cell.beta_proj.weight @ x + cell.beta_proj.bias)
                dt = cell.dt_proj.weight @ x + cell.dt_proj.bias + cell.dt_bias
                alpha = torch.exp(-torch.exp(cell.A_log) * torch.nn.functional.softplus(dt))
                gate = (cell.gate_proj.weight @ x + cell.gate_proj.bias).view(num_heads, dv)
                head_outputs = []
                for h in range(num_heads):
                    memory = alpha[h] * states[layer, b, h]
                    memory = memory + beta[h] * torch.outer(k[h], v[h] - k[h] @ memory)
                    states[layer, b, h] = memory
                    o = memory.transpose(0, 1) @ q[h]
                    o = o / torch.sqrt(o.pow(2).mean() + 1e-6) * cell.norm_weight
                    head_outputs.append(o * (gate[h] * torch.sigmoid(gate[h])))
                out = cell.out_proj.weight @ torch.cat(head_outputs) + cell.out_proj.bias
                if layer > 0:
                    out = out + x
                x = out
            step_outputs.append(x)
        outputs.append(torch.stack(step_outputs))
        if dones is not None:
            for b in range(batch):
                if dones[t, b] == 1:
                    states[:, b] = 0.0
    return torch.stack(outputs), states.reshape(num_layers, batch, module.state_dim)


class TestReferenceParity:
    """Tests against an independent small-tensor reference recurrence."""

    @pytest.mark.parametrize("num_layers", [1, 2])
    def test_step_matches_reference(self, num_layers: int) -> None:
        """A single explicit-state step must match the reference update and readout."""
        module = _make_module(num_layers)
        x = torch.randn(NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        state = torch.randn(num_layers, NUM_ENVS, module.state_dim, dtype=torch.float64) * 0.1
        out, new_state = module.step(x, state)
        ref_out, ref_state = _reference_scan(module, x.unsqueeze(0), state)
        torch.testing.assert_close(out, ref_out[0])
        torch.testing.assert_close(new_state, ref_state)

    @pytest.mark.parametrize("num_layers", [1, 2])
    def test_sequence_matches_reference(self, num_layers: int) -> None:
        """Rollout-mode recurrence over a sequence must match the reference scan."""
        module = _make_module(num_layers)
        inputs = torch.randn(8, NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        module.reset()
        outputs = torch.cat([module(inputs[t]) for t in range(inputs.shape[0])])
        ref_out, ref_state = _reference_scan(module, inputs)
        torch.testing.assert_close(outputs, ref_out)
        torch.testing.assert_close(module.hidden_state, ref_state)

    def test_zero_initial_state_matches_fresh_start(self) -> None:
        """Explicit zero memory must equal the lazily initialized rollout state."""
        module = _make_module()
        x = torch.randn(NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        module.reset()
        out_fresh = module(x)
        module.reset()
        out_zero, _ = module.step(x, torch.zeros(module.num_layers, NUM_ENVS, module.state_dim, dtype=torch.float64))
        torch.testing.assert_close(out_fresh[0], out_zero)


class TestBatchMode:
    """Tests for padded trajectory batches with masks and explicit initial states."""

    def test_batch_matches_stepwise_scan(self) -> None:
        """Batched forward over unmasked trajectories must equal stepwise state carrying."""
        module = _make_module(num_layers=2)
        inputs = torch.randn(6, NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        masks = torch.ones(6, NUM_ENVS, dtype=torch.bool)
        h0 = torch.zeros(module.num_layers, NUM_ENVS, module.state_dim, dtype=torch.float64)
        out_batch = module(inputs, masks=masks, hidden_state=h0)
        module.reset()
        out_steps = torch.cat([module(inputs[t]) for t in range(inputs.shape[0])])
        torch.testing.assert_close(out_batch, out_steps)

    def test_variable_length_masks_match_independent_trajectories(self) -> None:
        """Padded trajectories split at dones must reproduce independent per-trajectory scans."""
        module = _make_module(num_layers=2)
        inputs = torch.randn(8, NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        dones = torch.zeros(8, NUM_ENVS, 1, dtype=torch.float64)
        dones[2, 0] = 1
        dones[5, 1] = 1
        dones[4, 2] = 1
        padded, masks = split_and_pad_trajectories(inputs, dones)
        h0 = torch.zeros(module.num_layers, padded.shape[1], module.state_dim, dtype=torch.float64)
        out_batch = module(padded, masks=masks, hidden_state=h0)
        ref_out, _ = _reference_scan(module, inputs, dones=dones.squeeze(-1))
        torch.testing.assert_close(out_batch, ref_out)

    def test_batch_mode_does_not_touch_internal_state(self) -> None:
        """Batched updates must leave the rollout hidden state unchanged."""
        module = _make_module()
        x = torch.randn(NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        module(x)
        state_before = module.hidden_state.clone()
        inputs = torch.randn(4, NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        masks = torch.ones(4, NUM_ENVS, dtype=torch.bool)
        h0 = torch.zeros(module.num_layers, NUM_ENVS, module.state_dim, dtype=torch.float64)
        module(inputs, masks=masks, hidden_state=h0)
        torch.testing.assert_close(module.hidden_state, state_before)

    def test_batch_mode_requires_hidden_state(self) -> None:
        """Batched updates without explicit initial states must raise."""
        module = _make_module()
        inputs = torch.randn(4, NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        masks = torch.ones(4, NUM_ENVS, dtype=torch.bool)
        with pytest.raises(ValueError, match="Hidden states not passed"):
            module(inputs, masks=masks)

    def test_gradient_parity_batch_vs_stepwise(self) -> None:
        """Parameter gradients must agree between the batched scan and stepwise state carrying."""
        module = _make_module(num_layers=2, dtype=torch.float32)
        inputs = torch.randn(5, NUM_ENVS, INPUT_SIZE)
        masks = torch.ones(5, NUM_ENVS, dtype=torch.bool)
        h0 = torch.zeros(module.num_layers, NUM_ENVS, module.state_dim)

        module.zero_grad()
        out_batch = module(inputs, masks=masks, hidden_state=h0)
        out_batch.square().sum().backward()
        grads_batch = {name: p.grad.clone() for name, p in module.named_parameters()}

        module.zero_grad()
        module.reset()
        out_steps = torch.cat([module(inputs[t]) for t in range(inputs.shape[0])])
        out_steps.square().sum().backward()
        for name, p in module.named_parameters():
            torch.testing.assert_close(p.grad, grads_batch[name], msg=f"gradient mismatch for {name}")


class TestResetAndDetach:
    """Tests for per-environment resets and truncated backpropagation."""

    def test_reset_done_env_zeros_its_state(self) -> None:
        """reset(dones) must zero done environments and preserve the others."""
        module = _make_module(num_layers=2, dtype=torch.float32)
        module(torch.randn(NUM_ENVS, INPUT_SIZE))
        state_before = module.hidden_state.clone()
        dones = torch.zeros(NUM_ENVS)
        dones[0] = 1.0
        module.reset(dones)
        assert torch.all(module.hidden_state[:, 0] == 0)
        torch.testing.assert_close(module.hidden_state[:, 1:], state_before[:, 1:])

    def test_async_reset_no_crosstalk(self) -> None:
        """Resetting one environment must not change the continuation of the others."""
        with torch.no_grad():
            module = _make_module(dtype=torch.float32)
            control = copy.deepcopy(module)
            fresh = _make_module(dtype=torch.float32)
            inputs = torch.randn(6, NUM_ENVS, INPUT_SIZE)
            for t in range(3):
                module(inputs[t])
                control(inputs[t])
            dones = torch.zeros(NUM_ENVS)
            dones[0] = 1.0
            module.reset(dones)
            out = module(inputs[3])[0]
            out_control = control(inputs[3])[0]
            out_fresh = fresh(inputs[3])[0]
            torch.testing.assert_close(out[1:], out_control[1:])
            torch.testing.assert_close(out[0], out_fresh[0])
            for t in range(4, 6):
                out = module(inputs[t])[0]
                out_control = control(inputs[t])[0]
                torch.testing.assert_close(out[1:], out_control[1:])

    def test_full_reset_and_explicit_state_restore(self) -> None:
        """reset() clears state; reset(hidden_state=...) restores a saved state exactly."""
        module = _make_module(dtype=torch.float32)
        module(torch.randn(NUM_ENVS, INPUT_SIZE))
        saved = module.hidden_state
        module(torch.randn(NUM_ENVS, INPUT_SIZE))
        module.reset(hidden_state=saved)
        assert module.hidden_state is saved
        module.reset()
        assert module.hidden_state is None

    def test_detach_breaks_gradient_and_preserves_values(self) -> None:
        """Detaching must remove the graph connection while keeping memory values."""
        module = _make_module(dtype=torch.float32)
        out_first = module(torch.randn(NUM_ENVS, INPUT_SIZE))
        state_before = module.hidden_state.clone()
        module.detach_hidden_state()
        assert not module.hidden_state.requires_grad
        torch.testing.assert_close(module.hidden_state, state_before)
        out_second = module(torch.randn(NUM_ENVS, INPUT_SIZE))
        grad = torch.autograd.grad(out_second.square().sum(), out_first, allow_unused=True)[0]
        assert grad is None

    def test_partial_detach_preserves_values(self) -> None:
        """Detaching done environments must keep all memory values unchanged."""
        module = _make_module(num_layers=2, dtype=torch.float32)
        module(torch.randn(NUM_ENVS, INPUT_SIZE))
        state_before = module.hidden_state.clone()
        dones = torch.zeros(NUM_ENVS)
        dones[1] = 1.0
        module.detach_hidden_state(dones)
        torch.testing.assert_close(module.hidden_state, state_before)

    def test_zeroing_state_removes_opposite_cue_information(self) -> None:
        """Opposite early cues must reach identical decision observations only through retained state."""
        module = _make_module()
        cues = torch.zeros(2, INPUT_SIZE, dtype=torch.float64)
        cues[0, 0], cues[1, 0] = 1.0, -1.0
        decision = torch.zeros(2, INPUT_SIZE, dtype=torch.float64)
        module.reset()
        module(cues)
        retained = module(decision)[0]
        assert not torch.allclose(retained[0], retained[1], atol=1e-8)
        module.reset()
        module(cues)
        module.reset()
        zeroed = module(decision)[0]
        torch.testing.assert_close(zeroed[0], zeroed[1])

    def test_truncated_rollout_has_finite_gradients(self) -> None:
        """A rollout with resets and per-step detachment must produce finite gradients."""
        module = _make_module(num_layers=2, dtype=torch.float32)
        loss = 0.0
        for t in range(8):
            out = module(torch.randn(NUM_ENVS, INPUT_SIZE))
            loss = loss + out.square().sum()
            dones = torch.zeros(NUM_ENVS)
            dones[t % NUM_ENVS] = 1.0
            module.reset(dones)
            module.detach_hidden_state()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())


class TestNumericsAndConfig:
    """Tests for dtype handling, state shape, and configuration validation."""

    def test_float32_close_to_float64(self) -> None:
        """Float32 recurrence must stay close to the float64 reference over a sequence."""
        inputs = torch.randn(8, NUM_ENVS, INPUT_SIZE, dtype=torch.float64)
        module64 = _make_module(num_layers=2)
        ref_out, _ = _reference_scan(module64, inputs)
        module32 = _make_module(num_layers=2, dtype=torch.float32)
        module32.load_state_dict({k: v.float() for k, v in module64.state_dict().items()})
        module32.reset()
        out32 = torch.cat([module32(inputs[t].float()) for t in range(inputs.shape[0])])
        torch.testing.assert_close(out32, ref_out.float(), atol=2e-4, rtol=2e-4)

    def test_autocast_bfloat16_keeps_finite_state(self) -> None:
        """CPU bfloat16 autocast must run both modes and store the state in parameter dtype."""
        module = _make_module(dtype=torch.float32)
        with torch.amp.autocast("cpu", dtype=torch.bfloat16):
            out = module(torch.randn(NUM_ENVS, INPUT_SIZE))
            assert torch.isfinite(out.float()).all()
            assert module.hidden_state.dtype == torch.float32
            inputs = torch.randn(4, NUM_ENVS, INPUT_SIZE)
            masks = torch.ones(4, NUM_ENVS, dtype=torch.bool)
            h0 = torch.zeros(module.num_layers, NUM_ENVS, module.state_dim)
            out_batch = module(inputs, masks=masks, hidden_state=h0)
            assert torch.isfinite(out_batch.float()).all()

    def test_state_shape_and_zero_initialization(self) -> None:
        """The stored state must have shape [num_layers, num_envs, state_dim] and start at zero."""
        module = _make_module(num_layers=2, dtype=torch.float32)
        assert module.hidden_state is None
        module(torch.randn(NUM_ENVS, INPUT_SIZE))
        assert module.hidden_state.shape == (2, NUM_ENVS, NUM_HEADS * module.head_k_dim * module.head_v_dim)
        module.reset()
        x = torch.zeros(NUM_ENVS, INPUT_SIZE)
        module(x)
        assert torch.isfinite(module.hidden_state).all()

    def test_invalid_config_raises(self) -> None:
        """Invalid head and hidden-dim configurations must raise ValueError."""
        with pytest.raises(ValueError, match="divide"):
            GatedDeltaNet(INPUT_SIZE, hidden_dim=15, num_heads=4)
        with pytest.raises(ValueError, match="positive"):
            GatedDeltaNet(INPUT_SIZE, hidden_dim=16, num_heads=4, head_k_dim=0)
        for hidden_dim in (0, -4, 2):
            with pytest.raises(ValueError):
                GatedDeltaNet(INPUT_SIZE, hidden_dim=hidden_dim, num_heads=4)

    def test_state_dict_roundtrip(self) -> None:
        """A state-dict roundtrip must reproduce outputs and memory exactly."""
        module = _make_module(num_layers=2, dtype=torch.float32)
        x = torch.randn(NUM_ENVS, INPUT_SIZE)
        module(x)
        restored = GatedDeltaNet(INPUT_SIZE, HIDDEN_DIM, 2, NUM_HEADS)
        restored.load_state_dict(module.state_dict())
        restored.reset(hidden_state=module.hidden_state.clone())
        out_a = module(x)
        out_b = restored(x)
        torch.testing.assert_close(out_a, out_b)
        torch.testing.assert_close(module.hidden_state, restored.hidden_state)
