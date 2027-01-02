# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for Random Network Distillation."""

from __future__ import annotations

import torch
from tensordict import TensorDict
from types import SimpleNamespace

from rsl_rl.extensions.rnd import RandomNetworkDistillation, resolve_rnd_config
from tests.conftest import make_obs

NUM_ENVS = 8
OBS_DIM = 6


def _make_rnd(weight: float = 1.0, weight_schedule: dict | None = None) -> tuple[RandomNetworkDistillation, TensorDict]:
    """Create an RND module and matching observations."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    obs_groups = {"rnd_state": ["policy"]}
    rnd = RandomNetworkDistillation(
        num_states=OBS_DIM,
        obs_groups=obs_groups,
        num_outputs=4,
        predictor_hidden_dims=[32],
        target_hidden_dims=[32],
        weight=weight,
        weight_schedule=weight_schedule,
    )
    return rnd, obs


class TestIntrinsicReward:
    """Tests for intrinsic reward computation."""

    def test_intrinsic_reward_is_non_negative(self) -> None:
        """L2 norm distance should always be >= 0."""
        rnd, obs = _make_rnd(weight=1.0)
        rnd.train()

        reward = rnd.get_intrinsic_reward(obs)
        assert torch.all(reward >= 0), "Intrinsic reward (L2 norm) must be non-negative"

    def test_intrinsic_reward_is_finite(self) -> None:
        """Intrinsic reward should not contain NaN or Inf."""
        rnd, obs = _make_rnd(weight=1.0)
        rnd.train()

        reward = rnd.get_intrinsic_reward(obs)
        assert torch.all(torch.isfinite(reward)), "Intrinsic reward should be finite"

    def test_predictor_training_reduces_reward(self) -> None:
        """Training the predictor to match the target should reduce intrinsic reward."""
        rnd, obs = _make_rnd(weight=1.0)
        rnd.train()

        # Measure initial intrinsic reward
        with torch.no_grad():
            initial_reward = rnd.get_intrinsic_reward(obs).mean().item()

        # Train predictor to match target using the module's own loss/optimizer
        for _ in range(200):
            rnd.optimizer.zero_grad()
            loss = rnd.compute_loss(obs)
            loss.backward()
            rnd.optimizer.step()

        with torch.no_grad():
            # Reset counter to avoid schedule interference
            rnd.update_counter = 0
            final_reward = rnd.get_intrinsic_reward(obs).mean().item()

        assert final_reward < initial_reward, (
            f"Intrinsic reward should decrease after predictor training: {initial_reward:.4f} -> {final_reward:.4f}"
        )

    def test_zero_weight_produces_zero_reward(self) -> None:
        """With weight=0, intrinsic reward should be zero."""
        rnd, obs = _make_rnd(weight=0.0)
        rnd.train()

        reward = rnd.get_intrinsic_reward(obs)
        assert torch.allclose(reward, torch.zeros_like(reward))

    def test_update_counter_increments(self) -> None:
        """Each call to get_intrinsic_reward should increment update_counter."""
        rnd, obs = _make_rnd()
        assert rnd.update_counter == 0

        rnd.get_intrinsic_reward(obs)
        assert rnd.update_counter == 1

        rnd.get_intrinsic_reward(obs)
        assert rnd.update_counter == 2


class TestPredictorLoss:
    """Tests for :meth:`RandomNetworkDistillation.compute_loss` and the built-in optimizer."""

    def test_compute_loss_is_finite_scalar(self) -> None:
        """The MSE loss should be a finite, non-negative scalar tensor."""
        rnd, obs = _make_rnd()

        loss = rnd.compute_loss(obs)
        assert loss.ndim == 0
        assert torch.isfinite(loss)
        assert loss.item() >= 0.0

    def test_compute_loss_is_graph_connected(self) -> None:
        """The returned loss should allow gradient flow back to the predictor."""
        rnd, obs = _make_rnd()

        loss = rnd.compute_loss(obs)
        assert loss.requires_grad

    def test_default_optimizer_updates_predictor_only(self) -> None:
        """The auto-built optimizer should update the predictor and leave the frozen target untouched."""
        rnd, obs = _make_rnd()

        predictor_before = [p.detach().clone() for p in rnd.predictor.parameters()]
        target_before = [p.detach().clone() for p in rnd.target.parameters()]

        rnd.optimizer.zero_grad()
        loss = rnd.compute_loss(obs)
        loss.backward()
        rnd.optimizer.step()

        predictor_after = list(rnd.predictor.parameters())
        target_after = list(rnd.target.parameters())

        # Predictor should have changed on at least one parameter
        assert any(not torch.equal(a, b) for a, b in zip(predictor_before, predictor_after))
        # Target must not have moved
        for a, b in zip(target_before, target_after):
            assert torch.equal(a, b)


class TestWeightSchedules:
    """Tests for RND weight scheduling."""

    def test_constant_schedule(self) -> None:
        """Constant schedule should return the initial weight regardless of step."""
        rnd, obs = _make_rnd(
            weight=0.5,
            weight_schedule={"mode": "constant"},
        )
        rnd.train()

        for _ in range(10):
            rnd.get_intrinsic_reward(obs)

        assert rnd.weight == 0.5

    def test_step_schedule_before_final(self) -> None:
        """Before final_step, step schedule should return initial weight."""
        rnd, obs = _make_rnd(
            weight=1.0,
            weight_schedule={"mode": "step", "final_step": 5, "final_value": 0.0},
        )
        rnd.train()

        # Steps 1-4 should use initial weight
        for _ in range(4):
            rnd.get_intrinsic_reward(obs)

        assert rnd.weight == 1.0

    def test_step_schedule_at_final(self) -> None:
        """At final_step, step schedule should switch to final_value."""
        rnd, obs = _make_rnd(
            weight=1.0,
            weight_schedule={"mode": "step", "final_step": 3, "final_value": 0.1},
        )
        rnd.train()

        for _ in range(3):
            rnd.get_intrinsic_reward(obs)

        assert rnd.weight == 0.1

    def test_linear_schedule_interpolation(self) -> None:
        """Linear schedule should interpolate between initial and final values."""
        initial_weight = 1.0
        final_value = 0.0
        initial_step = 2
        final_step = 6

        rnd, obs = _make_rnd(
            weight=initial_weight,
            weight_schedule={
                "mode": "linear",
                "initial_step": initial_step,
                "final_step": final_step,
                "final_value": final_value,
            },
        )
        rnd.train()

        # Before initial_step
        rnd.get_intrinsic_reward(obs)  # step=1
        assert rnd.weight == initial_weight

        # At initial_step
        rnd.get_intrinsic_reward(obs)  # step=2
        assert rnd.weight == initial_weight

        # Midpoint: step=4, progress = (4-2)/(6-2) = 0.5
        rnd.get_intrinsic_reward(obs)  # step=3
        rnd.get_intrinsic_reward(obs)  # step=4
        progress = (4 - initial_step) / (final_step - initial_step)
        expected_mid = initial_weight + (final_value - initial_weight) * progress
        assert abs(rnd.weight - expected_mid) < 1e-6, f"Expected {expected_mid}, got {rnd.weight}"

        # At final_step
        rnd.get_intrinsic_reward(obs)  # step=5
        rnd.get_intrinsic_reward(obs)  # step=6
        assert abs(rnd.weight - final_value) < 1e-6

    def test_linear_schedule_past_final_step(self) -> None:
        """After final_step, linear schedule should return final_value."""
        rnd, obs = _make_rnd(
            weight=1.0,
            weight_schedule={
                "mode": "linear",
                "initial_step": 1,
                "final_step": 3,
                "final_value": 0.0,
            },
        )
        rnd.train()

        for _ in range(10):
            rnd.get_intrinsic_reward(obs)

        assert rnd.weight == 0.0


class TestResolveRndConfig:
    """Tests for resolving the RND configuration."""

    def test_weight_schedule_final_value_scaled_by_step_dt(self) -> None:
        """Both the initial weight and the schedule's final value should be scaled by the environment step_dt."""
        obs = make_obs(NUM_ENVS, OBS_DIM)
        env = SimpleNamespace(unwrapped=SimpleNamespace(step_dt=0.02))
        alg_cfg = {
            "rnd_cfg": {
                "weight": 1.0,
                "weight_schedule": {"mode": "step", "final_step": 3, "final_value": 0.5},
                "num_outputs": 4,
                "predictor_hidden_dims": [32],
                "target_hidden_dims": [32],
            }
        }
        alg_cfg = resolve_rnd_config(alg_cfg, obs, {"rnd_state": ["policy"]}, env)
        assert abs(alg_cfg["rnd_cfg"]["weight"] - 0.02) < 1e-9
        assert abs(alg_cfg["rnd_cfg"]["weight_schedule"]["final_value"] - 0.01) < 1e-9

        rnd = RandomNetworkDistillation(**alg_cfg["rnd_cfg"])
        rnd.train()
        weights = []
        for _ in range(5):
            rnd.get_intrinsic_reward(obs)
            weights.append(rnd.weight)
        # The schedule halves the weight (1.0 -> 0.5 before scaling), so it must decrease, not jump up
        assert all(abs(w - 0.02) < 1e-9 for w in weights[:2])
        assert all(abs(w - 0.01) < 1e-9 for w in weights[2:])


def test_rnd_state_single_and_multi_group() -> None:
    """Single-group RND state extraction avoids redundant copies while multi-group still concatenates."""
    rnd, obs = _make_rnd()
    single = rnd.get_rnd_state(obs)
    assert torch.equal(single, obs["policy"])
    assert single.data_ptr() == obs["policy"].data_ptr()

    multi_obs = TensorDict({"p1": obs["policy"], "p2": obs["policy"] * 3.0}, batch_size=[NUM_ENVS])
    multi_rnd = RandomNetworkDistillation(
        num_states=OBS_DIM * 2,
        obs_groups={"rnd_state": ["p1", "p2"]},
        num_outputs=4,
        predictor_hidden_dims=[32],
        target_hidden_dims=[32],
    )
    assert torch.equal(multi_rnd.get_rnd_state(multi_obs), torch.cat([multi_obs["p1"], multi_obs["p2"]], dim=-1))
