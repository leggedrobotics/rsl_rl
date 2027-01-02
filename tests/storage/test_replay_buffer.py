# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for lazy dense SAC replay."""

import torch
from tensordict import TensorDict

import pytest

from rsl_rl.storage import ReplayBuffer


def _make_transition(value: float, done: bool = False) -> ReplayBuffer.Transition:
    """Create one replay transition per environment."""
    transition = ReplayBuffer.Transition()
    transition.observations = TensorDict({"policy": torch.full((2, 1), value)}, batch_size=[2])
    transition.actions = torch.arange(2, dtype=torch.float).unsqueeze(1)
    transition.rewards = torch.full((2,), value)
    transition.next_observations = TensorDict({"policy": torch.full((2, 1), value + 100)}, batch_size=[2])
    transition.dones = torch.tensor([done, False])
    transition.terminated = torch.tensor([done, False])
    return transition


def test_lazy_replay_ring_and_episode_validity() -> None:
    """Windows retain chronology, exclude resets, and clamp invalid positions to their last valid transition."""
    replay = ReplayBuffer(2, 8)
    assert replay.observations is None
    for step in range(6):
        replay.add_transition(_make_transition(float(step), done=step == 3))
    torch.manual_seed(0)
    sample = replay.sample(100, length=3)
    for row in range(100):
        values = sample.rewards[row]
        anchor = int(values[0])
        env_id = int(sample.actions[row, 0])
        for offset in range(3):
            age = anchor + offset
            expected = 2 <= age <= 5
            if env_id == 0 and anchor <= 3 < age:
                expected = False
            assert bool(sample.valid[row, offset]) == expected
            if expected:
                assert values[offset] == age
        last = int(sample.valid[row].sum()) - 1
        assert (values[last:] == values[last]).all()
        assert sample.observations["policy"][row, 0] == anchor
        assert sample.next_observations["policy"][row, 0] == values[last] + 100
        assert sample.terminated[row] == (env_id == 0 and values[last] == 3)
    assert replay.num_steps == 4 and replay.size == 8


def test_collection_allocation_and_clear() -> None:
    """Inference-mode insertion leaves replay writable during later no-grad collection and reuse."""
    replay = ReplayBuffer(2, 8)
    with torch.inference_mode():
        replay.add_transition(_make_transition(1.0))
    assert all(
        not value.is_inference()
        for value in (
            *replay.observations.values(True, True),
            replay.actions,
            replay.rewards,
            *replay.next_observations.values(True, True),
            replay.dones,
            replay.terminated,
        )
    )
    with torch.no_grad():
        step = _make_transition(7.0)
        replay.add_transition(step)
        replay.clear()
        with pytest.raises(RuntimeError, match="empty replay"):
            replay.sample(1)
        replay.add_transition(step)
    step.observations["policy"].fill_(9.0)
    step.rewards.fill_(9.0)
    step.clear()
    assert step.observations is None
    assert step.rewards is None
    sample = replay.sample(8, length=3)
    assert torch.equal(sample.observations["policy"], torch.full((8, 1), 7.0))
    assert torch.equal(sample.rewards, torch.full((8, 3), 7.0))
    assert torch.equal(sample.next_observations["policy"], torch.full((8, 1), 107.0))
    assert sample.valid.tolist() == [[True, False, False]] * 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="The replay memory budget applies to CUDA.")
def test_lazy_memory_budget_checks_minimum_window(monkeypatch: pytest.MonkeyPatch) -> None:
    """The optional cap uses the actual transition schema and rejects a window that no longer fits."""
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device=None: (10240, 40960))
    step = _make_transition(0.0)
    replay = ReplayBuffer(2, 1000, min_steps_per_env=3, max_memory_fraction=0.5, device="cuda")
    assert replay.observations is None and replay.num_slots == 500
    with pytest.warns(UserWarning, match="Reducing replay"):
        replay.add_transition(step)
    assert replay.num_slots == 142
    undersized = ReplayBuffer(2, 1000, min_steps_per_env=143, max_memory_fraction=0.5, device="cuda")
    with pytest.warns(UserWarning, match="Reducing replay"), pytest.raises(ValueError, match="143 steps"):
        undersized.add_transition(step)


@pytest.mark.parametrize("length", [1, 2, 4])
def test_sample_preserves_nested_observations_and_boundaries(length: int) -> None:
    """Flat index_select sampling handles nested TensorDict observations and length-2 boundaries."""
    replay = ReplayBuffer(2, 10)
    for step in range(6):
        transition = ReplayBuffer.Transition()
        transition.observations = TensorDict(
            {
                "policy": torch.full((2, 1), float(step)),
                "nested": TensorDict({"cam": torch.full((2, 2, 2), float(step))}, batch_size=[2]),
            },
            batch_size=[2],
        )
        transition.next_observations = TensorDict(
            {
                "policy": torch.full((2, 1), float(step) + 100.0),
                "nested": TensorDict({"cam": torch.full((2, 2, 2), float(step) + 100.0)}, batch_size=[2]),
            },
            batch_size=[2],
        )
        transition.actions = torch.arange(2, dtype=torch.float).unsqueeze(1)
        transition.rewards = torch.full((2,), float(step))
        transition.dones = torch.tensor([step in {2, 4}, False])
        transition.terminated = torch.tensor([step in {2, 4}, False])
        replay.add_transition(transition)

    torch.manual_seed(0)
    sample = replay.sample(64, length=length)
    for row in range(64):
        env_id = int(sample.actions[row, 0])
        anchor = int(sample.rewards[row, 0])
        valid_count = int(sample.valid[row].sum())
        last_val = float(sample.rewards[row, valid_count - 1])
        assert torch.equal(sample.observations["policy"][row], torch.tensor([anchor]))
        assert torch.equal(sample.observations["nested"]["cam"][row], torch.full((2, 2), anchor))
        assert torch.equal(sample.next_observations["nested"]["cam"][row], torch.full((2, 2), last_val + 100.0))
        if length == 2 and env_id == 0 and anchor in {2, 4}:
            assert valid_count == 1
            assert not bool(sample.valid[row, 1])
