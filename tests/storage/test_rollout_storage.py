# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the storage."""

from __future__ import annotations

import torch
from tensordict import TensorDict

import pytest

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.modules import RNN
from rsl_rl.storage import RolloutStorage
from rsl_rl.utils import unpad_trajectories
from tests.conftest import make_obs

NUM_ENVS = 6
NUM_STEPS = 8
OBS_DIM = 4
NUM_ACTIONS = 3


def _make_storage_and_obs() -> tuple:
    """Create a storage and observations for testing."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    storage = RolloutStorage("rl", NUM_ENVS, NUM_STEPS, obs, [NUM_ACTIONS])
    return storage, obs


def _fill_with_identifiable_data(storage: RolloutStorage, obs: TensorDict) -> dict:
    """Fill storage with data where each transition has a unique identifier.

    Returns a dict mapping step to the stored values for verification.
    """
    stored = {}
    for step in range(NUM_STEPS):
        t = RolloutStorage.Transition()
        t.observations = obs
        t.hidden_states = (None, None)
        # Use step-based values so each transition is identifiable
        t.actions = torch.full((NUM_ENVS, NUM_ACTIONS), float(step))
        t.values = torch.full((NUM_ENVS, 1), float(step) * 10)
        t.actions_log_prob = torch.full((NUM_ENVS,), float(step) * 0.1)
        t.distribution_params = (
            torch.full((NUM_ENVS, NUM_ACTIONS), float(step)),
            torch.full((NUM_ENVS, NUM_ACTIONS), 1.0),
        )
        t.rewards = torch.full((NUM_ENVS,), float(step) * 100)
        t.dones = torch.zeros(NUM_ENVS)
        storage.add_transition(t)
        stored[step] = {
            "actions": t.actions.clone(),
            "values": t.values.clone(),
            "rewards": t.rewards.clone(),
        }

    # Set returns and advantages for mini-batch testing
    storage.returns = torch.randn_like(storage.returns)
    storage.advantages = torch.randn_like(storage.advantages)

    return stored


class TestMiniBatchGenerator:
    """Tests for ``mini_batch_generator`` data completeness."""

    def test_all_transitions_visited_in_one_epoch(self) -> None:
        """Every transition should appear exactly once in a single epoch."""
        storage, obs = _make_storage_and_obs()
        _fill_with_identifiable_data(storage, obs)

        num_mini_batches = 4
        batch_size = NUM_ENVS * NUM_STEPS
        mini_batch_size = batch_size // num_mini_batches

        all_actions = []
        batch_count = 0
        for batch in storage.mini_batch_generator(num_mini_batches, num_epochs=1):
            all_actions.append(batch.actions)
            batch_count += 1

        assert batch_count == num_mini_batches

        collected = torch.cat(all_actions, dim=0)
        expected_count = num_mini_batches * mini_batch_size
        assert collected.shape[0] == expected_count

        # Check all unique action values from the stored transitions appear
        flat_stored = storage.actions.flatten(0, 1)
        for val in flat_stored[:expected_count]:
            assert torch.any(torch.all(collected == val.unsqueeze(0), dim=-1))

    def test_epoch_count_is_respected(self) -> None:
        """The generator should yield exactly num_epochs * num_mini_batches batches."""
        storage, obs = _make_storage_and_obs()
        _fill_with_identifiable_data(storage, obs)

        num_mini_batches = 3
        num_epochs = 5
        batch_count = sum(1 for _ in storage.mini_batch_generator(num_mini_batches, num_epochs))

        assert batch_count == num_mini_batches * num_epochs

    def test_batch_fields_are_consistent(self) -> None:
        """All fields within a batch should index the same transitions."""
        storage, obs = _make_storage_and_obs()
        _fill_with_identifiable_data(storage, obs)

        for batch in storage.mini_batch_generator(2, num_epochs=1):
            # actions and values should be from the same transitions
            # We stored actions = step, values = step * 10
            # So values / 10 should approximately equal actions (for each step)
            action_ids = batch.actions[:, 0]  # All actions in a step are the same value
            value_ids = batch.values[:, 0] / 10.0
            assert torch.allclose(action_ids, value_ids, atol=1e-5), (
                "Actions and values should index the same transitions"
            )


class TestRecurrentMiniBatchGenerator:
    """Tests for ``recurrent_mini_batch_generator`` — trajectory counting, env/trajectory alignment."""

    def test_trajectory_count_matches_env_slice(self) -> None:
        """The number of trajectories in each batch should match dones in the corresponding env slice."""
        storage, obs = _make_storage_and_obs()

        for step in range(NUM_STEPS):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = torch.randn(NUM_ENVS, NUM_ACTIONS)
            t.values = torch.randn(NUM_ENVS, 1)
            t.actions_log_prob = torch.randn(NUM_ENVS)
            t.distribution_params = (torch.randn(NUM_ENVS, NUM_ACTIONS), torch.ones(NUM_ENVS, NUM_ACTIONS))
            t.rewards = torch.randn(NUM_ENVS)
            dones = torch.zeros(NUM_ENVS)
            if step == 3:
                dones[0] = 1.0
            t.dones = dones
            storage.add_transition(t)

        storage.returns = torch.randn_like(storage.returns)
        storage.advantages = torch.randn_like(storage.advantages)

        mini_batch_size = NUM_ENVS // 2
        batches = list(storage.recurrent_mini_batch_generator(2, num_epochs=1))
        # Batch 0 covers envs [0..2]: env 0 has 2 trajectories, envs 1-2 have 1 each → 4 total
        assert batches[0].observations["policy"].shape[1] == mini_batch_size + 1
        # Batch 1 covers envs [3..5]: no dones → 3 trajectories (one each)
        assert batches[1].observations["policy"].shape[1] == mini_batch_size

    def test_obs_and_actions_refer_to_same_env_slice(self) -> None:
        """Trajectory-indexed obs and env-indexed actions must refer to the same environments, even with dones."""
        storage, _obs = _make_storage_and_obs()

        for step in range(NUM_STEPS):
            t = RolloutStorage.Transition()
            t.observations = TensorDict(
                {"policy": torch.arange(NUM_ENVS).float().unsqueeze(1).expand(-1, OBS_DIM)},
                batch_size=[NUM_ENVS],
            )
            t.hidden_states = (None, None)
            t.actions = torch.arange(NUM_ENVS).float().unsqueeze(1).expand(-1, NUM_ACTIONS)
            t.values = torch.randn(NUM_ENVS, 1)
            t.actions_log_prob = torch.randn(NUM_ENVS)
            t.distribution_params = (torch.randn(NUM_ENVS, NUM_ACTIONS), torch.ones(NUM_ENVS, NUM_ACTIONS))
            t.rewards = torch.randn(NUM_ENVS)
            dones = torch.zeros(NUM_ENVS)
            if step == 3:
                dones[0] = 1.0
            t.dones = dones
            storage.add_transition(t)

        storage.returns = torch.randn_like(storage.returns)
        storage.advantages = torch.randn_like(storage.advantages)

        for batch in storage.recurrent_mini_batch_generator(2, num_epochs=1):
            obs_vals = batch.observations["policy"]  # [time, num_trajs, obs_dim]
            masks = batch.masks  # [time, num_trajs]
            obs_env_ids = set(obs_vals[masks][:, 0].unique().long().tolist())

            action_env_ids = set(batch.actions[0, :, 0].unique().long().tolist())

            assert obs_env_ids == action_env_ids, f"Obs env ids {obs_env_ids} != action env ids {action_env_ids}"

    def test_epoch_count_is_respected(self) -> None:
        """Generator should yield exactly num_mini_batches * num_epochs batches."""
        storage, obs = _make_storage_and_obs()
        _fill_with_identifiable_data(storage, obs)

        num_mini_batches = 3
        num_epochs = 5
        batch_count = sum(1 for _ in storage.recurrent_mini_batch_generator(num_mini_batches, num_epochs))
        assert batch_count == num_mini_batches * num_epochs

    def test_hidden_states_align_with_trajectory_starts(self) -> None:
        """Hidden states in each batch should correspond to trajectory start points, including after dones."""
        storage, obs = _make_storage_and_obs()
        rnn_hidden_dim = 8
        done_step = 3

        for step in range(NUM_STEPS):
            t = RolloutStorage.Transition()
            t.observations = obs
            h_actor = torch.full((1, NUM_ENVS, rnn_hidden_dim), float(step))
            t.hidden_states = (h_actor, None)
            t.actions = torch.randn(NUM_ENVS, NUM_ACTIONS)
            t.values = torch.randn(NUM_ENVS, 1)
            t.actions_log_prob = torch.randn(NUM_ENVS)
            t.distribution_params = (torch.randn(NUM_ENVS, NUM_ACTIONS), torch.ones(NUM_ENVS, NUM_ACTIONS))
            t.rewards = torch.randn(NUM_ENVS)
            dones = torch.zeros(NUM_ENVS)
            if step == done_step:
                dones[0] = 1.0
            t.dones = dones
            storage.add_transition(t)

        storage.returns = torch.randn_like(storage.returns)
        storage.advantages = torch.randn_like(storage.advantages)

        batches = list(storage.recurrent_mini_batch_generator(2, num_epochs=1))

        # Batch 0 covers envs [0,1,2]. Env 0 has 2 trajectories (start at step 0, restart at step 4).
        # Trajectory order from boolean indexing: env0-start0, env0-start4, env1-start0, env2-start0
        h0 = batches[0].hidden_states[0]
        assert h0 is not None
        assert h0.shape[1] == 4, f"Expected 4 trajectories, got {h0.shape[1]}"
        assert h0[0, 0, 0].item() == 0.0, "Env 0 first trajectory should start with step-0 hidden state"
        assert h0[0, 1, 0].item() == float(done_step + 1), (
            f"Env 0 second trajectory should start with step-{done_step + 1} hidden state"
        )

        # Batch 1 covers envs [3,4,5]. No dones → all hidden states from step 0.
        h1 = batches[1].hidden_states[0]
        assert h1 is not None
        assert torch.allclose(h1, torch.zeros_like(h1)), "Envs without dones should all have step-0 hidden states"


class TestDistillationStorage:
    """Tests for distillation-mode storage."""

    def test_generator_yields_per_timestep_batches(self) -> None:
        """Distillation generator should yield one batch per timestep."""
        obs = make_obs(NUM_ENVS, OBS_DIM)
        storage = RolloutStorage("distillation", NUM_ENVS, NUM_STEPS, obs, [NUM_ACTIONS])

        for step in range(NUM_STEPS):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = torch.randn(NUM_ENVS, NUM_ACTIONS)
            t.privileged_actions = torch.randn(NUM_ENVS, NUM_ACTIONS)
            t.rewards = torch.randn(NUM_ENVS)
            t.dones = torch.zeros(NUM_ENVS)
            storage.add_transition(t)

        batch_count = sum(1 for _ in storage.generator())
        assert batch_count == NUM_STEPS

    def test_rl_storage_rejects_distillation_generator(self) -> None:
        """An RL-mode storage should not allow the distillation generator."""
        storage, _obs = _make_storage_and_obs()
        with pytest.raises(ValueError):
            next(storage.generator())


class TestStorageOverflow:
    """Tests for storage capacity enforcement."""

    def test_overflow_raises_error(self) -> None:
        """Adding more transitions than capacity should raise OverflowError."""
        storage, obs = _make_storage_and_obs()
        _fill_with_identifiable_data(storage, obs)

        with pytest.raises(OverflowError):
            t = RolloutStorage.Transition()
            t.observations = obs
            t.hidden_states = (None, None)
            t.actions = torch.randn(NUM_ENVS, NUM_ACTIONS)
            t.values = torch.randn(NUM_ENVS, 1)
            t.actions_log_prob = torch.randn(NUM_ENVS)
            t.distribution_params = (torch.randn(NUM_ENVS, NUM_ACTIONS), torch.ones(NUM_ENVS, NUM_ACTIONS))
            t.rewards = torch.randn(NUM_ENVS)
            t.dones = torch.zeros(NUM_ENVS)
            storage.add_transition(t)


class TestStorageClear:
    """Tests for the clear() method."""

    def test_clear_allows_new_transitions(self) -> None:
        """After clear(), storage should accept new transitions starting from index 0."""
        storage, obs = _make_storage_and_obs()
        _fill_with_identifiable_data(storage, obs)

        storage.clear()
        assert storage.step == 0

        # Should not raise
        t = RolloutStorage.Transition()
        t.observations = obs
        t.hidden_states = (None, None)
        t.actions = torch.randn(NUM_ENVS, NUM_ACTIONS)
        t.values = torch.randn(NUM_ENVS, 1)
        t.actions_log_prob = torch.randn(NUM_ENVS)
        t.distribution_params = (torch.randn(NUM_ENVS, NUM_ACTIONS), torch.ones(NUM_ENVS, NUM_ACTIONS))
        t.rewards = torch.randn(NUM_ENVS)
        t.dones = torch.zeros(NUM_ENVS)
        storage.add_transition(t)
        assert storage.step == 1

    def test_clear_data_is_overwritten(self) -> None:
        """New data written after clear() should replace old data at the same index."""
        storage, obs = _make_storage_and_obs()
        _fill_with_identifiable_data(storage, obs)

        old_actions_step0 = storage.actions[0].clone()
        storage.clear()

        new_actions = torch.full((NUM_ENVS, NUM_ACTIONS), 999.0)
        t = RolloutStorage.Transition()
        t.observations = obs
        t.hidden_states = (None, None)
        t.actions = new_actions
        t.values = torch.randn(NUM_ENVS, 1)
        t.actions_log_prob = torch.randn(NUM_ENVS)
        t.distribution_params = (torch.randn(NUM_ENVS, NUM_ACTIONS), torch.ones(NUM_ENVS, NUM_ACTIONS))
        t.rewards = torch.randn(NUM_ENVS)
        t.dones = torch.zeros(NUM_ENVS)
        storage.add_transition(t)

        assert torch.allclose(storage.actions[0], new_actions)
        assert not torch.allclose(storage.actions[0], old_actions_step0)


def _identified_storage(num_envs: int, num_steps: int) -> RolloutStorage:
    """Record unique sample IDs, mixed episode boundaries and actor/critic states."""
    obs = TensorDict({"policy": torch.zeros(num_envs, 1)}, batch_size=[num_envs])
    storage = RolloutStorage("rl", num_envs, num_steps, obs, [1])
    for step in range(num_steps):
        ids = torch.arange(num_envs, dtype=torch.float32) + step * num_envs
        transition = RolloutStorage.Transition()
        transition.observations = TensorDict({"policy": ids[:, None]}, batch_size=[num_envs])
        transition.actions = ids[:, None]
        transition.values = ids[:, None] * 10
        transition.actions_log_prob = ids * 20
        transition.distribution_params = (ids[:, None] * 30, torch.ones(num_envs, 1))
        transition.rewards = ids
        transition.dones = torch.zeros(num_envs)
        if step == 0:
            transition.dones[0] = 1
        if step == num_steps // 2:
            transition.dones[-1] = 1
        hidden = (torch.arange(num_envs, dtype=torch.float32) + 1000 * step)[None, :, None]
        hidden = hidden.expand(2, num_envs, 3).clone()
        transition.hidden_states = (hidden, (hidden + 20, hidden + 30))
        storage.add_transition(transition)
    storage.returns.copy_(storage.values * 10)
    storage.advantages.copy_(storage.values * 100)
    return storage


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("num_envs,num_steps,num_batches", [(5, 3, 2), (7, 4, 3), (6, 4, 3)])
@pytest.mark.parametrize("num_epochs", [1, 3])
def test_each_epoch_visits_every_sample_once(
    recurrent: bool, num_envs: int, num_steps: int, num_batches: int, num_epochs: int
) -> None:
    """No tail transition or environment can be excluded from every update."""
    storage = _identified_storage(num_envs, num_steps)
    generator = storage.recurrent_mini_batch_generator if recurrent else storage.mini_batch_generator
    batches = list(generator(num_batches, num_epochs))
    assert len(batches) == num_batches * num_epochs
    for epoch in range(num_epochs):
        epoch_batches = batches[epoch * num_batches : (epoch + 1) * num_batches]
        ids = torch.cat([batch.actions.flatten() for batch in epoch_batches]).long().sort().values
        assert torch.equal(ids, torch.arange(num_envs * num_steps))
        sizes = [batch.actions.shape[1 if recurrent else 0] for batch in epoch_batches]
        assert min(sizes) > 0
        assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("num_envs,num_steps,num_batches", [(5, 3, 2), (7, 4, 3)])
def test_remainder_batch_fields_stay_aligned(recurrent: bool, num_envs: int, num_steps: int, num_batches: int) -> None:
    """The new tail samples retain observations, targets and distribution parameters."""
    storage = _identified_storage(num_envs, num_steps)
    generator = storage.recurrent_mini_batch_generator if recurrent else storage.mini_batch_generator
    batches = list(generator(num_batches, 1))
    for batch in batches:
        observations = unpad_trajectories(batch.observations, batch.masks) if recurrent else batch.observations
        ids = batch.actions
        assert torch.equal(observations["policy"], ids)
        assert torch.equal(batch.values, ids * 10)
        assert torch.equal(batch.returns, ids * 100)
        assert torch.equal(batch.advantages, ids * 1000)
        assert torch.equal(batch.old_actions_log_prob, ids * 20)
        assert torch.equal(batch.old_distribution_params[0], ids * 30)
        assert torch.equal(batch.old_distribution_params[1], torch.ones_like(ids))
    all_ids = torch.cat([batch.actions.flatten() for batch in batches]).long().sort().values
    assert torch.equal(all_ids, torch.arange(num_envs * num_steps))


@pytest.mark.parametrize("num_envs,num_steps,num_batches", [(5, 3, 2), (7, 4, 3), (6, 4, 3)])
def test_recurrent_remainder_hidden_states_match_episode_starts(
    num_envs: int, num_steps: int, num_batches: int
) -> None:
    """Both GRU and LSTM states remain paired with their own environment/episode."""
    storage = _identified_storage(num_envs, num_steps)
    batches = list(storage.recurrent_mini_batch_generator(num_batches, 1))
    for batch in batches:
        environments = batch.actions[0, :, 0].long().tolist()
        starts = []
        for environment in environments:
            starts.append(environment)
            starts.extend(
                (step + 1) * 1000 + environment for step in range(num_steps - 1) if storage.dones[step, environment, 0]
            )
        expected = torch.tensor(starts, dtype=torch.float32)
        assert torch.equal(batch.hidden_states[0][0, :, 0], expected)
        assert torch.equal(batch.hidden_states[1][0][0, :, 0], expected + 20)
        assert torch.equal(batch.hidden_states[1][1][0, :, 0], expected + 30)
        assert batch.masks.sum().item() == num_steps * len(environments)
    assert sum(batch.actions.shape[1] for batch in batches) == num_envs


@pytest.mark.parametrize("rnn_type", ["gru", "lstm"])
@pytest.mark.parametrize("num_envs,num_steps,num_batches", [(5, 3, 2), (7, 4, 3)])
def test_remainder_trajectories_work_with_native_rnn_backward(
    rnn_type: str, num_envs: int, num_steps: int, num_batches: int
) -> None:
    """Real recurrent consumers process the complete variable-width environment slices."""
    storage = _identified_storage(num_envs, num_steps)
    model = RNN(1, hidden_dim=3, num_layers=2, type=rnn_type)
    seen = []
    for batch in storage.recurrent_mini_batch_generator(num_batches, 1):
        hidden = batch.hidden_states[0 if rnn_type == "gru" else 1]
        output = model(batch.observations["policy"], batch.masks, hidden)
        assert output.shape[:2] == batch.actions.shape[:2]
        assert torch.isfinite(output).all()
        output.square().sum().backward()
        assert all(
            parameter.grad is not None and torch.isfinite(parameter.grad).all() for parameter in model.parameters()
        )
        model.zero_grad()
        seen.extend(batch.actions.flatten().long().tolist())
    assert sorted(seen) == list(range(num_envs * num_steps))


def test_ppo_can_learn_a_signal_present_only_in_the_last_transition() -> None:
    """Dropping the fixed tail must not make its unique input completely untrainable."""
    num_envs, num_steps = 5, 3
    obs = TensorDict({"policy": torch.zeros(num_envs, 1)}, batch_size=[num_envs])
    groups = {"actor": ["policy"], "critic": ["policy"]}
    actor = MLPModel(obs, groups, "actor", 1, hidden_dims=[1], distribution_cfg={"class_name": "GaussianDistribution"})
    critic = MLPModel(obs, groups, "critic", 1, hidden_dims=[1])
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        output_layer = [module for module in critic.modules() if isinstance(module, torch.nn.Linear)][-1]
        output_layer.weight.fill_(1)
    storage = RolloutStorage("rl", num_envs, num_steps, obs, [1])
    ppo = PPO(actor, critic, storage, num_learning_epochs=1, num_mini_batches=2, schedule="fixed")
    for step in range(num_steps):
        current = torch.zeros(num_envs, 1)
        reward = torch.zeros(num_envs)
        if step == num_steps - 1:
            current[-1] = 1
            reward[-1] = 2
        current_obs = TensorDict({"policy": current}, batch_size=[num_envs])
        ppo.act(current_obs)
        ppo.process_env_step(obs, reward, torch.zeros(num_envs), {})
    ppo.compute_returns(obs)
    losses, _ = ppo.update()
    assert all(torch.isfinite(torch.tensor(value)) for value in losses.values())
    assert next(critic.parameters()).abs().max().item() > 0


@pytest.mark.parametrize("recurrent", [False, True])
@pytest.mark.parametrize("num_batches", [0, -1, 16])
def test_invalid_partition_counts_are_rejected(recurrent: bool, num_batches: int) -> None:
    """An impossible partition count must not yield empty optimization batches."""
    storage = _identified_storage(5, 3)
    generator = storage.recurrent_mini_batch_generator if recurrent else storage.mini_batch_generator
    with pytest.raises(ValueError, match="num_mini_batches"):
        list(generator(num_batches, 1))


def test_mini_batch_generator_preserves_nested_observations() -> None:
    """Nested TensorDict observation groups should index consistently with flat rollout tensors."""
    num_envs, num_steps = 4, 3
    obs = TensorDict(
        {
            "policy": torch.arange(num_envs, dtype=torch.float32)[:, None],
            "nested": TensorDict({"depth": torch.arange(num_envs, dtype=torch.float32)[:, None] * 2}, [num_envs]),
        },
        batch_size=[num_envs],
    )
    storage = RolloutStorage("rl", num_envs, num_steps, obs, [1])
    storage.observations["nested"] = TensorDict(
        {"depth": torch.arange(num_envs * num_steps, dtype=torch.float32).reshape(num_steps, num_envs, 1) * 2},
        batch_size=[num_steps, num_envs],
    )
    for step in range(num_steps):
        ids = torch.arange(num_envs, dtype=torch.float32) + step * num_envs
        t = RolloutStorage.Transition()
        t.observations = TensorDict(
            {
                "policy": ids[:, None],
                "nested": TensorDict({"depth": (ids * 2)[:, None]}, batch_size=[num_envs]),
            },
            batch_size=[num_envs],
        )
        t.hidden_states = (None, None)
        t.actions = ids[:, None]
        t.values = ids[:, None]
        t.actions_log_prob = ids
        t.distribution_params = (ids[:, None], torch.ones(num_envs, 1))
        t.rewards = ids
        t.dones = torch.zeros(num_envs)
        storage.add_transition(t)
    storage.returns.copy_(storage.values)
    storage.advantages.copy_(storage.values)

    batches = list(storage.mini_batch_generator(3, num_epochs=2))
    assert len(batches) == 6
    for batch in batches:
        assert torch.equal(batch.observations["nested"]["depth"], batch.actions * 2)
        assert torch.equal(batch.observations["policy"], batch.actions)


@pytest.mark.parametrize("num_steps", [1, 4])
def test_recurrent_mini_batch_generator_multiepoch_mixed_hidden_layers(num_steps: int) -> None:
    """Pre-gathered trajectory hidden states stay exact across epochs for mixed-layer actor and critic states."""
    num_envs, num_batches, num_epochs = 7, 3, 3
    obs = TensorDict({"policy": torch.zeros(num_envs, 2)}, batch_size=[num_envs])
    storage = RolloutStorage("rl", num_envs, num_steps, obs, [1])
    for step in range(num_steps):
        ids = torch.arange(num_envs, dtype=torch.float32) + step * 100
        h_actor = (torch.arange(num_envs, dtype=torch.float32) + 1000 * step)[None, :, None].expand(2, num_envs, 3)
        h_actor = (h_actor.clone(), (h_actor + 10).clone())
        h_critic = (torch.arange(num_envs, dtype=torch.float32) + 5000 * step)[None, :, None].expand(1, num_envs, 3)
        t = RolloutStorage.Transition()
        t.observations = TensorDict({"policy": ids[:, None].expand(num_envs, 2).clone()}, batch_size=[num_envs])
        t.actions = ids[:, None]
        t.values = ids[:, None]
        t.actions_log_prob = ids
        t.distribution_params = (ids[:, None], torch.ones(num_envs, 1))
        t.rewards = ids
        t.dones = torch.zeros(num_envs)
        if step == 0 and num_steps > 1:
            t.dones[1] = 1
        if step == 2 and num_steps > 2:
            t.dones[5] = 1
        t.hidden_states = (h_actor, h_critic.clone())
        storage.add_transition(t)
    storage.returns.copy_(storage.values)
    storage.advantages.copy_(storage.values)

    batches = list(storage.recurrent_mini_batch_generator(num_batches, num_epochs))
    assert len(batches) == num_batches * num_epochs
    for ep in range(num_epochs):
        epoch_batches = batches[ep * num_batches : (ep + 1) * num_batches]
        for batch in epoch_batches:
            envs = batch.actions[0, :, 0].long().tolist()
            expected_actor_0 = []
            expected_critic = []
            for env in envs:
                expected_actor_0.append(float(env))
                expected_critic.append(float(env))
                for step in range(num_steps - 1):
                    if storage.dones[step, env, 0]:
                        expected_actor_0.append(float((step + 1) * 1000 + env))
                        expected_critic.append(float((step + 1) * 5000 + env))
            assert torch.equal(batch.hidden_states[0][0][0, :, 0], torch.tensor(expected_actor_0))
            assert torch.equal(batch.hidden_states[0][1][0, :, 0], torch.tensor(expected_actor_0) + 10)
            assert torch.equal(batch.hidden_states[1][0, :, 0], torch.tensor(expected_critic))
