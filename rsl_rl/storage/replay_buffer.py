# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
import warnings
from dataclasses import dataclass
from tensordict import TensorDict


def _index_select_obs(observations: TensorDict, flat_idx: torch.Tensor) -> TensorDict:
    """Gather flattened replay observation entries along dimension 0 using ``index_select``."""
    return TensorDict(
        {
            key: (
                _index_select_obs(value, flat_idx)
                if isinstance(value, TensorDict)
                else value.reshape(-1, *value.shape[2:]).index_select(0, flat_idx)
            )
            for key, value in observations.items()
        },
        batch_size=[flat_idx.shape[0]],
        device=observations.device,
    )


class ReplayBuffer:
    """Storage for transitions collected from the environment.

    The replay buffer stores past transitions and returns random batches for learning. New transitions replace the
    oldest ones when the buffer is full.
    """

    class Transition:
        """Storage for a single state transition.

        This class is populated during collection and passed to :meth:`ReplayBuffer.add_transition`.
        """

        def __init__(self) -> None:
            """Initialize an empty transition container."""
            self.observations: TensorDict | None = None
            """Observations at the current step."""

            self.actions: torch.Tensor | None = None
            """Actions taken at the current step."""

            self.rewards: torch.Tensor | None = None
            """Rewards received after the action."""

            self.next_observations: TensorDict | None = None
            """Observations after the action, before any environment reset."""

            self.dones: torch.Tensor | None = None
            """Boolean flags indicating episode boundaries. Shape: (num_envs,)."""

            self.terminated: torch.Tensor | None = None
            """Boolean flags indicating terminal states, excluding timeouts. Shape: (num_envs,)."""

        def clear(self) -> None:
            """Reset all transition fields to None."""
            self.__init__()

    @dataclass
    class Batch:
        """A batch of data returned by :meth:`ReplayBuffer.sample`.

        Each batch entry contains one or more consecutive transitions from the same environment. Observations and
        actions are taken from the first step. Next observations and termination flags are taken from the last valid
        step. Rewards are included for every step, with a mask marking the valid entries.
        """

        observations: TensorDict
        """Observations at the first transition of each window."""

        actions: torch.Tensor
        """Actions at the first transition of each window."""

        rewards: torch.Tensor
        """Raw rewards over the sampled windows. Shape: (batch_size, length)."""

        valid: torch.Tensor
        """Validity masks for window entries. Shape: (batch_size, length)."""

        next_observations: TensorDict
        """Observations after the last valid transition of each window."""

        terminated: torch.Tensor
        """Termination flags at the last valid transition of each window."""

    def __init__(
        self,
        num_envs: int,
        capacity: int,
        min_steps_per_env: int = 1,
        max_memory_fraction: float | None = None,
        device: str = "cpu",
    ) -> None:
        """Initialize the replay buffer without allocating transition tensors.

        Args:
            num_envs: Number of environments.
            capacity: Maximum number of transitions across all environments. Rounded down to complete environment steps.
            min_steps_per_env: Minimum number of transitions per environment that must fit in the buffer.
            max_memory_fraction: Maximum fraction of free GPU memory available for replay allocation. ``None`` disables
                the memory limit. Only applies to CUDA devices.
            device: Device on which to store and sample transitions.
        """
        # Replay parameters
        self.num_envs = num_envs
        self.num_slots = capacity // num_envs
        self.min_steps_per_env = min_steps_per_env
        self.max_memory_fraction = max_memory_fraction
        self.device = device

        # Initialize the write cursor and storage fields
        self.num_steps = 0
        self.step = 0
        self._num_steps_tensor = torch.zeros((), dtype=torch.long, device=device)
        self._step_tensor = torch.zeros((), dtype=torch.long, device=device)
        self.observations: TensorDict | None = None
        self.actions: torch.Tensor | None = None
        self.rewards: torch.Tensor | None = None
        self.next_observations: TensorDict | None = None
        self.dones: torch.Tensor | None = None
        self.terminated: torch.Tensor | None = None

    @property
    def size(self) -> int:
        """Return the number of stored transitions across all environments."""
        return self.num_steps * self.num_envs

    @property
    def write_index(self) -> torch.Tensor:
        """Device tensor with the slot that the next :meth:`write_transition` writes to."""
        return self._step_tensor

    @torch.no_grad()
    def add_transition(self, transition: ReplayBuffer.Transition) -> None:
        """Copy one transition per environment into the replay buffer.

        Storage is allocated on the first call using the shapes and dtypes of `transition`.
        """
        self.write_transition(transition)
        self.advance()

    @torch.no_grad()
    def write_transition(self, transition: ReplayBuffer.Transition) -> None:
        """Copy one transition into the slot at the device-side write cursor and advance that cursor.

        After the first call, which allocates the storage, this method only runs device operations, so it can be
        captured in a CUDA graph. Each call must be followed by :meth:`advance`.
        """
        # Initialize storage
        if self.observations is None:
            self._initialize_storage(transition)

        # Copy the transition into the ring buffer at the device-side write cursor
        index = self._step_tensor.view(1)
        for key, value in transition.observations.items(include_nested=True, leaves_only=True):  # type: ignore
            self.observations[key].index_copy_(0, index, value.to(self.device).unsqueeze(0))  # type: ignore
        for key, value in transition.next_observations.items(include_nested=True, leaves_only=True):  # type: ignore
            self.next_observations[key].index_copy_(0, index, value.to(self.device).unsqueeze(0))  # type: ignore
        self.actions.index_copy_(0, index, transition.actions.to(self.device).unsqueeze(0))  # type: ignore
        self.rewards.index_copy_(0, index, transition.rewards.to(self.device).unsqueeze(0))  # type: ignore
        self.dones.index_copy_(0, index, transition.dones.to(self.device).unsqueeze(0))  # type: ignore
        self.terminated.index_copy_(0, index, transition.terminated.to(self.device).unsqueeze(0))  # type: ignore

        # Advance the device-side write cursor
        self._step_tensor.copy_((self._step_tensor + 1) % self.num_slots)
        self._num_steps_tensor.copy_((self._num_steps_tensor + 1).clamp(max=self.num_slots))

    def advance(self) -> None:
        """Advance the host-side write cursor after :meth:`write_transition`."""
        self.step = (self.step + 1) % self.num_slots
        self.num_steps = min(self.num_steps + 1, self.num_slots)

    def clear(self) -> None:
        """Discard stored transitions while retaining allocated memory."""
        self.num_steps = 0
        self.step = 0
        self._num_steps_tensor.zero_()
        self._step_tensor.zero_()

    def latest_indices(self, num_steps: int) -> torch.Tensor:
        """Return the slots of the latest ``num_steps`` transitions, oldest first."""
        num_steps = min(num_steps, self.num_steps)
        return torch.arange(self.step - num_steps, self.step, device=self.device) % self.num_slots

    def latest_observations(self, num_steps: int) -> TensorDict:
        """Return the observations of the latest ``num_steps`` transitions, flattened over steps and environments."""
        return self.observations[self.latest_indices(num_steps)].reshape(-1)  # type: ignore

    def sample(self, batch_size: int, length: int = 1) -> ReplayBuffer.Batch:
        """Sample windows of consecutive transitions for independently selected environments.

        Windows stop at the first episode boundary or the newest stored transition. Invalid positions repeat the
        last valid transition and are excluded by :attr:`ReplayBuffer.Batch.valid`. Sampling reads the fill level from
        device tensors, so it can be captured in a CUDA graph.

        Args:
            batch_size: Number of windows to sample.
            length: Maximum number of consecutive transitions in each window.
        """
        if self.num_steps == 0:
            raise RuntimeError("Cannot sample empty replay.")

        num_steps = self._num_steps_tensor
        num_envs = self.num_envs
        anchor = (torch.rand(batch_size, device=self.device) * num_steps).long()
        env_ids = torch.randint(num_envs, (batch_size,), device=self.device)
        oldest = (self._step_tensor - num_steps) % self.num_slots

        if length == 1:
            first_flat = ((oldest + anchor) % self.num_slots) * num_envs + env_ids
            last_flat = first_flat
            rewards_flat = first_flat
            valid = torch.ones((batch_size, 1), dtype=torch.bool, device=self.device)
        else:
            anchor_offsets = torch.arange(length, device=self.device)
            offsets = anchor[:, None] + anchor_offsets
            valid = offsets < num_steps
            slots = (oldest + torch.minimum(offsets, num_steps - 1)) % self.num_slots
            flat_windows = slots * num_envs + env_ids[:, None]

            dones = self.dones.reshape(-1).index_select(0, flat_windows.reshape(-1)).view(batch_size, length)  # type: ignore
            alive = ~dones[:, :-1] if length == 2 else torch.cumprod((~dones[:, :-1]).to(torch.int32), dim=1).bool()
            valid[:, 1:] &= alive
            last_valid_offset = valid.sum(1, keepdim=True) - 1
            flat_windows = flat_windows.gather(1, torch.minimum(anchor_offsets, last_valid_offset))
            first_flat = flat_windows[:, 0].contiguous()
            last_flat = flat_windows[:, -1].contiguous()
            rewards_flat = flat_windows.reshape(-1)

        return ReplayBuffer.Batch(
            observations=_index_select_obs(self.observations, first_flat),  # type: ignore
            actions=self.actions.reshape(-1, *self.actions.shape[2:]).index_select(0, first_flat),  # type: ignore
            rewards=self.rewards.reshape(-1).index_select(0, rewards_flat).view(batch_size, length),  # type: ignore
            valid=valid,
            next_observations=_index_select_obs(self.next_observations, last_flat),  # type: ignore
            terminated=self.terminated.reshape(-1).index_select(0, last_flat),  # type: ignore
        )

    def _initialize_storage(self, transition: ReplayBuffer.Transition) -> None:
        """Allocate replay tensors using the shapes and dtypes of the first transition."""
        # Limit capacity to the configured fraction of free GPU memory
        if self.max_memory_fraction is not None and torch.device(self.device).type == "cuda":
            free_memory, _ = torch.cuda.mem_get_info(torch.device(self.device))
            bytes_per_step = sum(
                value.numel() * value.element_size()  # type: ignore
                for value in (
                    *transition.observations.values(include_nested=True, leaves_only=True),
                    transition.actions,
                    transition.rewards,
                    *transition.next_observations.values(include_nested=True, leaves_only=True),
                    transition.dones,
                    transition.terminated,
                )
            )
            num_affordable_steps = int(self.max_memory_fraction * free_memory) // bytes_per_step
            if num_affordable_steps < self.num_slots:
                warnings.warn(
                    f"Reducing replay from {self.num_slots} to {num_affordable_steps} steps per environment"
                    " to fit the configured GPU memory fraction.",
                )
                self.num_slots = num_affordable_steps

        # Ensure the minimum replay window still fits
        if self.num_slots < self.min_steps_per_env:
            raise ValueError(f"Replay capacity must hold at least {self.min_steps_per_env} steps per environment.")

        # Allocate mutable tensors even when collection runs under inference mode
        with torch.inference_mode(False):
            self.observations = TensorDict(
                {
                    key: torch.empty(self.num_slots, *value.shape, dtype=value.dtype, device=self.device)
                    for key, value in transition.observations.items(include_nested=True, leaves_only=True)
                },
                batch_size=[self.num_slots, self.num_envs],
                device=self.device,
            )
            self.actions = torch.empty(
                self.num_slots, *transition.actions.shape, dtype=transition.actions.dtype, device=self.device
            )
            self.rewards = torch.empty(
                self.num_slots, *transition.rewards.shape, dtype=transition.rewards.dtype, device=self.device
            )
            self.next_observations = TensorDict(
                {
                    key: torch.empty(self.num_slots, *value.shape, dtype=value.dtype, device=self.device)
                    for key, value in transition.next_observations.items(include_nested=True, leaves_only=True)
                },
                batch_size=[self.num_slots, self.num_envs],
                device=self.device,
            )
            self.dones = torch.empty(self.num_slots, self.num_envs, dtype=torch.bool, device=self.device)
            self.terminated = torch.empty(self.num_slots, self.num_envs, dtype=torch.bool, device=self.device)
