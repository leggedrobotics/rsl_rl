# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import torch
from abc import ABC, abstractmethod
from tensordict import TensorDict


class VecEnv(ABC):
    """Abstract class for a vectorized environment.

    The vectorized environment is a collection of environments that are synchronized. This means that the same type of
    action is applied to all environments and the same type of observation is returned from all environments.
    """

    num_envs: int
    """Number of environments."""

    num_actions: int
    """Number of actions."""

    max_episode_length: int | torch.Tensor
    """Maximum episode length.

    The maximum episode length can be a scalar or a tensor. If it is a scalar, it is the same for all environments.
    If it is a tensor, it is the maximum episode length for each environment. This is useful for dynamic episode
    lengths.
    """

    episode_length_buf: torch.Tensor
    """Buffer for current episode lengths."""

    device: torch.device | str
    """Device to use."""

    cfg: dict | object
    """Configuration object."""

    @abstractmethod
    def get_observations(self) -> TensorDict:
        """Return the current observations.

        Returns:
            The observations from the environment.

        .. note::
            The environment may return its own observation buffers and overwrite them in place on the next
            :meth:`step` call. The implemented algorithms copy observations before calling :meth:`step`.
        """
        raise NotImplementedError

    @abstractmethod
    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Apply input action to the environment.

        Args:
            actions: Input actions to apply. Shape: (num_envs, num_actions)

        Returns:
            A tuple containing:

            - observations: Observations from the environment.
            - rewards: Rewards from the environment. Shape: (num_envs,)
            - dones: Done flags from the environment. Shape: (num_envs,)
            - extras: Extra information from the environment.

        Observations:
            The observations TensorDict usually contains multiple observation groups. The `obs_groups`
            dictionary of the runner configuration specifies which observation groups are used for which
            purpose, i.e., it maps from required observation sets (e.g. actor) to lists of observation groups.
            The observation sets (keys of the `obs_groups` dictionary) currently used by rsl_rl are:

            - "actor": Specified observation groups are used as input to the actor model.
            - "critic": Specified observation groups are used as input to the critic model.
            - "student": Specified observation groups are used as input to the student model.
            - "teacher": Specified observation groups are used as input to the teacher model.
            - "rnd_state": Specified observation groups are used as input to the RND extension.
            - "state", "goal", "context", "labels", "prev_action", "prev_prev_action": Used by SHAC, see the
              configuration guide.

            Incomplete or incorrect configurations are handled in the `resolve_obs_groups()` function in
            `rsl_rl/utils/utils.py`, which provides detailed information on the expected configuration.

            .. note::
                The environment may overwrite observation buffers returned by :meth:`get_observations` or a previous
                :meth:`step` call in place. The built-in algorithms copy the observations they keep before stepping
                the environment.

        Extras:
            The extras dictionary provides additional transition data and optional metrics for logging. rsl_rl uses
            the following keys:

            - "time_outs" (torch.Tensor): Boolean flags of shape ``(num_envs,)``. ``True`` when an episode ends
              because it reaches a time limit without reaching a terminal state. This distinguishes timeouts from
              terminal states.

            - "final_obs" (TensorDict): Observations after the final action of each episode, before resets, post-step
              events, or command resampling. SAC requires this key whenever an environment is done, so it can store
              the correct next observation for that transition. Include the groups used by the actor and critics,
              with the same shapes and device as the returned observations. Keep the tensors unchanged until
              ``process_env_step()`` has recorded the transition.

            - "final_obs_every_step" (bool): Set to True when ``final_obs`` contains pre-event successors from every
              environment on every step. The learned dynamics extension then cuts model-fitting windows after interval
              edits such as pushes. By default, only the final observations of finished environments are read, and
              the learned dynamics extension takes the returned observations as the successors of the others.

            - "log" (dict[str, float | torch.Tensor]): Additional information for logging and debugging purposes.
               The key should be a string and start with "/" for namespacing. The value can be a scalar or a
               tensor. If it is a tensor, the mean of the tensor is used for logging.

            - "images" (dict[str, torch.Tensor]): Images to log, keyed by tag, with shape ``(H, W, C)`` and values in
              ``[0, 255]`` (uint8) or ``[0, 1]`` (float). The latest image of each tag is logged once per iteration.
        """
        raise NotImplementedError
