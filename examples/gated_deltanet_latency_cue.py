# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Partially observable latency-cue control example for the Gated DeltaNet model.

A point mass must move to and hold a goal position that is only revealed by a brief cue after a random delay.
After the cue ends, the goal is occluded, so the policy must remember it to collect reward. This synthetic task
isolates recurrent memory and is not a substitute for robot training benchmarks.

Run a single model:

.. code-block:: bash

    python examples/gated_deltanet_latency_cue.py --model gdn --seed 0 --iterations 80 --export

Compare MLP, GRU, and Gated DeltaNet at an equal interaction budget with paired seeds:

.. code-block:: bash

    python examples/gated_deltanet_latency_cue.py --compare --seeds 0 1 2 --iterations 80
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv
from rsl_rl.runners import OnPolicyRunner


class LatencyCueEnv(VecEnv):
    """Vectorized point-mass task with a delayed, briefly visible goal cue.

    The policy observation is ``[position, goal_cue, cue_visible]`` where ``goal_cue`` equals the goal only while
    the cue is visible and is zero otherwise. A ``privileged`` group exposes ``[position, goal]`` for optional
    asymmetric setups. Actions are velocity commands clipped to ``[-1, 1]``. The reward is the negative distance
    to the goal minus a small action penalty. Episodes end after a fixed horizon and are treated as timeouts.
    """

    def __init__(self, num_envs: int = 16, seed: int = 0, device: str = "cpu", episode_length: int = 64) -> None:
        """Initialize the task and reset all environments with a dedicated seeded generator."""
        self.num_envs = num_envs
        self.num_actions = 1
        self.max_episode_length = episode_length
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.device = device
        self.cfg = {"seed": seed, "episode_length": episode_length}
        self._rng = torch.Generator().manual_seed(seed)
        self._dt = 0.1
        self._cue_length = 2
        self._pos = torch.zeros(num_envs, device=device)
        self._goal = torch.zeros(num_envs, device=device)
        self._cue_delay = torch.zeros(num_envs, dtype=torch.long, device=device)
        self._reset_envs(torch.ones(num_envs, dtype=torch.bool, device=device))

    def get_observations(self) -> TensorDict:
        """Return the partial policy observation and the privileged full-state observation."""
        t = self.episode_length_buf
        visible = (t >= self._cue_delay) & (t < self._cue_delay + self._cue_length)
        cue = torch.where(visible, self._goal, torch.zeros_like(self._goal))
        policy = torch.stack([self._pos, cue, visible.float()], dim=-1)
        privileged = torch.stack([self._pos, self._goal], dim=-1)
        return TensorDict({"policy": policy, "privileged": privileged}, batch_size=[self.num_envs], device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Integrate the clipped velocity command, compute rewards, and reset finished environments."""
        action = actions.clamp(-1.0, 1.0).squeeze(-1)
        self._pos = (self._pos + self._dt * action).clamp(-2.0, 2.0)
        self.episode_length_buf += 1
        rewards = -(self._pos - self._goal).abs() - 0.01 * action.abs()
        dones = (self.episode_length_buf >= self.max_episode_length).float()
        self._reset_envs(dones.bool())
        return self.get_observations(), rewards, dones, {"time_outs": dones.bool()}

    def _reset_envs(self, mask: torch.Tensor) -> None:
        """Resample position, goal sign, and cue delay for the masked environments."""
        idx = mask.nonzero(as_tuple=True)[0]
        count = idx.numel()
        if count == 0:
            return
        self._pos[idx] = torch.empty(count).uniform_(-0.2, 0.2, generator=self._rng).to(self.device)
        signs = torch.randint(0, 2, (count,), generator=self._rng).float() * 2.0 - 1.0
        self._goal[idx] = signs.to(self.device)
        self._cue_delay[idx] = torch.randint(0, 9, (count,), generator=self._rng).to(self.device)
        self.episode_length_buf[idx] = 0


def make_train_cfg(model_type: str, num_steps: int) -> dict:
    """Build a PPO configuration selecting the requested model for actor and critic.

    Args:
        model_type: One of ``"mlp"``, ``"gru"``, or ``"gdn"``.
        num_steps: Rollout steps per environment per iteration.
    """
    cfg: dict = {
        "num_steps_per_env": num_steps,
        "save_interval": 1000,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 4,
            "num_mini_batches": 4,
            "clip_param": 0.2,
            "gamma": 0.99,
            "lam": 0.95,
            "entropy_coef": 0.005,
            "learning_rate": 3e-4,
            "schedule": "adaptive",
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }
    distribution_cfg = {"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}
    if model_type == "mlp":
        actor: dict = {"class_name": "MLPModel", "hidden_dims": [64, 64], "activation": "elu"}
        critic: dict = {"class_name": "MLPModel", "hidden_dims": [64, 64], "activation": "elu"}
    elif model_type == "gru":
        actor = {
            "class_name": "RNNModel",
            "hidden_dims": [64],
            "rnn_type": "gru",
            "rnn_hidden_dim": 64,
            "rnn_num_layers": 1,
        }
        critic = {"class_name": "RNNModel", "hidden_dims": [64], "rnn_type": "gru", "rnn_hidden_dim": 64}
    elif model_type == "gdn":
        actor = {
            "class_name": "GatedDeltaNetModel",
            "hidden_dims": [64],
            "gdn_hidden_dim": 64,
            "gdn_num_layers": 1,
            "gdn_num_heads": 4,
        }
        critic = {
            "class_name": "GatedDeltaNetModel",
            "hidden_dims": [64],
            "gdn_hidden_dim": 64,
            "gdn_num_layers": 1,
            "gdn_num_heads": 4,
        }
    else:
        raise ValueError(f"Unknown model type: {model_type}")
    cfg["actor"] = {**actor, "distribution_cfg": distribution_cfg}
    cfg["critic"] = critic
    return cfg


def evaluate_policy(runner: OnPolicyRunner, eval_seed: int, num_envs: int = 32) -> tuple[float, float]:
    """Evaluate deterministic returns on a fresh environment and measure inference throughput.

    Returns:
        Mean episode return and inference throughput in environment steps per second.
    """
    env = LatencyCueEnv(num_envs=num_envs, seed=eval_seed)
    policy = runner.get_inference_policy(device="cpu")
    policy.reset()
    obs = env.get_observations()
    returns = torch.zeros(num_envs)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(env.max_episode_length):
            actions = policy(obs)
            obs, rewards, _, _ = env.step(actions)
            returns += rewards
    elapsed = time.perf_counter() - start
    return returns.mean().item(), num_envs * env.max_episode_length / elapsed


def export_and_verify(runner: OnPolicyRunner, export_dir: str) -> None:
    """Export the policy to JIT and ONNX and verify the JIT readback reproduces multi-step inference."""
    runner.export_policy_to_jit(export_dir)
    runner.export_policy_to_onnx(export_dir)
    jit_model = torch.jit.load(os.path.join(export_dir, "policy.pt"))
    jit_model.reset()
    env = LatencyCueEnv(num_envs=1, seed=123)
    policy = runner.get_inference_policy(device="cpu")
    policy.reset()
    obs = env.get_observations()
    with torch.no_grad():
        for _ in range(3):
            expected = policy(obs)
            torch.testing.assert_close(expected, jit_model(obs["policy"]), atol=1e-5, rtol=1e-5)
            obs, _, _, _ = env.step(expected)


def train_and_evaluate(
    model_type: str,
    seed: int,
    iterations: int,
    num_envs: int,
    num_steps: int,
    log_root: str | None = None,
    export: bool = False,
) -> dict:
    """Train one model with PPO at a fixed interaction budget and collect comparison metrics."""
    torch.manual_seed(seed)
    env = LatencyCueEnv(num_envs=num_envs, seed=seed)
    cfg = make_train_cfg(model_type, num_steps)
    log_dir = os.path.join(log_root, f"{model_type}_seed{seed}") if log_root else None
    runner = OnPolicyRunner(env, cfg, log_dir=log_dir, device="cpu")
    start = time.perf_counter()
    runner.learn(num_learning_iterations=iterations)
    wall_time = time.perf_counter() - start
    eval_return, inference_fps = evaluate_policy(runner, eval_seed=10_000 + seed)
    metrics = {
        "model": model_type,
        "seed": seed,
        "actor_params": sum(p.numel() for p in runner.alg.actor.parameters()),
        "critic_params": sum(p.numel() for p in runner.alg.critic.parameters()),
        "eval_return": eval_return,
        "inference_steps_per_s": inference_fps,
        "train_wall_s": wall_time,
        "train_env_steps_per_s": iterations * num_envs * num_steps / wall_time,
    }
    if export:
        export_and_verify(runner, os.path.join(log_dir or tempfile.mkdtemp(prefix="gdn_export_"), "exported"))
        metrics["export_verified"] = True
    return metrics


def main() -> None:
    """Parse arguments and run a single training or a paired-seed model comparison."""
    parser = argparse.ArgumentParser(description="Latency-cue PPO example for the Gated DeltaNet model.")
    parser.add_argument("--model", choices=["mlp", "gru", "gdn"], default="gdn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--num-steps", type=int, default=32)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--log-root", type=str, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    if args.compare:
        rows = []
        for seed in args.seeds:
            for model_type in ("mlp", "gru", "gdn"):
                metrics = train_and_evaluate(
                    model_type, seed, args.iterations, args.num_envs, args.num_steps, args.log_root
                )
                rows.append(metrics)
                print(json.dumps(metrics), flush=True)
        print("\n| model | seed | params (actor+critic) | eval return | train env steps/s | inference steps/s |")
        print("|---|---|---|---|---|---|")
        for row in rows:
            params = row["actor_params"] + row["critic_params"]
            print(
                f"| {row['model']} | {row['seed']} | {params} | {row['eval_return']:.2f} "
                f"| {row['train_env_steps_per_s']:.0f} | {row['inference_steps_per_s']:.0f} |"
            )
    else:
        metrics = train_and_evaluate(
            args.model, args.seed, args.iterations, args.num_envs, args.num_steps, args.log_root, args.export
        )
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
