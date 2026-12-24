# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Partially observable control examples for the Gated DeltaNet model.

Two synthetic tasks are provided. Neither is a substitute for robot training benchmarks.

1. Latency-cue control (``--compare``): a point mass must move to and hold a goal position that is only revealed
   by a brief cue after a random delay. This task demonstrates partial-observation control and PPO integration;
   it does **not** isolate recurrent memory. Position feedback can carry the cue: a hand-crafted memoryless
   policy (``--memoryless-baseline``) aligns the position to a fine grid while the cue is visible and then reads
   the grid to recover the goal, solving the task without any hidden state. The counterexample is reported
   separately and does not participate in the learning-algorithm comparison.

2. Memory control (``--memory-control``): opposite early cues (``+1`` / ``-1``) are shown for two steps, followed
   by a delay and a decision phase whose observations are identical for both contexts. Actions never influence
   the environment state or later observations, so neither previous actions nor the environment state provide a
   bypass. A policy without internal state cannot distinguish the contexts at decision time. The comparison
   trains MLP, GRU, and Gated DeltaNet at an equal interaction budget and additionally evaluates the trained
   recurrent policies with the hidden state zeroed before every step, a causal intervention on memory use.
   An untrained structural probe checks that the module can carry opposite-cue information to identical
   decision-time observations. Structural capacity, policy learning, and causal attribution are reported
   separately; no real-robot benefit is claimed.

Overhead: the Gated DeltaNet recurrence is a sequential per-step Python scan without chunked or fused kernels.
On CPU in these examples its training throughput is several times lower than the GRU path, and its per-env
hidden state is larger (``num_heads * head_k_dim * head_v_dim`` floats per layer).

Export verification (``--export``): the ONNX file is always written; its in-memory wrapper is compared against
the inference policy, and when ``onnxruntime`` is installed the serialized ONNX file is additionally read back
through ONNX Runtime and compared over multiple steps including a mid-rollout reset. The JIT file is exported
and read back only when ``torch.jit.script`` is available (removed in torch 2.16). Each backend reports file
write and serialized-file readback separately. Only ONNX reports a separate in-memory wrapper check.
Comparison failures raise instead of being reported as skips. ``export_verified`` is true only when at least
one serialized-file readback actually passed, so artifacts that were merely written are never claimed as
verified.

Run a single model:

.. code-block:: bash

    python examples/gated_deltanet_latency_cue.py --model gdn --seed 0 --iterations 80 --export

Compare MLP, GRU, and Gated DeltaNet at an equal interaction budget with paired seeds:

.. code-block:: bash

    python examples/gated_deltanet_latency_cue.py --compare --seeds 0 1 2 --iterations 80

Report the memoryless counterexample on the latency-cue task:

.. code-block:: bash

    python examples/gated_deltanet_latency_cue.py --memoryless-baseline --seeds 0 1 2

Run the memory control with the state-zeroing intervention:

.. code-block:: bash

    python examples/gated_deltanet_latency_cue.py --memory-control --seeds 0 1 2 --iterations 80
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import tempfile
import time
import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel
from rsl_rl.modules import GatedDeltaNet
from rsl_rl.runners import OnPolicyRunner


class LatencyCueEnv(VecEnv):
    """Vectorized point-mass task with a delayed, briefly visible goal cue.

    The policy observation is ``[position, goal_cue, cue_visible]`` where ``goal_cue`` equals the goal only while
    the cue is visible and is zero otherwise. A ``privileged`` group exposes ``[position, goal]`` for optional
    asymmetric setups. Actions are velocity commands clipped to ``[-1, 1]``. The reward is the negative distance
    to the goal minus a small action penalty. Episodes end after a fixed horizon and are treated as timeouts.

    The task does not require internal memory: because actions integrate into the observable position, a
    memoryless policy can encode the cue in the position itself (see ``memoryless_baseline_returns``).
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


class OppositeCueEnv(VecEnv):
    """Vectorized delayed-response task isolating internal memory from observation feedback.

    Each episode draws a context ``c in {+1, -1}``. Steps 0-1 show the cue ``[c, 1, 0]``, steps 2 to
    ``episode_length - 3`` show ``[0, 0, 0]``, and the final two decision steps show ``[0, 0, 1]`` — identical
    observations for both contexts. Actions have no effect on the environment state or on any later
    observation, so neither previous actions nor the environment state can carry the context. The reward is
    ``-|action - c|`` on decision steps and zero otherwise, with actions clipped to ``[-1, 1]``. A memoryless
    policy cannot distinguish the contexts at decision time and its best expected return is ``-2`` per episode
    (two decision steps at ``-1`` each); a policy that remembers the cue can reach ``0``. A ``privileged`` group
    exposes ``[c, decision_flag]`` for optional asymmetric setups. Episodes end after a fixed horizon and are
    treated as timeouts.
    """

    def __init__(self, num_envs: int = 16, seed: int = 0, device: str = "cpu", episode_length: int = 8) -> None:
        """Initialize the task and reset all environments with a dedicated seeded generator."""
        if episode_length < 5:
            raise ValueError("episode_length must be at least 5 (2 cue steps, 1 delay step, 2 decision steps).")
        self.num_envs = num_envs
        self.num_actions = 1
        self.max_episode_length = episode_length
        self.episode_length_buf = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.device = device
        self.cfg = {"seed": seed, "episode_length": episode_length}
        self._rng = torch.Generator().manual_seed(seed)
        self._cue_length = 2
        self._decision_start = episode_length - 2
        self._context = torch.zeros(num_envs, device=device)
        self._reset_envs(torch.ones(num_envs, dtype=torch.bool, device=device))

    def get_observations(self) -> TensorDict:
        """Return the context-dependent cue observation and the privileged context observation."""
        t = self.episode_length_buf
        cue_phase = t < self._cue_length
        decision = t >= self._decision_start
        cue = torch.where(cue_phase, self._context, torch.zeros_like(self._context))
        policy = torch.stack([cue, cue_phase.float(), decision.float()], dim=-1)
        privileged = torch.stack([self._context, decision.float()], dim=-1)
        return TensorDict({"policy": policy, "privileged": privileged}, batch_size=[self.num_envs], device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Score the decision-phase action against the hidden context without any action-driven dynamics."""
        action = actions.clamp(-1.0, 1.0).squeeze(-1)
        decision = self.episode_length_buf >= self._decision_start
        rewards = -(action - self._context).abs() * decision.float()
        self.episode_length_buf += 1
        dones = (self.episode_length_buf >= self.max_episode_length).float()
        self._reset_envs(dones.bool())
        return self.get_observations(), rewards, dones, {"time_outs": dones.bool()}

    def _reset_envs(self, mask: torch.Tensor) -> None:
        """Resample the context sign for the masked environments."""
        idx = mask.nonzero(as_tuple=True)[0]
        count = idx.numel()
        if count == 0:
            return
        signs = torch.randint(0, 2, (count,), generator=self._rng).float() * 2.0 - 1.0
        self._context[idx] = signs.to(self.device)
        self.episode_length_buf[idx] = 0


def memoryless_baseline_returns(seeds: list[int] | tuple[int, ...] = (0, 1, 2), num_envs: int = 32) -> list[dict]:
    """Evaluate a hand-crafted memoryless counterexample on the latency-cue task.

    While the cue is visible, the policy drives the position toward the goal-side boundary of a 0.001 grid;
    afterwards it reads the grid alignment to recover the goal sign and moves toward it. It uses only the current
    observation, no hidden state and no privileged information. This counterexample falsifies the claim that the
    latency-cue task requires internal memory; it is not a learning algorithm and does not participate in model
    rankings. Evaluation uses the same fresh seeds as ``evaluate_policy``.
    """
    rows = []
    for seed in seeds:
        env = LatencyCueEnv(num_envs=num_envs, seed=10_000 + seed)
        obs = env.get_observations()
        returns = torch.zeros(num_envs)
        with torch.no_grad():
            for _ in range(env.max_episode_length):
                pos, cue, visible = obs["policy"].unbind(1)
                grid = (1000 * pos).round()
                aligned = (grid - 1000 * pos).abs() < 2e-4
                target = torch.where(cue > 0, (1000 * pos).floor() + 100, (1000 * pos).ceil() - 100)
                action = torch.where(
                    visible.bool(), target / 100 - 10 * pos, torch.where(aligned, (pos.sign() - pos) * 10, 0.0)
                )
                obs, rewards, _, _ = env.step(action[:, None])
                returns += rewards
        rows.append({"baseline": "memoryless", "seed": seed, "eval_return": returns.mean().item()})
    return rows


def structural_memory_probe() -> dict:
    """Untrained structural check that the module can carry opposite-cue information to identical observations.

    Feeds opposite cues to two environments, then identical decision-time observations. With retained state the
    outputs must differ; with the state zeroed before the decision step they must be identical. This checks
    structural capacity only, not policy learning or task performance.
    """
    torch.manual_seed(0)
    module = GatedDeltaNet(3, 16, 1, 4).double()
    cues = torch.zeros(2, 3, dtype=torch.float64)
    cues[0, 0], cues[1, 0], cues[:, 1] = 1.0, -1.0, 1.0
    decision = torch.zeros(2, 3, dtype=torch.float64)
    decision[:, 2] = 1.0
    with torch.no_grad():
        module.reset()
        module(cues)
        retained = module(decision)[0]
        module.reset()
        module(cues)
        module.reset()
        zeroed = module(decision)[0]
    return {
        "retained_outputs_differ": not torch.allclose(retained[0], retained[1], atol=1e-8),
        "zeroed_outputs_identical": torch.allclose(zeroed[0], zeroed[1], atol=1e-12),
    }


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


def evaluate_memory_control(
    runner: OnPolicyRunner, eval_seed: int, num_envs: int = 32, zero_state_each_step: bool = False
) -> tuple[float, float]:
    """Evaluate deterministic returns on the memory control, optionally zeroing the state before every step.

    Zeroing the hidden state each step is a causal intervention: it removes any information carried from the cue
    phase while leaving the trained weights and the observation stream unchanged. For non-recurrent models the
    reset is a no-op.

    Returns:
        Mean episode return and inference throughput in environment steps per second.
    """
    env = OppositeCueEnv(num_envs=num_envs, seed=eval_seed)
    policy = runner.get_inference_policy(device="cpu")
    policy.reset()
    obs = env.get_observations()
    returns = torch.zeros(num_envs)
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(env.max_episode_length):
            if zero_state_each_step:
                policy.reset()
            actions = policy(obs)
            obs, rewards, _, _ = env.step(actions)
            returns += rewards
    elapsed = time.perf_counter() - start
    return returns.mean().item(), num_envs * env.max_episode_length / elapsed


def export_and_verify(runner: OnPolicyRunner, export_dir: str) -> dict[str, object]:
    """Export the policy and report per-backend verification status without overstating what ran.

    Both backends report file writes and readbacks. ONNX also reports the in-memory wrapper comparison.
    A file readback is ``verified`` only when the saved file is loaded and compared against the inference
    policy over multiple steps (including a mid-rollout reset) within tolerance; a comparison mismatch raises
    ``AssertionError`` and is never reported as a skip. A missing ``torch.jit.script`` (removed in torch 2.16)
    or ``onnxruntime`` skips only the affected file readback with an explicit reason while the remaining
    checks still run. ``export_verified`` is true only when at least one serialized-file readback actually
    passed; artifacts that were written but not read back are never claimed as verified.

    Returns:
        Per-backend status dictionaries under ``onnx`` and ``jit`` plus the aggregate ``export_verified``.
    """
    os.makedirs(export_dir, exist_ok=True)
    model = runner.alg.actor
    if not isinstance(model, MLPModel):
        raise TypeError("Expected an MLP, GRU or Gated DeltaNet actor")
    policy = runner.get_inference_policy(device="cpu")
    num_steps, reset_step = 8, 4
    ort = importlib.import_module("onnxruntime") if importlib.util.find_spec("onnxruntime") is not None else None

    runner.export_policy_to_onnx(export_dir)
    onnx_status: dict[str, object] = {"file_written": os.path.join(export_dir, "policy.onnx")}
    onnx_wrapper = model.as_onnx().eval()
    dummy = onnx_wrapper.get_dummy_inputs()  # type: ignore
    input_names: list[str]
    output_names: list[str]
    input_names, output_names = onnx_wrapper.input_names, onnx_wrapper.output_names  # type: ignore
    session = None
    if ort is not None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        session = ort.InferenceSession(str(onnx_status["file_written"]), opts, providers=["CPUExecutionProvider"])
    max_action_diff, max_state_diff = 0.0, 0.0
    env = LatencyCueEnv(num_envs=1, seed=123)
    policy.reset()
    obs = env.get_observations()
    feeds = list(dummy)
    ort_states = [d.numpy().copy() for d in dummy[1:]]
    with torch.no_grad():
        for step in range(num_steps):
            if step == reset_step:
                policy.reset()
                feeds = list(dummy)
                ort_states = [d.numpy().copy() for d in dummy[1:]]
            feeds[0] = torch.cat([obs[g] for g in model.obs_groups], dim=-1)
            expected = policy(obs)
            wrapper_out = onnx_wrapper(*feeds)
            wrapper_out = wrapper_out if isinstance(wrapper_out, tuple) else (wrapper_out,)
            state = model.get_hidden_state()
            if isinstance(state, tuple):
                raise TypeError("Expected a single recurrent state tensor")
            references = (expected,) if state is None else (expected, state)
            torch.testing.assert_close(wrapper_out, references, atol=1e-5, rtol=1e-5)
            max_action_diff = max(max_action_diff, (wrapper_out[0] - expected).abs().max().item())
            if session is not None:
                if step == 0:
                    for ports, names, tensors in (
                        (session.get_inputs(), input_names, dummy),
                        (session.get_outputs(), output_names, references),
                    ):
                        signature = [(port.name, port.type, port.shape) for port in ports]
                        required = [
                            (name, "tensor(float)", list(t.shape)) for name, t in zip(names, tensors, strict=True)
                        ]
                        if signature != required:
                            raise ValueError(f"ONNX signature {signature} does not match {required}")
                inputs = dict(zip(input_names, [feeds[0].numpy(), *ort_states], strict=True))
                ort_out = session.run(None, inputs)
                for j, (actual, reference) in enumerate(zip(ort_out, references, strict=True)):
                    actual_t = torch.from_numpy(actual)
                    torch.testing.assert_close(actual_t, reference, atol=1e-5, rtol=1e-5)
                    diff = (actual_t - reference).abs().max().item()
                    if j == 0:
                        max_action_diff = max(max_action_diff, diff)
                    else:
                        max_state_diff = max(max_state_diff, diff)
                ort_states = ort_out[1:]
            feeds = [feeds[0], *wrapper_out[1:]]
            obs, _, _, _ = env.step(expected)
    onnx_status["wrapper_checked"] = True
    onnx_status["max_action_diff"] = max_action_diff
    onnx_status["max_state_diff"] = max_state_diff if session is not None and len(dummy) > 1 else None
    if session is not None:
        state_diff = f"{max_state_diff:.2e}" if len(dummy) > 1 else "n/a"
        onnx_status["file_readback"] = "verified"
        print(
            f"ONNX: file written; wrapper checked; ONNX Runtime file readback verified "
            f"(max action diff {max_action_diff:.2e}, state diff {state_diff}).",
            flush=True,
        )
    else:
        onnx_status["file_readback"] = "skipped"
        onnx_status["skip_reason"] = "onnxruntime is not installed; the ONNX file was written but not read back"
        print(f"ONNX: file written; wrapper checked; file readback skipped ({onnx_status['skip_reason']}).", flush=True)

    jit_status: dict[str, object]
    if hasattr(torch.jit, "script"):
        runner.export_policy_to_jit(export_dir)
        jit_status = {"file_written": os.path.join(export_dir, "policy.pt")}
        jit_model = torch.jit.load(str(jit_status["file_written"]))
        schema = jit_model.forward.schema
        args = [(arg.name, str(arg.type)) for arg in schema.arguments[1:]]
        if args != [("x", "Tensor")] or [str(ret.type) for ret in schema.returns] != ["Tensor"]:
            raise ValueError(f"Unexpected JIT signature {schema}")
        jit_model.reset()  # type: ignore
        env = LatencyCueEnv(num_envs=1, seed=123)
        policy.reset()
        obs = env.get_observations()
        jit_max_diff = jit_state_diff = 0.0
        with torch.no_grad():
            for step in range(num_steps):
                if step == reset_step:
                    jit_model.reset()  # type: ignore
                    policy.reset()
                expected = policy(obs)
                out = jit_model(obs["policy"])
                torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
                state = model.get_hidden_state()
                if state is not None:
                    actual_state = jit_model.hidden_state
                    torch.testing.assert_close(actual_state, state, atol=1e-5, rtol=1e-5)
                    jit_state_diff = max(jit_state_diff, (actual_state - state).abs().max().item())
                jit_max_diff = max(jit_max_diff, (out - expected).abs().max().item())
                obs, _, _, _ = env.step(expected)
        jit_status["file_readback"] = "verified"
        jit_status["max_action_diff"] = jit_max_diff
        jit_status["max_state_diff"] = jit_state_diff if len(dummy) > 1 else None
        print(f"JIT: file written; file readback verified (max action diff {jit_max_diff:.2e}).", flush=True)
    else:
        jit_status = {
            "file_written": None,
            "file_readback": "skipped",
            "skip_reason": "torch.jit.script is unavailable (removed in torch 2.16)",
        }
        print(f"JIT: export and readback skipped ({jit_status['skip_reason']}).", flush=True)

    readbacks = [onnx_status["file_readback"], jit_status["file_readback"]]
    export_verified = "verified" in readbacks
    print(
        f"export_verified={export_verified} (per-backend statuses above; skipped readbacks are not verified).",
        flush=True,
    )
    return {"onnx": onnx_status, "jit": jit_status, "export_verified": export_verified}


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
    metrics: dict[str, object] = {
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
        report = export_and_verify(runner, os.path.join(log_dir or tempfile.mkdtemp(prefix="gdn_export_"), "exported"))
        metrics["export_verified"] = report["export_verified"]
        metrics["exports"] = {"onnx": report["onnx"], "jit": report["jit"]}
    return metrics


def train_and_evaluate_memory_control(
    model_type: str,
    seed: int,
    iterations: int,
    num_envs: int,
    num_steps: int,
    log_root: str | None = None,
) -> dict:
    """Train one model on the memory control and evaluate with and without per-step state zeroing."""
    torch.manual_seed(seed)
    env = OppositeCueEnv(num_envs=num_envs, seed=seed)
    cfg = make_train_cfg(model_type, num_steps)
    log_dir = os.path.join(log_root, f"memctrl_{model_type}_seed{seed}") if log_root else None
    runner = OnPolicyRunner(env, cfg, log_dir=log_dir, device="cpu")
    start = time.perf_counter()
    runner.learn(num_learning_iterations=iterations)
    wall_time = time.perf_counter() - start
    eval_return, inference_fps = evaluate_memory_control(runner, eval_seed=10_000 + seed)
    zeroed_return, _ = evaluate_memory_control(runner, eval_seed=10_000 + seed, zero_state_each_step=True)
    return {
        "model": model_type,
        "seed": seed,
        "actor_params": sum(p.numel() for p in runner.alg.actor.parameters()),
        "critic_params": sum(p.numel() for p in runner.alg.critic.parameters()),
        "eval_return": eval_return,
        "eval_return_zeroed": zeroed_return,
        "inference_steps_per_s": inference_fps,
        "train_wall_s": wall_time,
        "train_env_steps_per_s": iterations * num_envs * num_steps / wall_time,
    }


def main() -> None:
    """Parse arguments and run a single training, a paired-seed comparison, or a memory-control experiment."""
    parser = argparse.ArgumentParser(description="Latency-cue and memory-control PPO examples for Gated DeltaNet.")
    parser.add_argument("--model", choices=["mlp", "gru", "gdn"], default="gdn")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--compare", action="store_true")
    parser.add_argument("--memory-control", action="store_true")
    parser.add_argument("--memoryless-baseline", action="store_true")
    parser.add_argument("--export", action="store_true")
    parser.add_argument("--log-root", type=str, default=None)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)

    if args.memoryless_baseline:
        rows = memoryless_baseline_returns(args.seeds)
        for row in rows:
            print(json.dumps(row), flush=True)
        print("\n| baseline | seed | eval return |")
        print("|---|---|---|")
        for row in rows:
            print(f"| memoryless | {row['seed']} | {row['eval_return']:.2f} |")
        return

    if args.memory_control:
        num_steps = args.num_steps if args.num_steps is not None else 16
        print(json.dumps({"structural_probe": structural_memory_probe()}), flush=True)
        rows = []
        for seed in args.seeds:
            for model_type in ("mlp", "gru", "gdn"):
                metrics = train_and_evaluate_memory_control(
                    model_type, seed, args.iterations, args.num_envs, num_steps, args.log_root
                )
                rows.append(metrics)
                print(json.dumps(metrics), flush=True)
        print(
            "\n| model | seed | params (actor+critic) | eval return | zeroed eval return "
            "| train env steps/s | inference steps/s |"
        )
        print("|---|---|---|---|---|---|---|")
        for row in rows:
            params = row["actor_params"] + row["critic_params"]
            print(
                f"| {row['model']} | {row['seed']} | {params} | {row['eval_return']:.2f} "
                f"| {row['eval_return_zeroed']:.2f} | {row['train_env_steps_per_s']:.0f} "
                f"| {row['inference_steps_per_s']:.0f} |"
            )
        return

    num_steps = args.num_steps if args.num_steps is not None else 32
    if args.compare:
        rows = []
        for seed in args.seeds:
            for model_type in ("mlp", "gru", "gdn"):
                metrics = train_and_evaluate(model_type, seed, args.iterations, args.num_envs, num_steps, args.log_root)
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
            args.model, args.seed, args.iterations, args.num_envs, num_steps, args.log_root, args.export
        )
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
