# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the OnPolicyRunner."""

from __future__ import annotations

import copy
import pathlib
import sys
import tempfile
import torch
from tensordict import TensorDict

import pytest

from rsl_rl.env import VecEnv
from rsl_rl.models import CNNModel, MLPModel, RNNModel
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.utils import LogWriter

NUM_ENVS = 4
OBS_DIM = 8
NUM_ACTIONS = 4
MAX_EP_LEN = 50
IMG_C, IMG_H, IMG_W = 1, 16, 16


class DummyEnv(VecEnv):
    """Minimal VecEnv that returns random observations and rewards."""

    def __init__(self, device: str = "cpu", include_image: bool = False) -> None:  # noqa: D107
        self.num_envs = NUM_ENVS
        self.num_actions = NUM_ACTIONS
        self.max_episode_length = MAX_EP_LEN
        self.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.long, device=device)
        self.device = device
        self.cfg = {}
        self._include_image = include_image

    def get_observations(self) -> TensorDict:  # noqa: D102
        data: dict = {"policy": torch.randn(self.num_envs, OBS_DIM, device=self.device)}
        if self._include_image:
            data["image"] = torch.randn(self.num_envs, IMG_C, IMG_H, IMG_W, device=self.device)
        return TensorDict(data, batch_size=[self.num_envs], device=self.device)

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:  # noqa: D102
        self.episode_length_buf += 1
        dones = (self.episode_length_buf >= self.max_episode_length).float()
        self.episode_length_buf[dones.bool()] = 0
        obs = self.get_observations()
        rewards = torch.randn(self.num_envs, device=self.device)
        extras = {"time_outs": torch.zeros(self.num_envs, device=self.device)}
        return obs, rewards, dones, extras


def _make_train_cfg(model_type: str = "mlp") -> dict:
    """Return a minimal training configuration for PPO.

    Args:
        model_type: One of ``"mlp"``, ``"rnn"``, or ``"cnn"``.
    """
    cfg: dict = {
        "num_steps_per_env": 8,
        "save_interval": 100,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "algorithm": {
            "class_name": "PPO",
            "num_learning_epochs": 2,
            "num_mini_batches": 2,
        },
    }
    if model_type == "rnn":
        cfg["actor"] = {
            "class_name": "RNNModel",
            "hidden_dims": [32],
            "rnn_type": "gru",
            "rnn_hidden_dim": 16,
            "rnn_num_layers": 1,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
            },
        }
        cfg["critic"] = {
            "class_name": "RNNModel",
            "hidden_dims": [32],
            "rnn_type": "gru",
            "rnn_hidden_dim": 16,
            "rnn_num_layers": 1,
        }
    elif model_type == "cnn":
        cfg["obs_groups"] = {
            "actor": ["policy", "image"],
            "critic": ["policy", "image"],
        }
        cnn_cfg = {
            "output_channels": [4],
            "kernel_size": 3,
            "stride": 2,
        }
        cfg["actor"] = {
            "class_name": "CNNModel",
            "hidden_dims": [32],
            "activation": "elu",
            "cnn_cfg": cnn_cfg,
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
            },
        }
        cfg["critic"] = {
            "class_name": "CNNModel",
            "hidden_dims": [32],
            "activation": "elu",
            "cnn_cfg": cnn_cfg,
        }
    else:
        cfg["actor"] = {
            "class_name": "MLPModel",
            "hidden_dims": [32, 32],
            "activation": "elu",
            "distribution_cfg": {
                "class_name": "GaussianDistribution",
            },
        }
        cfg["critic"] = {
            "class_name": "MLPModel",
            "hidden_dims": [32, 32],
            "activation": "elu",
        }
    return cfg


def _build_runner(log_dir: str | None = None, model_type: str = "mlp") -> OnPolicyRunner:
    """Construct a runner with a DummyEnv and minimal config."""
    env = DummyEnv(include_image=(model_type == "cnn"))
    cfg = _make_train_cfg(model_type)
    return OnPolicyRunner(env, cfg, log_dir=log_dir, device="cpu")


class TestRunnerConstruction:
    """Tests for constructing the runner and its components."""

    def test_runner_creates_algorithm(self) -> None:
        """Runner should instantiate a PPO algorithm with actor and critic."""
        runner = _build_runner()
        assert runner.alg is not None
        assert runner.alg.actor is not None
        assert runner.alg.critic is not None

    def test_runner_sets_initial_iteration(self) -> None:
        """A fresh runner has no completed iteration."""
        runner = _build_runner()
        assert runner.current_learning_iteration is None


class TestLearnLoop:
    """Tests that the learn loop runs and updates parameters."""

    @pytest.mark.parametrize("model_type", ["mlp", "rnn", "cnn"])
    def test_learn_updates_parameters(self, model_type: str) -> None:
        """Actor parameters should change after a learning iteration."""
        runner = _build_runner(model_type=model_type)
        params_before = {n: p.clone() for n, p in runner.alg.actor.named_parameters()}
        runner.learn(num_learning_iterations=2)
        changed = any(not torch.equal(params_before[n], p) for n, p in runner.alg.actor.named_parameters())
        assert changed, "Actor parameters should have changed after learning"

    def test_learn_advances_iteration_counter(self) -> None:
        """current_learning_iteration should reflect completed iterations."""
        runner = _build_runner()
        runner.learn(num_learning_iterations=3)
        assert runner.current_learning_iteration == 2

    def test_learn_calls_iteration_callbacks(self, tmp_path: pathlib.Path) -> None:
        """Iteration callbacks should run once per iteration and the statistics they add should be logged."""
        cfg = _make_train_cfg()
        cfg["logger"] = {"class_name": ScalarRecordingWriter}
        runner = OnPolicyRunner(DummyEnv(), cfg, log_dir=str(tmp_path), device="cpu")
        calls = []

        def callback(callback_runner: OnPolicyRunner, it: int, loss_dict: dict, stats_dict: dict) -> None:
            calls.append((callback_runner, it, loss_dict))
            stats_dict["Custom/iteration"] = it

        runner.iteration_callbacks.append(callback)
        runner.learn(num_learning_iterations=3)
        assert [it for _, it, _ in calls] == [0, 1, 2]
        assert all(callback_runner is runner and "surrogate" in loss_dict for callback_runner, _, loss_dict in calls)
        assert runner.logger.writer.scalars["Custom/iteration"] == [(0, 0), (1, 1), (2, 2)]


class TestSaveLoad:
    """Tests for checkpoint save and load."""

    def test_resume_from_checkpoint_saved_before_training(self, tmp_path: pathlib.Path) -> None:
        """A manual checkpoint can be saved and resumed before any iterations have completed."""
        runner = _build_runner(log_dir=str(tmp_path))
        runner.learn(num_learning_iterations=0)
        assert not list(tmp_path.glob("*.pt"))

        path = str(tmp_path / "pretraining.pt")
        runner.save(path)
        resumed = _build_runner()
        resumed.load(path)
        assert resumed.current_learning_iteration is None
        resumed.learn(num_learning_iterations=1)
        assert resumed.current_learning_iteration == 0

    def test_resume_from_first_automatic_checkpoint(self, tmp_path: pathlib.Path) -> None:
        """The checkpoint for completed iteration zero resumes at iteration one."""
        runner = _build_runner(log_dir=str(tmp_path))
        runner.learn(num_learning_iterations=1)
        resumed = _build_runner()
        resumed.load(str(tmp_path / "model_0.pt"))
        assert resumed.current_learning_iteration == 0
        resumed.learn(num_learning_iterations=1)
        assert resumed.current_learning_iteration == 1

    @pytest.mark.parametrize("model_type", ["mlp", "rnn", "cnn"])
    def test_load_restores_parameters(self, model_type: str) -> None:
        """Loading a checkpoint should restore model parameters exactly."""
        runner = _build_runner(model_type=model_type)
        runner.learn(num_learning_iterations=2)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            runner.save(f.name)
            saved_actor = copy.deepcopy(runner.alg.actor.state_dict())

            runner.learn(num_learning_iterations=2)
            assert not all(torch.equal(saved_actor[k], v) for k, v in runner.alg.actor.state_dict().items()), (
                "Parameters should have changed after additional training"
            )

            runner.load(f.name)
            for key, param in runner.alg.actor.state_dict().items():
                assert torch.equal(saved_actor[key], param), f"Parameter '{key}' not restored after load"

    def test_load_restores_iteration(self) -> None:
        """Loading a checkpoint should restore the iteration counter."""
        runner = _build_runner()
        runner.learn(num_learning_iterations=3)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            runner.save(f.name)
            saved_iter = runner.current_learning_iteration

            runner.learn(num_learning_iterations=2)
            assert runner.current_learning_iteration != saved_iter

            runner.load(f.name)
            assert runner.current_learning_iteration == saved_iter

    def test_resume_continues_after_saved_iteration(self, tmp_path: pathlib.Path) -> None:
        """Resuming from a checkpoint should not re-run the saved iteration."""
        runner = _build_runner()
        runner.learn(num_learning_iterations=3)  # iterations 0, 1, 2
        path = str(tmp_path / "model_2.pt")
        runner.save(path)
        resumed = _build_runner()
        resumed.load(path)
        assert resumed.current_learning_iteration == 2
        resumed.learn(num_learning_iterations=2)  # iterations 3, 4
        assert resumed.current_learning_iteration == 4

    def test_consecutive_learn_calls_do_not_repeat_iterations(self) -> None:
        """Calling learn() twice should continue the iteration count."""
        runner = _build_runner()
        runner.learn(num_learning_iterations=2)  # iterations 0, 1
        runner.learn(num_learning_iterations=2)  # iterations 2, 3
        assert runner.current_learning_iteration == 3

    def test_load_restores_normalization_stats(self) -> None:
        """Running-mean stats should be identical after save and load."""
        cfg = _make_train_cfg("mlp")
        cfg["actor"]["obs_normalization"] = True
        cfg["critic"]["obs_normalization"] = True

        runner = OnPolicyRunner(DummyEnv(), cfg, log_dir=None, device="cpu")
        runner.learn(num_learning_iterations=2)

        with tempfile.NamedTemporaryFile(suffix=".pt") as f:
            runner.save(f.name)
            saved_state = copy.deepcopy(runner.alg.actor.state_dict())

            cfg2 = _make_train_cfg("mlp")
            cfg2["actor"]["obs_normalization"] = True
            cfg2["critic"]["obs_normalization"] = True
            runner2 = OnPolicyRunner(DummyEnv(), cfg2, log_dir=None, device="cpu")
            runner2.load(f.name)

            for key, param in runner2.alg.actor.state_dict().items():
                assert torch.equal(saved_state[key], param), f"Normalization stat '{key}' not restored after load"


class TestInferencePolicy:
    """Tests for get_inference_policy and the returned callable."""

    @pytest.mark.parametrize("model_type", ["mlp", "rnn", "cnn"])
    def test_inference_policy_produces_actions(self, model_type: str) -> None:
        """The inference policy should return a tensor with the correct action shape."""
        runner = _build_runner(model_type=model_type)
        policy = runner.get_inference_policy()
        obs = runner.env.get_observations()
        actions = policy(obs)
        assert actions.shape == (NUM_ENVS, NUM_ACTIONS)

    def test_inference_loop(self) -> None:
        """Simulate a replay loop: step the env with policy outputs for several steps."""
        runner = _build_runner()
        runner.learn(num_learning_iterations=1)
        policy = runner.get_inference_policy()

        obs = runner.env.get_observations()
        for _ in range(5):
            actions = policy(obs)
            obs, rewards, _dones, _extras = runner.env.step(actions)
            assert rewards.shape == (NUM_ENVS,)


class TestDeterministicTraining:
    """Two seeded training runs should produce identical results."""

    @staticmethod
    def _seeded_train(seed: int, model_type: str = "mlp") -> dict[str, torch.Tensor]:
        """Run a short training loop with a fixed seed and return actor state_dict."""
        torch.manual_seed(seed)
        runner = _build_runner(model_type=model_type)
        runner.learn(num_learning_iterations=3)
        return {k: v.clone() for k, v in runner.alg.actor.state_dict().items()}

    @pytest.mark.parametrize("model_type", ["mlp", "rnn", "cnn"])
    def test_reproducibility(self, model_type: str) -> None:
        """Two training runs with the same seed should yield identical parameters."""
        run_a = self._seeded_train(seed=42, model_type=model_type)
        run_b = self._seeded_train(seed=42, model_type=model_type)
        for key in run_a:
            assert torch.equal(run_a[key], run_b[key]), f"Parameter '{key}' differs between seeded runs"

    def test_different_seeds_diverge(self) -> None:
        """Different seeds should produce different parameters."""
        run_a = self._seeded_train(seed=42)
        run_b = self._seeded_train(seed=99)
        any_different = any(not torch.equal(run_a[k], run_b[k]) for k in run_a)
        assert any_different, "Different seeds should produce different parameters"


class LifecycleRecordingWriter(LogWriter):
    """LogWriter that records calls to stop and abort."""

    def __init__(self, log_dir: str) -> None:  # noqa: D107
        self.calls: list[str] = []

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:  # noqa: D102
        pass

    def stop(self) -> None:  # noqa: D102
        self.calls.append("stop")

    def abort(self) -> None:  # noqa: D102
        self.calls.append("abort")


class ScalarRecordingWriter(LogWriter):
    """LogWriter that records logged scalars by tag."""

    def __init__(self, log_dir: str) -> None:  # noqa: D107
        self.scalars: dict[str, list[tuple[int, float]]] = {}

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:  # noqa: D102
        self.scalars.setdefault(tag, []).append((global_step, scalar_value))


class InterruptedEnv(DummyEnv):
    """DummyEnv whose step raises as if the user pressed Ctrl-C."""

    def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:  # noqa: D102
        raise KeyboardInterrupt


class TestLoggingWriterLifecycle:
    """Tests that the learn loop closes the logging writer on success and on failure."""

    def test_learn_aborts_writer_when_training_raises(self, tmp_path: pathlib.Path) -> None:
        """An interrupted training run should abort the writer and re-raise."""
        cfg = _make_train_cfg()
        cfg["logger"] = {"class_name": LifecycleRecordingWriter}
        runner = OnPolicyRunner(InterruptedEnv(), cfg, log_dir=str(tmp_path), device="cpu")
        with pytest.raises(KeyboardInterrupt):
            runner.learn(num_learning_iterations=2)
        assert runner.logger.writer.calls == ["abort"]

    def test_learn_stops_writer_when_training_completes(self, tmp_path: pathlib.Path) -> None:
        """A successful training run should stop the writer and never abort it."""
        cfg = _make_train_cfg()
        cfg["logger"] = {"class_name": LifecycleRecordingWriter}
        runner = OnPolicyRunner(DummyEnv(), cfg, log_dir=str(tmp_path), device="cpu")
        runner.learn(num_learning_iterations=2)
        assert runner.logger.writer.calls == ["stop"]


def test_jit_export_uses_evaluation_mode(tmp_path: pathlib.Path) -> None:
    """Deployment modules use evaluation-mode statistics."""
    runner = _build_runner()
    runner.export_policy_to_jit(str(tmp_path))
    assert not torch.jit.load(str(tmp_path / "policy.pt")).training


def test_tensor_episode_length_limits() -> None:
    """Floating per-environment limits preserve the environment's integer buffer dtype and bounds."""
    runner = _build_runner()
    runner.env.max_episode_length = torch.tensor([1.5, 2.25, 3.75, 8.5])
    runner.env.episode_length_buf = torch.zeros(NUM_ENVS, dtype=torch.int32)
    runner.learn(0, init_at_random_ep_len=True)
    assert runner.env.episode_length_buf.dtype == torch.int32
    assert (runner.env.episode_length_buf >= 0).all()
    assert (runner.env.episode_length_buf < runner.env.max_episode_length).all()


def test_load_without_optimizer_restores_models_and_iteration(tmp_path: pathlib.Path) -> None:
    """Fresh optimizer state can accompany a full checkpoint model restore."""
    runner = _build_runner()
    runner.learn(1)
    runner.current_learning_iteration = 7
    path = str(tmp_path / "model.pt")
    runner.save(path)
    restored = _build_runner()
    load_cfg = restored.alg.get_default_load_cfg()
    load_cfg["optimizer"] = False
    restored.load(path, load_cfg=load_cfg)
    assert restored.current_learning_iteration == 7
    assert not restored.alg.optimizer.state
    for expected, actual in zip(runner.alg.actor.parameters(), restored.alg.actor.parameters()):
        torch.testing.assert_close(actual, expected)


def test_nonfinite_environment_outputs_raise_before_the_update() -> None:
    """NaN rewards are reported at the end of the rollout, before the policy is updated."""

    class NanRewardEnv(DummyEnv):
        def step(self, actions: torch.Tensor) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
            obs, rewards, dones, extras = super().step(actions)
            return obs, torch.full_like(rewards, torch.nan), dones, extras

    runner = OnPolicyRunner(NanRewardEnv(), _make_train_cfg())
    before = [p.detach().clone() for p in runner.alg.actor.parameters()]
    with pytest.raises(ValueError, match="rewards"):
        runner.learn(1)
    assert all(torch.equal(a, b) for a, b in zip(before, runner.alg.actor.parameters()))


def test_learn_rejects_nonfinite_environment_outputs_on_another_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    """A finite rank stops before the learner update when another rank reports nonfinite outputs."""
    runner = OnPolicyRunner(DummyEnv(), _make_train_cfg())
    runner.is_distributed = True
    monkeypatch.setattr(runner.alg, "broadcast_parameters", lambda: None)

    def report_invalid_peer(flag: torch.Tensor, op: torch.distributed.ReduceOp) -> None:
        assert not flag and op == torch.distributed.ReduceOp.MAX
        flag.fill_(1)

    monkeypatch.setattr(torch.distributed, "all_reduce", report_invalid_peer)
    with pytest.raises(ValueError, match="another rank"):
        runner.learn(1)


def _make_executorch_policy(model_type: str, distribution: str = "GaussianDistribution") -> MLPModel:
    """Create a policy whose observation normalization and batch norm statistics differ from the identity."""
    obs = TensorDict({"policy": 3.0 * torch.randn(NUM_ENVS, OBS_DIM) + 1.0}, batch_size=[NUM_ENVS])
    obs_groups = {"actor": ["policy"]}
    kwargs: dict[str, object] = {
        "hidden_dims": [16],
        "obs_normalization": True,
        "distribution_cfg": {"class_name": distribution},
    }
    if model_type == "mlp":
        policy = MLPModel(obs, obs_groups, "actor", NUM_ACTIONS, **kwargs)
    elif model_type in ("gru", "lstm"):
        policy = RNNModel(obs, obs_groups, "actor", NUM_ACTIONS, rnn_type=model_type, rnn_hidden_dim=8, **kwargs)
    else:
        obs["image"] = torch.randn(NUM_ENVS, 3, 8, 8)
        obs["depth"] = torch.randn(NUM_ENVS, 1, 8, 8)
        obs_groups = {"actor": ["policy", "image", "depth"]}
        cnn_cfg = {
            "image": {"output_channels": [4], "kernel_size": 3, "activation": "elu", "norm": "batch"},
            "depth": {"output_channels": [4], "kernel_size": 3, "max_pool": True, "global_pool": "avg"},
        }
        policy = CNNModel(obs, obs_groups, "actor", NUM_ACTIONS, cnn_cfg=cnn_cfg, **kwargs)
        for module in policy.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.running_mean.uniform_(-1.0, 1.0)  # type: ignore
                module.running_var.uniform_(0.5, 2.0)  # type: ignore
    policy.update_normalization(obs)
    return policy


def _build_executorch_runner(policy: MLPModel) -> OnPolicyRunner:
    """Construct a runner with the policy used by the export tests."""
    runner = _build_runner()
    runner.alg._raw_actor = policy
    return runner


@pytest.mark.parametrize("model_type", ["mlp", "gru", "lstm", "cnn"])
@pytest.mark.parametrize(
    "distribution", ["GaussianDistribution", "HeteroscedasticGaussianDistribution", "BetaDistribution"]
)
@pytest.mark.parametrize(
    "backend",
    [
        "xnnpack",
        "portable",
        pytest.param("tensorrt", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")),
    ],
)
def test_executorch_export_matches_policy(
    model_type: str, distribution: str, backend: str, tmp_path: pathlib.Path
) -> None:
    """The program should match the ONNX model, return CPU tensors, keep its names, and use the requested backend."""
    runtime = pytest.importorskip("executorch.runtime")
    if backend == "tensorrt":
        pytest.importorskip("torch_tensorrt")
        pytest.importorskip("torch_tensorrt_executorch_runtime")
    policy = _make_executorch_policy(model_type, distribution)
    reference = policy.as_onnx().eval()
    inputs = [torch.randn_like(x) for x in reference.get_dummy_inputs()]
    expected = reference(*inputs)
    expected = expected if isinstance(expected, tuple) else (expected,)
    _build_executorch_runner(policy).export_policy_to_executorch(str(tmp_path), filename="actor.pte", backend=backend)

    program_bytes = (tmp_path / "actor.pte").read_bytes()
    assert (b"XnnpackBackend" in program_bytes) == (backend == "xnnpack")
    assert (b"TensorRTBackend" in program_bytes) == (backend == "tensorrt")
    program = runtime.Runtime.get().load_program(program_bytes)
    outputs = program.load_method("forward").execute(inputs)

    assert program.load_method("input_names").execute([]) == reference.input_names
    assert program.load_method("output_names").execute([]) == reference.output_names
    assert len(outputs) == len(reference.output_names) == len(expected)
    for output, target in zip(outputs, expected):
        torch.testing.assert_close(output, target, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_executorch_export_policy_on_gpu(tmp_path: pathlib.Path) -> None:
    """A policy that is still on the GPU after training should export to a program that matches it."""
    runtime = pytest.importorskip("executorch.runtime")
    policy = _make_executorch_policy("gru").to("cuda")
    reference = policy.as_onnx().eval()
    inputs = [torch.randn_like(x, device="cuda") for x in reference.get_dummy_inputs()]
    expected = [x.cpu() for x in reference(*inputs)]
    _build_executorch_runner(policy).export_policy_to_executorch(str(tmp_path))

    program = runtime.Runtime.get().load_program(str(tmp_path / "policy.pte"))
    outputs = program.load_method("forward").execute([x.cpu() for x in inputs])

    assert len(outputs) == len(expected)
    for output, target in zip(outputs, expected):
        torch.testing.assert_close(output, target, atol=1e-5, rtol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
def test_executorch_cuda_programs_share_a_folder(tmp_path: pathlib.Path) -> None:
    """Each CUDA program should get its own data file, so programs exported into one folder keep their weights."""
    runtime = pytest.importorskip("executorch.runtime")
    pytest.importorskip("executorch.backends.cuda.cuda_backend")
    if not runtime.Runtime.get().backend_registry.is_available("CudaBackend"):
        pytest.skip("requires the ExecuTorch CUDA backend")
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        pytest.skip("requires a CUDA toolkit")
    policies = {"walk": _make_executorch_policy("mlp"), "run": _make_executorch_policy("mlp", "BetaDistribution")}
    for name, policy in policies.items():
        _build_executorch_runner(policy).export_policy_to_executorch(
            str(tmp_path), filename=f"{name}.pte", backend="cuda"
        )

    for name, policy in policies.items():
        reference = policy.as_onnx().eval()
        inputs = [torch.randn_like(x) for x in reference.get_dummy_inputs()]
        program = runtime.Runtime.get().load_program(
            str(tmp_path / f"{name}.pte"), data_path=str(tmp_path / f"{name}.ptd")
        )
        (output,) = program.load_method("forward").execute(inputs)
        torch.testing.assert_close(output.cpu(), reference(*inputs), atol=1e-5, rtol=1e-5)


def _make_max_pool_policy() -> CNNModel:
    """Create a CNN policy with max global pooling."""
    obs = TensorDict({"image": torch.randn(NUM_ENVS, 1, 8, 8)}, batch_size=[NUM_ENVS])
    cnn_cfg = {"image": {"output_channels": [4], "kernel_size": 3, "global_pool": "max"}}
    return CNNModel(obs, {"actor": ["image"]}, "actor", NUM_ACTIONS, cnn_cfg=cnn_cfg, hidden_dims=[16])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")
@pytest.mark.parametrize("policy_type", ["small", "max_pool"])
def test_executorch_tensorrt_runs_small_and_max_pool_policies(policy_type: str, tmp_path: pathlib.Path) -> None:
    """TensorRT should run a policy with fewer operators than its default minimum block size and max global pooling."""
    runtime = pytest.importorskip("executorch.runtime")
    pytest.importorskip("torch_tensorrt")
    pytest.importorskip("torch_tensorrt_executorch_runtime")
    if policy_type == "small":
        obs = TensorDict({"policy": torch.randn(NUM_ENVS, OBS_DIM)}, batch_size=[NUM_ENVS])
        policy = MLPModel(obs, {"actor": ["policy"]}, "actor", NUM_ACTIONS, hidden_dims=[8])
    else:
        policy = _make_max_pool_policy()
    reference = policy.as_onnx().eval()
    inputs = [torch.randn_like(x) for x in reference.get_dummy_inputs()]
    _build_executorch_runner(policy).export_policy_to_executorch(str(tmp_path), backend="tensorrt")

    program_bytes = (tmp_path / "policy.pte").read_bytes()
    assert b"TensorRTBackend" in program_bytes
    (output,) = runtime.Runtime.get().load_program(program_bytes).load_method("forward").execute(inputs)
    torch.testing.assert_close(output, reference(*inputs), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [({"backend": "vulkan"}, "Unknown ExecuTorch backend"), ({"filename": "policy.onnx"}, "must end with '.pte'")],
)
def test_executorch_invalid_arguments_raise(kwargs: dict[str, str], match: str, tmp_path: pathlib.Path) -> None:
    """An unknown backend or a filename without the .pte suffix should raise before anything is written."""
    with pytest.raises(ValueError, match=match):
        _build_runner().export_policy_to_executorch(str(tmp_path / "out"), **kwargs)
    assert not (tmp_path / "out").exists()


def test_executorch_default_export_of_max_global_pool(tmp_path: pathlib.Path) -> None:
    """With default arguments, a CNN policy with max global pooling should export to policy.pte with XNNPACK."""
    runtime = pytest.importorskip("executorch.runtime")
    policy = _make_max_pool_policy()
    reference = policy.as_onnx().eval()
    inputs = [torch.randn_like(x) for x in reference.get_dummy_inputs()]
    _build_executorch_runner(policy).export_policy_to_executorch(str(tmp_path / "new" / "folder"))

    program_bytes = (tmp_path / "new" / "folder" / "policy.pte").read_bytes()
    assert b"XnnpackBackend" in program_bytes
    (output,) = runtime.Runtime.get().load_program(program_bytes).load_method("forward").execute(inputs)
    torch.testing.assert_close(output, reference(*inputs), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("package", ["torch_tensorrt", "executorch"])
def test_executorch_tensorrt_without_its_packages_raises(
    package: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The TensorRT backend without either package should name the one command that installs both, writing nothing."""
    monkeypatch.setitem(sys.modules, package, None)
    with pytest.raises(ModuleNotFoundError, match=r'pip install "torch_tensorrt\[executorch\]>=2.15"'):
        _build_runner().export_policy_to_executorch(str(tmp_path / "out"), backend="tensorrt")
    assert not (tmp_path / "out").exists()


def test_executorch_missing_dependency_raises(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """A missing executorch package should raise a ModuleNotFoundError that says so."""
    monkeypatch.setitem(sys.modules, "executorch", None)
    with pytest.raises(ModuleNotFoundError, match="executorch package is required"):
        _build_runner().export_policy_to_executorch(str(tmp_path))
