# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the GatedDeltaNetModel."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import tempfile
import torch
from tensordict import TensorDict

import onnx
import pytest

from rsl_rl.algorithms.ppo import PPO
from rsl_rl.models import GatedDeltaNetModel, MLPModel
from rsl_rl.modules import ResidualMLP
from rsl_rl.runners import OnPolicyRunner
from rsl_rl.storage import RolloutStorage
from tests.conftest import make_obs

NUM_ENVS = 4
OBS_DIM = 8
NUM_ACTIONS = 4
NUM_STEPS = 8

requires_jit_script = pytest.mark.skipif(
    not hasattr(torch.jit, "script"), reason="torch.jit.script is unavailable (removed in torch 2.16)"
)

_EXAMPLE_PATH = pathlib.Path(__file__).resolve().parents[2] / "examples" / "gated_deltanet_latency_cue.py"
_example_spec = importlib.util.spec_from_file_location("gdn_latency_cue_example", _EXAMPLE_PATH)
assert _example_spec is not None and _example_spec.loader is not None
example = importlib.util.module_from_spec(_example_spec)
_example_spec.loader.exec_module(example)


def _make_gdn_model(**kwargs: object) -> tuple[GatedDeltaNetModel, TensorDict]:
    """Create a GatedDeltaNetModel and matching observations."""
    obs = make_obs(NUM_ENVS, OBS_DIM)
    obs_groups = {"actor": ["policy"]}
    defaults = dict(
        hidden_dims=[32, 32],
        activation="elu",
        gdn_hidden_dim=16,
        gdn_num_layers=1,
        gdn_num_heads=4,
    )
    defaults.update(kwargs)
    model = GatedDeltaNetModel(obs, obs_groups, "actor", NUM_ACTIONS, **defaults)
    return model, obs


def test_custom_network_forward() -> None:
    """A custom network consumes recurrent features and propagates gradients."""
    model, obs = _make_gdn_model(network_cfg={"class_name": "ResidualMLP", "hidden_dim": 8, "num_blocks": 1})
    assert isinstance(model.mlp, ResidualMLP)
    outputs = model(obs)
    assert outputs.shape == (NUM_ENVS, NUM_ACTIONS)
    outputs.square().mean().backward()
    assert any(parameter.grad is not None and parameter.grad.abs().sum() > 0 for parameter in model.gdn.parameters())


@requires_jit_script
def test_custom_network_jit_export() -> None:
    """A custom-network model supports deterministic JIT export matching the original."""
    model, obs = _make_gdn_model(network_cfg={"class_name": "ResidualMLP", "hidden_dim": 8, "num_blocks": 1})
    model.eval()
    model.reset()
    expected = model(obs[:1]).detach()
    exported = torch.jit.script(model.as_jit())
    exported.reset()
    torch.testing.assert_close(exported(obs["policy"][:1]), expected)


class TestHiddenStateReset:
    """Tests for hidden state reset behavior on done environments."""

    def test_reset_done_env_zeros_its_state(self) -> None:
        """reset(dones) should zero the hidden state of done envs, preserving others."""
        model, obs = _make_gdn_model(gdn_num_layers=2)
        model(obs)
        assert model.get_hidden_state() is not None
        state_before = model.get_hidden_state().clone()

        dones = torch.zeros(NUM_ENVS)
        dones[0] = 1.0
        model.reset(dones)

        state_after = model.get_hidden_state()
        assert torch.all(state_after[:, 0] == 0)
        torch.testing.assert_close(state_after[:, 1:], state_before[:, 1:])

    def test_full_reset_clears_all_state(self) -> None:
        """reset() without arguments should clear the hidden state entirely."""
        model, obs = _make_gdn_model()
        model(obs)
        assert model.get_hidden_state() is not None
        model.reset()
        assert model.get_hidden_state() is None

    def test_reset_restores_explicit_state(self) -> None:
        """reset(hidden_state=...) should restore a saved state, as used after computing returns."""
        model, obs = _make_gdn_model()
        model(obs)
        saved = model.get_hidden_state()
        model(make_obs(NUM_ENVS, OBS_DIM))
        model.reset(hidden_state=saved)
        assert model.get_hidden_state() is saved


class TestHiddenStateDetach:
    """Tests for hidden state detach (TBPTT support)."""

    def test_detach_breaks_gradient(self) -> None:
        """After detach_hidden_state(), the hidden state should not require grad."""
        model, obs = _make_gdn_model()
        model(obs)
        model.detach_hidden_state()
        assert not model.get_hidden_state().requires_grad

    def test_detach_preserves_values(self) -> None:
        """Detaching should not change the hidden state values."""
        model, obs = _make_gdn_model()
        model(obs)
        state_before = model.get_hidden_state().clone()
        model.detach_hidden_state()
        torch.testing.assert_close(model.get_hidden_state(), state_before)


class TestSequentialConsistency:
    """Tests that hidden state accumulates context over sequential steps."""

    def test_hidden_state_accumulates_context(self) -> None:
        """Running multiple steps should change the output compared to a fresh model."""
        model, obs = _make_gdn_model()
        output_fresh = model(obs).detach().clone()
        model.reset()
        for _ in range(3):
            model(obs)
        output_with_context = model(obs).detach()
        assert not torch.allclose(output_fresh, output_with_context, atol=1e-6)

    def test_reset_restores_fresh_behavior(self) -> None:
        """After reset(), output should match a fresh start."""
        model, obs = _make_gdn_model()
        output_fresh = model(obs).detach().clone()
        for _ in range(5):
            model(obs)
        model.reset()
        output_after_reset = model(obs).detach()
        torch.testing.assert_close(output_fresh, output_after_reset)


@requires_jit_script
class TestGatedDeltaNetModelJITExport:
    """Tests for JIT export fidelity of Gated DeltaNet models (require torch.jit.script)."""

    def test_jit_export_model(self) -> None:
        """JIT export should produce deterministic outputs matching the original."""
        obs = make_obs(1, OBS_DIM)
        model = GatedDeltaNetModel(
            obs,
            {"actor": ["policy"]},
            "actor",
            NUM_ACTIONS,
            hidden_dims=[32, 32],
            gdn_hidden_dim=16,
            gdn_num_heads=4,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        model.eval()
        original_output = model(obs, stochastic_output=False).detach()
        jit_model = torch.jit.script(model.as_jit())
        jit_model.reset()
        obs_concat = torch.cat([obs[g] for g in model.obs_groups], dim=-1)
        torch.testing.assert_close(original_output, jit_model(obs_concat), atol=1e-5, rtol=1e-5)

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_jit_export_sequential_consistency(self, tmp_path: pathlib.Path, dtype: torch.dtype) -> None:
        """JIT model should accumulate hidden state across steps, matching original multi-step behavior."""
        obs = make_obs(1, OBS_DIM)
        model = GatedDeltaNetModel(
            obs,
            {"actor": ["policy"]},
            "actor",
            NUM_ACTIONS,
            hidden_dims=[32, 32],
            gdn_hidden_dim=16,
            gdn_num_layers=2,
            gdn_num_heads=4,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        model.to(dtype=dtype).eval()
        obs = obs.to(dtype=dtype)

        jit_model = torch.jit.script(model.as_jit())
        path = tmp_path / "policy.pt"
        torch.jit.save(jit_model, path)
        jit_model = torch.jit.load(path)
        jit_model.reset()
        obs_concat = torch.cat([obs[g] for g in model.obs_groups], dim=-1)

        for _ in range(3):
            original_out = model(obs, stochastic_output=False).detach()
            jit_out = jit_model(obs_concat)
            torch.testing.assert_close(original_out, jit_out, atol=1e-5, rtol=1e-5)

        model.reset()
        jit_model.reset()
        original_out = model(obs, stochastic_output=False).detach()
        jit_out = jit_model(obs_concat)
        torch.testing.assert_close(original_out, jit_out, atol=1e-5, rtol=1e-5)


@pytest.mark.filterwarnings("ignore:.*legacy TorchScript.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore:.*will be removed.*:DeprecationWarning")
@pytest.mark.filterwarnings("ignore::torch.jit.TracerWarning")
@pytest.mark.filterwarnings("ignore::UserWarning:torch.onnx")
class TestGatedDeltaNetModelONNXExport:
    """Tests for ONNX export fidelity of Gated DeltaNet models."""

    def test_onnx_export_model(self) -> None:
        """ONNX-exported model should be a valid ONNX graph with correct I/O names."""
        obs = make_obs(1, OBS_DIM)
        model = GatedDeltaNetModel(
            obs,
            {"actor": ["policy"]},
            "actor",
            NUM_ACTIONS,
            hidden_dims=[32, 32],
            gdn_hidden_dim=16,
            gdn_num_heads=4,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        model.eval()

        onnx_model = model.as_onnx()
        onnx_model.eval()
        assert len(onnx_model(*onnx_model.get_dummy_inputs())) == len(onnx_model.output_names)

        with tempfile.NamedTemporaryFile(suffix=".onnx") as f:
            torch.onnx.export(
                onnx_model,
                onnx_model.get_dummy_inputs(),
                f.name,
                export_params=True,
                opset_version=18,
                input_names=onnx_model.input_names,
                output_names=onnx_model.output_names,
            )
            loaded = onnx.load(f.name)
            onnx.checker.check_model(loaded)
            assert [i.name for i in loaded.graph.input] == onnx_model.input_names
            assert [o.name for o in loaded.graph.output] == onnx_model.output_names

    def test_onnx_wrapper_carries_explicit_state(self) -> None:
        """The export wrapper must reproduce multi-step inference with explicitly carried state."""
        model, obs = _make_gdn_model(
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"}
        )
        model.eval()
        onnx_model = model.as_onnx()
        onnx_model.eval()
        model.reset()
        state = torch.zeros(model.gdn.num_layers, NUM_ENVS, model.gdn.state_dim)
        obs_concat = torch.cat([obs[g] for g in model.obs_groups], dim=-1)
        for _ in range(3):
            expected = model(obs, stochastic_output=False).detach()
            out, state = onnx_model(obs_concat, state)
            torch.testing.assert_close(out, expected)

    def test_onnx_dummy_inputs_match_parameter_dtype(self) -> None:
        """Dummy inputs must follow the parameter dtype so float64 models without normalization export."""
        model, _ = _make_gdn_model(obs_normalization=False)
        model.double().eval()
        onnx_model = model.as_onnx().eval()
        obs, s_in = onnx_model.get_dummy_inputs()
        assert obs.dtype == torch.float64
        assert s_in.dtype == torch.float64
        out, s_out = onnx_model(obs, s_in)
        assert torch.isfinite(out).all() and torch.isfinite(s_out).all()


class TestPPOIntegration:
    """Tests for the real PPO collection and update path with Gated DeltaNet models."""

    @staticmethod
    def _build_ppo(recurrent_critic: bool = True, **ppo_kwargs: object) -> tuple[PPO, TensorDict]:
        """Build a small PPO setup with a Gated DeltaNet actor and a Gated DeltaNet or MLP critic."""
        obs = make_obs(NUM_ENVS, OBS_DIM)
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        actor = GatedDeltaNetModel(
            obs,
            obs_groups,
            "actor",
            NUM_ACTIONS,
            hidden_dims=[32],
            gdn_hidden_dim=16,
            gdn_num_heads=4,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
        )
        if recurrent_critic:
            critic: MLPModel = GatedDeltaNetModel(
                obs, obs_groups, "critic", 1, hidden_dims=[32], gdn_hidden_dim=16, gdn_num_heads=4
            )
        else:
            critic = MLPModel(obs, obs_groups, "critic", 1, hidden_dims=[32])
        storage = RolloutStorage("rl", NUM_ENVS, NUM_STEPS, obs, [NUM_ACTIONS])
        ppo = PPO(
            actor,
            critic,
            storage,
            num_learning_epochs=2,
            num_mini_batches=2,
            learning_rate=1e-3,
            schedule="fixed",
            **ppo_kwargs,
        )
        return ppo, obs

    @staticmethod
    def _fill_rollout(ppo: PPO, obs: TensorDict) -> None:
        """Collect transitions with per-step observations and asynchronous done flags."""
        with torch.no_grad():
            for step in range(ppo.storage.num_transitions_per_env):
                obs = make_obs(NUM_ENVS, OBS_DIM)
                ppo.act(obs)
                dones = torch.zeros(NUM_ENVS)
                if step == NUM_STEPS // 2:
                    dones[0] = 1.0
                    dones[2] = 1.0
                ppo.process_env_step(obs, torch.rand(NUM_ENVS), dones, {})
        ppo.compute_returns(obs)

    @pytest.mark.parametrize("recurrent_critic", [True, False])
    def test_ppo_update_runs_and_changes_parameters(self, recurrent_critic: bool) -> None:
        """A full PPO iteration must produce finite losses and update the recurrent parameters."""
        ppo, obs = self._build_ppo(recurrent_critic)
        self._fill_rollout(ppo, obs)
        params_before = [p.clone() for p in ppo.actor.parameters()]
        loss_dict, _ = ppo.update()
        assert all(torch.isfinite(torch.tensor(value)) for value in loss_dict.values())
        assert any(not torch.equal(before, after) for before, after in zip(params_before, ppo.actor.parameters()))

    def test_ppo_mixed_precision_update(self) -> None:
        """PPO updates with bfloat16 autocast must stay finite."""
        ppo, obs = self._build_ppo(use_mixed_precision=True)
        self._fill_rollout(ppo, obs)
        loss_dict, _ = ppo.update()
        assert all(torch.isfinite(torch.tensor(value)) for value in loss_dict.values())

    def test_ppo_save_load_roundtrip(self) -> None:
        """Saving and loading PPO state must reproduce policy inference exactly."""
        ppo, obs = self._build_ppo()
        self._fill_rollout(ppo, obs)
        ppo.update()
        saved = ppo.save()

        restored, _ = self._build_ppo()
        restored.load(saved, None, strict=True)
        ppo.actor.reset()
        restored.actor.reset()
        eval_obs = make_obs(NUM_ENVS, OBS_DIM)
        torch.testing.assert_close(ppo.actor(eval_obs), restored.actor(eval_obs))
        torch.testing.assert_close(ppo.actor.get_hidden_state(), restored.actor.get_hidden_state())


class TestExampleExportVerification:
    """The example must report export verification per backend without claiming unexecuted readbacks."""

    @staticmethod
    def _build_runner(model_type: str = "gdn") -> OnPolicyRunner:
        """Build an untrained runner from the example's own environment and config."""
        env = example.LatencyCueEnv(num_envs=2, seed=0)
        cfg = example.make_train_cfg(model_type, 4)
        return OnPolicyRunner(env, cfg, log_dir=None, device="cpu")

    @pytest.mark.parametrize("model_type", ["mlp", "gru", "gdn"])
    def test_export_statuses_match_actual_readbacks(self, model_type: str, tmp_path: pathlib.Path) -> None:
        """Every model reports file write, wrapper check, and readback status truthfully on this torch."""
        runner = self._build_runner(model_type)
        report = example.export_and_verify(runner, str(tmp_path))
        onnx_status, jit_status = report["onnx"], report["jit"]
        assert isinstance(onnx_status, dict) and isinstance(jit_status, dict)
        assert (tmp_path / "policy.onnx").exists()
        assert onnx_status["wrapper_checked"] is True
        if importlib.util.find_spec("onnxruntime") is not None:
            assert onnx_status["file_readback"] == "verified"
        else:
            assert onnx_status["file_readback"] == "skipped"
            assert onnx_status["skip_reason"]
        if hasattr(torch.jit, "script"):
            assert (tmp_path / "policy.pt").exists()
            assert jit_status["file_readback"] == "verified"
        else:
            assert jit_status["file_written"] is None
            assert jit_status["file_readback"] == "skipped"
            assert jit_status["skip_reason"]
        expected = onnx_status["file_readback"] == "verified" or jit_status["file_readback"] == "verified"
        assert report["export_verified"] is expected

    def test_no_readback_available_is_not_verified(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With neither JIT nor ONNX Runtime available, files are written but nothing is claimed verified."""
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
        monkeypatch.delattr(torch.jit, "script", raising=False)
        runner = self._build_runner()
        report = example.export_and_verify(runner, str(tmp_path))
        onnx_status, jit_status = report["onnx"], report["jit"]
        assert isinstance(onnx_status, dict) and isinstance(jit_status, dict)
        assert (tmp_path / "policy.onnx").exists()
        assert onnx_status["wrapper_checked"] is True
        assert onnx_status["file_readback"] == "skipped"
        assert onnx_status["skip_reason"]
        assert jit_status["file_written"] is None
        assert jit_status["file_readback"] == "skipped"
        assert jit_status["skip_reason"]
        assert report["export_verified"] is False

    @requires_jit_script
    def test_jit_only_partial_availability(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without ONNX Runtime the JIT readback still verifies and the ONNX skip is explicit."""
        monkeypatch.setitem(sys.modules, "onnxruntime", None)
        runner = self._build_runner()
        report = example.export_and_verify(runner, str(tmp_path))
        onnx_status, jit_status = report["onnx"], report["jit"]
        assert isinstance(onnx_status, dict) and isinstance(jit_status, dict)
        assert jit_status["file_readback"] == "verified"
        assert onnx_status["file_readback"] == "skipped"
        assert onnx_status["wrapper_checked"] is True
        assert report["export_verified"] is True

    def test_onnx_only_partial_availability(self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Without torch.jit.script the serialized ONNX readback still verifies on any model."""
        if importlib.util.find_spec("onnxruntime") is None:
            pytest.skip("onnxruntime is not installed")
        monkeypatch.delattr(torch.jit, "script", raising=False)
        runner = self._build_runner()
        report = example.export_and_verify(runner, str(tmp_path))
        onnx_status, jit_status = report["onnx"], report["jit"]
        assert isinstance(onnx_status, dict) and isinstance(jit_status, dict)
        assert onnx_status["file_readback"] == "verified"
        assert jit_status["file_readback"] == "skipped"
        assert jit_status["skip_reason"]
        assert report["export_verified"] is True

    def test_comparison_failure_raises_not_skipped(
        self, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A readback mismatch must raise, never be reported as a skip or a verified export."""
        runner = self._build_runner()
        real_policy = runner.get_inference_policy(device="cpu")

        def corrupted(obs: TensorDict) -> torch.Tensor:
            return real_policy(obs) + 1.0

        corrupted.reset = real_policy.reset  # type: ignore[attr-defined]
        monkeypatch.setattr(runner, "get_inference_policy", lambda device=None: corrupted)
        with pytest.raises(AssertionError):
            example.export_and_verify(runner, str(tmp_path))

    @pytest.mark.parametrize("fault", ["missing", "extra", "renamed", "shape", "value"])
    def test_invalid_onnx_readback(self, fault: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Reject invalid signatures and incorrect state values in otherwise valid ONNX graphs."""
        if importlib.util.find_spec("onnxruntime") is None:
            pytest.skip("onnxruntime is not installed")
        runner = self._build_runner()
        export = runner.export_policy_to_onnx

        def corrupt(folder: str) -> None:
            export(folder)
            path = tmp_path / "policy.onnx"
            model = onnx.load(path)
            graph = model.graph
            if fault == "missing":
                del graph.output[-1]
            elif fault == "extra":
                graph.output.append(graph.input[-1])
            elif fault == "shape":
                graph.input[-1].type.tensor_type.shape.dim[0].dim_param = "layers"
            else:
                for node in graph.node:
                    for field in (node.input, node.output):
                        for i, name in enumerate(field):
                            if name == "s_out":
                                field[i] = "original"
                if fault == "value":
                    graph.node.append(onnx.helper.make_node("Neg", ["original"], ["s_out"]))
                else:
                    graph.output[-1].name = "original"
            onnx.checker.check_model(model)
            onnx.save(model, path)

        monkeypatch.setattr(runner, "export_policy_to_onnx", corrupt)
        with pytest.raises(
            AssertionError if fault == "value" else ValueError, match=None if fault == "value" else "signature"
        ):
            example.export_and_verify(runner, str(tmp_path))

    @pytest.mark.parametrize("error", ["import missing_ort_dependency", "raise ImportError('native')"])
    def test_broken_runtime_raises(self, error: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """Propagate initialization errors from a discoverable runtime."""
        runner = self._build_runner()
        monkeypatch.syspath_prepend(str(tmp_path))
        monkeypatch.delitem(sys.modules, "onnxruntime", raising=False)
        (tmp_path / "onnxruntime.py").write_text(error)
        with pytest.raises(ImportError, match=r"missing_ort_dependency|native"):
            example.export_and_verify(runner, str(tmp_path))
