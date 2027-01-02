# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Tests for the Logger."""

from __future__ import annotations

import numpy as np
import pathlib
import torch

import pytest

import rsl_rl.utils.neptune_log_writer as neptune_log_writer
import rsl_rl.utils.wandb_log_writer as wandb_log_writer
from rsl_rl.utils import LogWriter
from rsl_rl.utils.logger import Logger


class RecordingWriter(LogWriter):
    """LogWriter that records scalar tags and uploaded videos."""

    def __init__(self) -> None:  # noqa: D107
        self.tags: list[str] = []
        self.scalars: dict[str, float] = {}
        self.videos: list[tuple[pathlib.Path, int]] = []
        self.images: list[tuple[str, np.ndarray, int]] = []

    def add_scalar(self, tag: str, scalar_value: float, global_step: int) -> None:  # noqa: D102
        self.tags.append(tag)
        self.scalars[tag] = scalar_value

    def save_video(self, video: pathlib.Path, it: int) -> None:  # noqa: D102
        self.videos.append((video, it))

    def add_image(self, tag: str, img_tensor: np.ndarray, global_step: int, dataformats: str = "HWC") -> None:  # noqa: D102
        self.images.append((tag, img_tensor, global_step))


def _make_logger(log_dir: pathlib.Path, num_envs: int = 1) -> Logger:
    """Construct a Logger that writes to a RecordingWriter."""
    logger = Logger(
        log_dir=str(log_dir),
        cfg={"num_steps_per_env": 1, "algorithm": {}},
        env_cfg={},
        num_envs=num_envs,
        is_distributed=False,
        gpu_world_size=1,
        gpu_global_rank=0,
        device="cpu",
    )
    logger.writer = RecordingWriter()
    return logger


def _log(
    logger: Logger,
    it: int,
    loss_dict: dict[str, float] | None = None,
    stats_dict: dict[str, float] | None = None,
) -> None:
    """Log one iteration with placeholder metrics."""
    logger.log(
        it=it,
        start_it=0,
        total_it=it + 1,
        collect_time=0.1,
        learn_time=0.1,
        loss_dict=loss_dict or {},
        stats_dict=stats_dict or {},
    )


def test_statistics_are_separate_from_losses(tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Statistics retain their tags and console labels without being treated as optimization losses."""
    logger = _make_logger(tmp_path)
    stats_dict = {
        "Model/mean_policy_entropy": 0.2,
        "Model/mean_critic_q_value": 3.0,
        "Optimizer/learning_rate": 1e-3,
        "Model/mean_policy_std": 1.0,
        "Rnd/rnd_weight": 0.5,
        "Custom/statistic": 4.0,
        "statistic": 5.0,
        "Custom/nested/statistic": 6.0,
    }
    _log(logger, 0, {"actor": 1.0}, stats_dict)

    assert {
        "Loss/actor",
        "Performance/steps_per_second",
        "Performance/collection_time",
        "Performance/learning_time",
        *stats_dict,
    } <= set(logger.writer.tags)
    assert not any(tag.startswith("Stats/") for tag in logger.writer.tags)
    assert not {"Loss/entropy", "Loss/q_value"} & set(logger.writer.tags)
    output = capsys.readouterr().out
    assert "Mean actor loss:" in output
    for name in (
        "Mean policy entropy",
        "Mean critic q value",
        "Learning rate",
        "Mean policy std",
        "Rnd weight",
        "Statistic",
        "Nested/statistic",
    ):
        assert f"{name}:" in output
    for category in ("Model/", "Loss/", "Optimizer/", "Rnd/", "Custom/"):
        assert category not in output
    assert "entropy loss:" not in output
    assert "q_value loss:" not in output


class TestVideoUpload:
    """Tests for uploading videos from the log directory."""

    def test_each_video_is_uploaded_once(self, tmp_path: pathlib.Path) -> None:
        """Each video should be uploaded once, at the first iteration after it appears."""
        first, second = tmp_path / "a.mp4", tmp_path / "b.mp4"
        first.touch()
        logger = _make_logger(tmp_path)

        _log(logger, 0)
        second.touch()
        _log(logger, 1)
        _log(logger, 2)

        assert logger.writer.videos == [(first, 0), (second, 1)]


def test_step_metrics_accumulate_over_completed_episodes(tmp_path: pathlib.Path) -> None:
    """Custom metrics preserve partial episodes across logging calls and reset environments independently."""
    logger = _make_logger(tmp_path, num_envs=2)
    with torch.inference_mode():
        logger.process_env_step(
            torch.tensor([False, True]),
            {},
            {"Training/mean_reward": torch.tensor([1.0, 10.0]), "Custom/total": torch.tensor([2.0, 20.0])},
        )
    _log(logger, 0)
    assert logger.writer.scalars["Training/mean_reward"] == 10.0
    assert logger.writer.scalars["Custom/total"] == 20.0

    logger.process_env_step(
        torch.tensor([False, False]),
        {},
        {"Training/mean_reward": torch.tensor([3.0, 30.0]), "Custom/total": torch.tensor([4.0, 40.0])},
    )
    _log(logger, 1)
    assert logger.writer.scalars["Custom/total"] == 20.0

    logger.process_env_step(
        torch.tensor([True, True]),
        {},
        {"Training/mean_reward": torch.tensor([5.0, 50.0]), "Custom/total": torch.tensor([6.0, 60.0])},
    )
    _log(logger, 2)
    assert logger.writer.scalars["Training/mean_reward"] == 33.0
    assert logger.writer.scalars["Custom/total"] == 44.0
    assert logger.writer.scalars["Training/mean_episode_length"] == 2.0
    torch.testing.assert_close(logger.cur_step_sums["Custom/total"], torch.zeros(2))


def test_empty_episode_extras_are_skipped(tmp_path: pathlib.Path) -> None:
    """Logging continues when the environment reports an empty extras dictionary."""
    logger = _make_logger(tmp_path)
    logger.process_env_step(torch.zeros(1), {"log": {}}, {})

    _log(logger, 0)

    assert "Performance/steps_per_second" in logger.writer.tags


def test_episode_extras_are_averaged_over_steps(tmp_path: pathlib.Path) -> None:
    """Each episode extra is logged as a float, the mean of its values over the steps that report it."""
    logger = _make_logger(tmp_path, num_envs=2)
    logger.process_env_step(torch.zeros(2), {"log": {"Metrics/a": 1.0, "Metrics/b": torch.tensor([2.0, 4.0])}}, {})
    logger.process_env_step(
        torch.zeros(2), {"log": {"Metrics/a": torch.tensor(3), "Metrics/c": torch.tensor(True)}}, {}
    )

    _log(logger, 0)

    scalars = {tag: logger.writer.scalars[tag] for tag in ("Metrics/a", "Metrics/b", "Metrics/c")}
    assert scalars == {"Metrics/a": 2.0, "Metrics/b": 3.0, "Metrics/c": 1.0}
    assert all(type(value) is float for value in scalars.values())


def test_latest_image_of_each_tag_is_logged_once(tmp_path: pathlib.Path) -> None:
    """Only the latest image of each tag is logged, once, at the next iteration."""
    logger = _make_logger(tmp_path)
    first = torch.zeros(2, 3, 3)
    latest = torch.full((2, 3, 3), 0.5, dtype=torch.bfloat16)
    pixels = torch.full((2, 3, 3), 255, dtype=torch.uint8)
    logger.process_env_step(torch.zeros(1), {"images": {"Metrics/grid": first}}, {})
    logger.process_env_step(torch.zeros(1), {"images": {"Metrics/grid": latest, "Metrics/pixels": pixels}}, {})

    _log(logger, 0)
    _log(logger, 1)

    assert [(tag, it) for tag, _, it in logger.writer.images] == [("Metrics/grid", 0), ("Metrics/pixels", 0)]
    grid_image, pixel_image = (image for _, image, _ in logger.writer.images)
    assert grid_image.dtype == np.float32
    assert pixel_image.dtype == np.uint8
    np.testing.assert_array_equal(grid_image, latest.float().numpy())
    np.testing.assert_array_equal(pixel_image, pixels.numpy())


class TestTimeSeries:
    """Tests for the series logged against wall-clock time."""

    def test_log_writer_receives_no_time_series(self, tmp_path: pathlib.Path) -> None:
        """A LogWriter should only receive series indexed by iteration."""
        logger = _make_logger(tmp_path)
        logger.process_env_step(torch.ones(1), {}, {"Training/mean_reward": torch.ones(1)})

        _log(logger, 0)

        assert "Training/mean_reward" in logger.writer.tags
        assert not any(tag.endswith("/time") for tag in logger.writer.tags)


@pytest.mark.parametrize("method", ["stop_logging_writer", "abort_logging_writer"])
def test_tensorboard_writer_is_closed_and_flushed(tmp_path: pathlib.Path, method: str) -> None:
    """Stopping or aborting a TensorBoard logger closes its SummaryWriter and flushes pending events."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    logger = Logger(str(tmp_path), {"store_code_state": False}, {}, 1, False, 1, 0, "cpu")
    logger.init_logging_writer()
    writer = logger.writer
    assert writer is not None
    try:
        writer.add_scalar("Training/mean_reward", 42.0, 0)
        getattr(logger, method)()
        assert writer.file_writer is None
        events = EventAccumulator(str(tmp_path)).Reload()
        assert [(e.step, e.value) for e in events.Scalars("Training/mean_reward")] == [(0, 42.0)]
    finally:
        writer.close()


def test_reinitializing_logger_closes_previous_writer(tmp_path: pathlib.Path) -> None:
    """Calling init_logging_writer() again closes the previously active writer."""
    logger = Logger(str(tmp_path), {"store_code_state": False}, {}, 1, False, 1, 0, "cpu")
    logger.init_logging_writer()
    first_writer = logger.writer
    assert first_writer is not None
    try:
        logger.init_logging_writer()
        assert first_writer.file_writer is None
    finally:
        first_writer.close()
        logger.stop_logging_writer()


def test_external_log_writers_close_summary_writer(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """WandbLogWriter and NeptuneLogWriter close their TensorBoard SummaryWriter on stop and abort."""
    wandb_calls: list[int | None] = []

    class FakeWandb:
        def init(self, **kwargs: object) -> None:
            pass

        def finish(self, exit_code: int | None = None) -> None:
            wandb_calls.append(exit_code)

    monkeypatch.setattr(wandb_log_writer, "wandb", FakeWandb(), raising=False)
    try:
        wandb_writer = wandb_log_writer.WandbLogWriter(str(tmp_path / "wb"), "proj")
        wandb_writer.stop()
        assert wandb_writer.file_writer is None
    finally:
        wandb_writer.close()

    try:
        wandb_writer = wandb_log_writer.WandbLogWriter(str(tmp_path / "wb_abort"), "proj")
        wandb_writer.abort()
        assert wandb_writer.file_writer is None
    finally:
        wandb_writer.close()
    assert wandb_calls == [None, 1]

    class FakeField:
        def log(self, *args: object, **kwargs: object) -> None:
            pass

    class FakeRun:
        def __getitem__(self, key: str) -> FakeField:
            return FakeField()

        def stop(self) -> None:
            pass

    class FakeNeptune:
        def init_run(self, **kwargs: object) -> FakeRun:
            return FakeRun()

    monkeypatch.setattr(neptune_log_writer, "neptune", FakeNeptune(), raising=False)
    monkeypatch.setenv("NEPTUNE_API_TOKEN", "token")
    monkeypatch.setenv("NEPTUNE_USERNAME", "user")
    try:
        neptune_writer = neptune_log_writer.NeptuneLogWriter(str(tmp_path / "nep"), "proj")
        neptune_writer.stop()
        assert neptune_writer.file_writer is None
    finally:
        neptune_writer.close()
