# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import numpy as np
import os
import pathlib
from dataclasses import asdict
from torch.utils.tensorboard import SummaryWriter

from rsl_rl.utils.log_writer import LogWriter

try:
    import wandb  # type: ignore
except ModuleNotFoundError:
    wandb = None


class WandbLogWriter(SummaryWriter, LogWriter):
    """Summary writer for W&B."""

    def __init__(self, log_dir: str, project_name: str) -> None:
        """Initialize a W&B run for logging."""
        if wandb is None:
            raise ModuleNotFoundError("wandb package is required to log to Weights and Biases.")
        super().__init__(log_dir, flush_secs=10)

        # Get the run name
        run_name = os.path.split(log_dir)[-1]

        try:
            entity = os.environ["WANDB_USERNAME"]
        except KeyError:
            entity = None

        # Initialize wandb
        wandb.init(
            project=project_name,
            entity=entity,
            name=run_name,
            config={"log_dir": log_dir},
        )

    def add_scalar(
        self,
        tag: str,
        scalar_value: float,
        global_step: int | None = None,
        walltime: float | None = None,
        new_style: bool = False,
    ) -> None:
        """Log a scalar to both TensorBoard and W&B."""
        super().add_scalar(tag, scalar_value, global_step=global_step, walltime=walltime, new_style=new_style)
        wandb.log({tag: scalar_value}, step=global_step)

    def add_image(
        self,
        tag: str,
        img_tensor: np.ndarray,
        global_step: int | None = None,
        walltime: float | None = None,
        dataformats: str = "HWC",
    ) -> None:
        """Log an image of shape (H, W, C) to both TensorBoard and W&B."""
        super().add_image(tag, img_tensor, global_step=global_step, walltime=walltime, dataformats=dataformats)
        wandb.log({tag: wandb.Image(img_tensor)}, step=global_step)

    def store_config(self, env_cfg: dict | object, train_cfg: dict) -> None:
        """Upload environment and training configuration to W&B."""
        wandb.config.update({"train_cfg": train_cfg})
        if isinstance(env_cfg, dict):
            wandb.config.update({"env_cfg": env_cfg})
            return
        try:
            wandb.config.update({"env_cfg": env_cfg.to_dict()})  # type: ignore
        except Exception:
            wandb.config.update({"env_cfg": asdict(env_cfg)})  # type: ignore

    def save_model(self, model_path: str, it: int) -> None:
        """Upload a model checkpoint artifact to W&B."""
        wandb.save(model_path, base_path=os.path.dirname(model_path))

    def save_file(self, path: str) -> None:
        """Upload an arbitrary file artifact to W&B."""
        wandb.save(path, base_path=os.path.dirname(path))

    def save_video(self, video: pathlib.Path, it: int) -> None:
        """Upload a video artifact to W&B."""
        wandb.log({"video": wandb.Video(str(video), format="mp4")}, step=it)

    def stop(self) -> None:
        """Finish the active W&B run."""
        try:
            wandb.finish()
        finally:
            self.close()

    def abort(self) -> None:
        """Finish the active W&B run and mark it as failed."""
        try:
            wandb.finish(exit_code=1)
        finally:
            self.close()
