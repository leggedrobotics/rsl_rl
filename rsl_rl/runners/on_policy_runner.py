# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import importlib.util
import os
import tempfile
import time
import torch
from typing import Callable

from rsl_rl.algorithms import PPO, SHAC
from rsl_rl.env import VecEnv
from rsl_rl.models import MLPModel, SuperMimicActor
from rsl_rl.utils import find_nonfinite, raise_if_nonfinite, resolve_callable
from rsl_rl.utils.logger import Logger


class OnPolicyRunner:
    """On-policy runner for reinforcement learning algorithms."""

    alg: PPO | SHAC
    """The actor-critic algorithm."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        """Construct the runner, algorithm, and logging stack."""
        self.env = env
        self.cfg = train_cfg
        self.device = device

        # Setup multi-GPU training if enabled
        self._configure_multi_gpu()

        # Query observations from the environment for algorithm construction
        obs = self.env.get_observations()

        # Create the algorithm
        alg_class: type[PPO | SHAC] = resolve_callable(self.cfg["algorithm"]["class_name"])  # type: ignore
        self.alg = alg_class.construct_algorithm(obs, self.env, self.cfg, self.device)

        # Create the logger
        self.logger = Logger(
            log_dir=log_dir,
            cfg=self.cfg,
            env_cfg=self.env.cfg,
            num_envs=self.env.num_envs,
            is_distributed=self.is_distributed,
            gpu_world_size=self.gpu_world_size,
            gpu_global_rank=self.gpu_global_rank,
            device=self.device,
        )

        self.current_learning_iteration: int | None = None
        self.iteration_callbacks: list[Callable[[OnPolicyRunner, int, dict, dict], None]] = []

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        """Run the learning loop for the specified number of iterations."""
        # Randomize initial episode lengths (for exploration)
        if init_at_random_ep_len:
            if isinstance(self.env.max_episode_length, torch.Tensor):
                self.env.episode_length_buf = (
                    torch.rand_like(self.env.episode_length_buf, dtype=torch.float)
                    * self.env.max_episode_length.to(self.env.episode_length_buf.device)
                ).to(self.env.episode_length_buf.dtype)
            else:
                self.env.episode_length_buf = torch.randint_like(
                    self.env.episode_length_buf, high=int(self.env.max_episode_length)
                )

        # Start learning
        obs = self.env.get_observations().to(self.device)
        self.alg.train_mode()  # switch to train mode (for dropout for example)

        # Ensure all parameters are in-synced
        if self.is_distributed:
            print(f"Synchronizing parameters for rank {self.gpu_global_rank}...")
            self.alg.broadcast_parameters()

        # Initialize the logging writer
        self.logger.init_logging_writer()

        # Start training
        start_it = 0 if self.current_learning_iteration is None else self.current_learning_iteration + 1
        total_it = start_it + num_learning_iterations
        check_for_nan = self.cfg.get("check_for_nan", True)
        try:
            for it in range(start_it, total_it):
                start = time.time()
                # Rollout
                with torch.inference_mode():
                    nonfinite: dict[str, torch.Tensor] = {}
                    for _ in range(self.cfg["num_steps_per_env"]):
                        # Sample actions
                        actions = self.alg.act(obs)
                        # Step the environment
                        obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                        # Record NaN or Inf values from the environment
                        if check_for_nan:
                            for source, flag in find_nonfinite(obs, rewards, dones, extras).items():
                                nonfinite[source] = nonfinite[source] | flag if source in nonfinite else flag
                        # Move to device
                        obs, rewards, dones = (obs.to(self.device), rewards.to(self.device), dones.to(self.device))
                        # Process the step
                        step_dict = self.alg.process_env_step(obs, rewards, dones, extras)
                        # Book keeping
                        self.logger.process_env_step(dones, extras, step_dict)

                    # Raise if the environment returned NaN or Inf values
                    if check_for_nan:
                        raise_if_nonfinite(nonfinite, self.device if self.is_distributed else None)

                    stop = time.time()
                    collect_time = stop - start
                    start = stop

                    # Compute returns
                    self.alg.compute_returns(obs)

                # Update policy
                loss_dict, stats_dict = self.alg.update()

                stop = time.time()
                learn_time = stop - start
                self.current_learning_iteration = it

                # Call external functions if registered
                for callback in self.iteration_callbacks:
                    callback(self, it, loss_dict, stats_dict)

                # Log information
                self.logger.log(
                    it=it,
                    start_it=start_it,
                    total_it=total_it,
                    collect_time=collect_time,
                    learn_time=learn_time,
                    loss_dict=loss_dict,
                    stats_dict=stats_dict,
                )

                # Save model
                if self.logger.writer is not None and it % self.cfg["save_interval"] == 0:
                    self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))  # type: ignore

            # Save the final model after training
            if self.logger.writer is not None and self.current_learning_iteration is not None:
                self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))  # type: ignore

        except BaseException:
            # Close the run as aborted, e.g., due to a KeyboardInterrupt or an exception
            self.logger.abort_logging_writer()
            raise
        finally:
            # Release captured CUDA graphs
            if self.is_distributed and getattr(self.alg, "release_cuda_graphs", None) is not None:
                self.alg.release_cuda_graphs()  # type: ignore

        # Close the run as finished
        self.logger.stop_logging_writer()

    def save(self, path: str, infos: dict | None = None) -> None:
        """Save the models and training state to a given path and upload them if external logging is used."""
        saved_dict = self.alg.save()
        saved_dict["iter"] = self.current_learning_iteration
        saved_dict["infos"] = infos
        torch.save(saved_dict, path)
        # Upload model to external logging services
        self.logger.save_model(path, self.current_learning_iteration)  # type: ignore

    def load(
        self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None
    ) -> dict:
        """Load the models and training state from a given path.

        Args:
            path (str): Path to load the model from.
            load_cfg (dict | None): Optional dictionary that defines what models and states to load. If None, all
                models and states are loaded.
            strict (bool): Whether state_dict loading should be strict.
            map_location (str | None): Device mapping for loading the model.
        """
        loaded_dict = torch.load(path, weights_only=False, map_location=map_location)
        load_iteration = self.alg.load(loaded_dict, load_cfg, strict)
        if load_iteration:
            self.current_learning_iteration = loaded_dict["iter"]
        return loaded_dict["infos"]

    def get_inference_policy(self, device: str | None = None) -> MLPModel | SuperMimicActor:
        """Return the policy on the requested device for inference."""
        self.alg.eval_mode()  # Switch to evaluation mode (e.g. for dropout)
        return self.alg.get_policy().to(device)  # type: ignore

    def export_policy_to_jit(self, path: str, filename: str = "policy.pt") -> None:
        """Export the model to a Torch JIT file."""
        jit_model = self.alg.get_policy().as_jit()
        jit_model.to("cpu")
        jit_model.eval()

        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        save_path = os.path.join(path, filename)

        # Trace and save the model
        traced_model = torch.jit.script(jit_model)
        traced_model.save(save_path)

    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
        """Export the model into an ONNX file."""
        onnx_model = self.alg.get_policy().as_onnx()
        onnx_model.to("cpu")
        onnx_model.eval()

        if not os.path.exists(path):
            os.makedirs(path, exist_ok=True)
        save_path = os.path.join(path, filename)

        # Trace and save the model
        torch.onnx.export(
            onnx_model,
            onnx_model.get_dummy_inputs(),  # type: ignore
            save_path,
            export_params=True,
            opset_version=18,
            verbose=verbose,
            input_names=onnx_model.input_names,  # type: ignore
            output_names=onnx_model.output_names,  # type: ignore
        )

    def export_policy_to_executorch(self, path: str, filename: str = "policy.pte", backend: str = "xnnpack") -> None:
        """Export a policy into an ExecuTorch program file.

        The program uses the same inputs and outputs as the ONNX export, in the same order. Their names are stored in
        the program as the constant methods ``input_names`` and ``output_names``.

        It requires the ``executorch`` package. Version 1.6.0 requires exactly torch 2.15.0 and Python 3.11 or newer, so
        installing it can replace the ``torch`` of a training environment. If that is a problem, export in a separate
        environment. The runtime parses a program in native code, so load only programs from sources you trust.

        Args:
            path: Directory to save the program to.
            filename: Name of the program file. It must end with ``.pte``.
            backend: ``"xnnpack"`` for optimized CPU kernels, ``"portable"`` for reference CPU kernels, ``"cuda"`` for
                NVIDIA GPUs, or ``"tensorrt"`` for NVIDIA GPUs through TensorRT. The CUDA backend needs ``executorch``
                1.6 or newer, a CUDA build of ``torch``, and a GPU. It also writes the weights to ``<name>.ptd`` in
                ``path``, where ``<name>`` is ``filename`` without ``.pte``, and the program has to be loaded together
                with that file. ExecuTorch rejects a name it cannot use for that file. A CUDA program contains native
                code built for the GPU, CPU architecture, and system libraries of the exporting machine, so export on a
                Linux machine like the one that runs the policy, with a CUDA toolkit and a C++ compiler installed.
                Loading a CUDA program runs that code. It runs on GPU 0, so choose the GPU with
                ``CUDA_VISIBLE_DEVICES``, and keep GPU 0 as the current device of the process that loads and runs it.
                The TensorRT backend runs on Linux and needs ``torch_tensorrt`` 2.15 or newer, installed with
                ``pip install "torch_tensorrt[executorch]>=2.15"``, a CUDA 13 build of ``torch``, and a GPU. It builds
                the engines on GPU 0, even when the calling process uses another GPU, and the program runs on GPU 0. So
                choose the GPU with ``CUDA_VISIBLE_DEVICES``, and on a shared machine export in a separate process
                started with it. The engines load only with the same TensorRT version on the same kind of GPU, so
                export on the machine that runs the policy. To load the program in Python, import
                ``torch_tensorrt_executorch_runtime`` before loading it, which adds the TensorRT backend to the
                ExecuTorch runtime. In C++, link ``executorch::backend_tensorrt`` from the
                ``executorch_backend_tensorrt`` CMake package that ``torch_tensorrt_executorch_runtime`` ships, together
                with ExecuTorch's ``backend_cuda`` and ``kernels_optimized``.

        Raises:
            ValueError: If the backend is unknown or the filename does not end with ``.pte``.
            ModuleNotFoundError: If the ``executorch`` package, or for ``"tensorrt"`` the ``torch_tensorrt`` package,
                is not installed.
        """
        if backend not in ("xnnpack", "portable", "cuda", "tensorrt"):
            raise ValueError(
                f"Unknown ExecuTorch backend: {backend}. Choose 'xnnpack', 'portable', 'cuda', or 'tensorrt'."
            )
        if not filename.endswith(".pte"):
            raise ValueError(f"ExecuTorch program filename must end with '.pte': {filename}")
        if backend == "tensorrt" and not all(
            importlib.util.find_spec(name) for name in ("torch_tensorrt", "executorch")
        ):
            raise ModuleNotFoundError(
                "torch_tensorrt and executorch packages are required for the TensorRT backend:"
                ' pip install "torch_tensorrt[executorch]>=2.15"'
            )
        if importlib.util.find_spec("executorch") is None:
            raise ModuleNotFoundError("executorch package is required to export a policy to ExecuTorch.")
        from torch._decomp import get_decompositions

        from executorch.exir import to_edge_transform_and_lower  # type: ignore

        model = self.alg.get_policy().as_onnx()
        model.eval()
        os.makedirs(path, exist_ok=True)
        constant_methods = {"input_names": model.input_names, "output_names": model.output_names}

        if backend == "tensorrt":
            import torch_tensorrt  # type: ignore

            with torch.cuda.device(0), tempfile.TemporaryDirectory() as cache_dir:
                model.to("cuda")
                inputs = [x.to("cuda") for x in model.get_dummy_inputs()]
                compiled = torch_tensorrt.dynamo.compile(
                    torch.export.export(model, tuple(inputs)),
                    inputs=inputs,
                    min_block_size=1,
                    disable_tf32=True,
                    timing_cache_path=os.path.join(cache_dir, "timing_cache.bin"),
                )
                torch_tensorrt.save(
                    compiled,
                    os.path.join(path, filename),
                    output_format="executorch",
                    constant_methods=constant_methods,
                )
            return

        model.to("cpu")

        if backend == "xnnpack":
            from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner  # type: ignore

            partitioner = [XnnpackPartitioner()]
        elif backend == "portable":
            partitioner = []
        else:
            from executorch.backends.cuda.cuda_backend import CudaBackend  # type: ignore
            from executorch.backends.cuda.cuda_partitioner import CudaPartitioner  # type: ignore

            partitioner = [
                CudaPartitioner([
                    CudaBackend.generate_method_name_compile_spec("forward"),
                    CudaBackend.generate_data_name_compile_spec(filename.removesuffix(".pte")),
                ])
            ]

        exported = torch.export.export(model, model.get_dummy_inputs())  # type: ignore
        exported = exported.run_decompositions(get_decompositions([torch.ops.aten.adaptive_max_pool2d]))
        program = to_edge_transform_and_lower(
            exported,
            partitioner=partitioner,
            constant_methods=constant_methods,
        ).to_executorch()

        with open(os.path.join(path, filename), "wb") as f:
            program.write_to_file(f)
        if backend == "cuda":
            program.write_tensor_data_to_file(path)

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        """Register a repository path whose git status should be logged."""
        self.logger.git_status_repos.append(repo_file_path)

    def _configure_multi_gpu(self) -> None:
        """Configure multi-gpu training."""
        # Check if distributed training is enabled
        self.gpu_world_size = int(os.getenv("WORLD_SIZE", "1"))
        self.is_distributed = self.gpu_world_size > 1

        # If not distributed training, set local and global rank to 0 and return
        if not self.is_distributed:
            self.gpu_local_rank = 0
            self.gpu_global_rank = 0
            self.cfg["multi_gpu"] = None
            return

        # Get rank and world size
        self.gpu_local_rank = int(os.getenv("LOCAL_RANK", "0"))
        self.gpu_global_rank = int(os.getenv("RANK", "0"))

        # Make a configuration dictionary
        self.cfg["multi_gpu"] = {
            "global_rank": self.gpu_global_rank,  # Rank of the main process
            "local_rank": self.gpu_local_rank,  # Rank of the current process
            "world_size": self.gpu_world_size,  # Total number of processes
        }

        # Check if user has device specified for local rank
        if self.device != f"cuda:{self.gpu_local_rank}":
            raise ValueError(
                f"Device '{self.device}' does not match expected device for local rank '{self.gpu_local_rank}'."
            )
        # Validate multi-GPU configuration
        if self.gpu_local_rank >= self.gpu_world_size:
            raise ValueError(
                f"Local rank '{self.gpu_local_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )
        if self.gpu_global_rank >= self.gpu_world_size:
            raise ValueError(
                f"Global rank '{self.gpu_global_rank}' is greater than or equal to world size '{self.gpu_world_size}'."
            )

        # Initialize torch distributed
        torch.distributed.init_process_group(backend="nccl", rank=self.gpu_global_rank, world_size=self.gpu_world_size)
        # Set device to the local rank
        torch.cuda.set_device(self.gpu_local_rank)
