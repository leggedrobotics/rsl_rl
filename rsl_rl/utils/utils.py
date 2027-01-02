# Copyright (c) 2021-2026, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


from __future__ import annotations

import copy
import importlib
import pkgutil
import torch
import warnings
from collections.abc import Iterable
from tensordict import TensorDict
from typing import Any, Callable

import rsl_rl


def get_param(param: Any, idx: int) -> Any:
    """Get a parameter for the given index.

    Args:
        param: Parameter or list/tuple of parameters.
        idx: Index to get the parameter for.
    """
    if isinstance(param, (tuple, list)):
        return param[idx]
    else:
        return param


def resolve_nn_activation(act_name: str) -> torch.nn.Module:
    """Resolve the activation function from the name.

    Valid activation function names are: ``"elu"``, ``"selu"``, ``"relu"``, ``"crelu"``, ``"lrelu"``, ``"tanh"``,
    ``"sigmoid"``, ``"softplus"``, ``"gelu"``, ``"swish"``, ``"mish"``, ``"identity"``.

    Args:
        act_name: Name of the activation function.

    Returns:
        The activation function.

    Raises:
        ValueError: If the activation function is not found.
    """
    act_dict = {
        "elu": torch.nn.ELU(),
        "selu": torch.nn.SELU(),
        "relu": torch.nn.ReLU(),
        "crelu": torch.nn.CELU(),
        "lrelu": torch.nn.LeakyReLU(),
        "tanh": torch.nn.Tanh(),
        "sigmoid": torch.nn.Sigmoid(),
        "softplus": torch.nn.Softplus(),
        "gelu": torch.nn.GELU(),
        "swish": torch.nn.SiLU(),
        "mish": torch.nn.Mish(),
        "identity": torch.nn.Identity(),
    }

    act_name = act_name.lower()
    if act_name in act_dict:
        return act_dict[act_name]
    else:
        raise ValueError(f"Invalid activation function '{act_name}'. Valid activations are: {list(act_dict.keys())}")


def resolve_optimizer(optimizer_name: str) -> torch.optim.Optimizer:
    """Resolve the optimizer from the name.

    Valid optimizer names are: ``"adam"``, ``"adamw"``, ``"sgd"``, ``"rmsprop"``.

    Args:
        optimizer_name: Name of the optimizer.

    Returns:
        The optimizer.

    Raises:
        ValueError: If the optimizer is not found.
    """
    optimizer_dict = {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "sgd": torch.optim.SGD,
        "rmsprop": torch.optim.RMSprop,
    }

    optimizer_name = optimizer_name.lower()
    if optimizer_name in optimizer_dict:
        return optimizer_dict[optimizer_name]
    else:
        raise ValueError(f"Invalid optimizer '{optimizer_name}'. Valid optimizers are: {list(optimizer_dict.keys())}")


def resolve_callable(callable_or_name: type | Callable | str) -> Callable:
    """Resolve a callable from a string, type, or return callable directly.

    This function supports resolving callables from a direct callable input or from a string in one of these formats:

    - Direct callable: pass a type or function directly (for example, ``MyClass`` or ``my_func``).
    - Qualified name with colon: ``"module.path:Attr.Nested"`` (explicit, recommended).
    - Qualified name with dot: ``"module.path.ClassName"`` (implicit).
    - Simple name: for example ``"PPO"`` or ``"ActorCritic"`` (searched within ``rsl_rl``).

    Args:
        callable_or_name: A callable (type/function) or string name.

    Returns:
        The resolved callable.

    Raises:
        TypeError: If input is neither a callable nor a string.
        ImportError: If the module cannot be imported.
        AttributeError: If the attribute cannot be found in the module.
        ValueError: If a simple name cannot be found in rsl_rl packages.
    """
    # Already a callable - return directly
    if callable(callable_or_name):
        return callable_or_name

    # Must be a string at this point
    if not isinstance(callable_or_name, str):
        raise TypeError(f"Expected callable or string, got {type(callable_or_name)}")

    # Handle qualified name with colon separator (e.g., "module.path:Attr.Nested")
    if ":" in callable_or_name:
        module_path, attr_path = callable_or_name.rsplit(":", 1)
        # Try to import the module
        module = importlib.import_module(module_path)
        # Try to get the attribute
        obj = module
        for attr in attr_path.split("."):
            obj = getattr(obj, attr)
        return obj  # type: ignore

    # Handle qualified name with dot separator (e.g., "module.path.ClassName")
    if "." in callable_or_name:
        parts = callable_or_name.split(".")
        module_found = False
        for i in range(len(parts) - 1, 0, -1):
            # Try to import the module with the first i parts
            module_path = ".".join(parts[:i])
            attr_parts = parts[i:]
            try:
                module = importlib.import_module(module_path)
            except ModuleNotFoundError:
                continue
            module_found = True
            # Once a module is found, try to get the attribute
            obj = module
            try:
                for attr in attr_parts:
                    obj = getattr(obj, attr)
                return obj  # type: ignore
            except AttributeError:
                continue
        if module_found:
            raise AttributeError(f"Could not resolve '{callable_or_name}': attribute not found in module")
        else:
            raise ImportError(f"Could not resolve '{callable_or_name}': no valid module.attr split found")

    # Simple name - look for it in rsl_rl
    for _, module_name, _ in pkgutil.iter_modules(rsl_rl.__path__, "rsl_rl."):
        module = importlib.import_module(module_name)
        if hasattr(module, callable_or_name):
            return getattr(module, callable_or_name)

    # Raise error if no approach worked
    raise ValueError(
        f"Could not resolve '{callable_or_name}'. Use qualified name like 'module.path:ClassName' "
        f"or pass the class directly."
    )


def resolve_class(cfg: dict) -> tuple[Callable, dict]:
    """Resolve the class referenced by ``cfg["class_name"]`` without mutating ``cfg``.

    Args:
        cfg: Configuration dictionary with a ``"class_name"`` key and the constructor arguments of that class.

    Returns:
        The resolved class and a deep copy of ``cfg`` with ``"class_name"`` removed.
    """
    class_cfg = copy.deepcopy(cfg)
    return resolve_callable(class_cfg.pop("class_name")), class_cfg


def resolve_obs_groups(
    obs: TensorDict, obs_groups: dict[str, list[str]], default_sets: list[str]
) -> dict[str, list[str]]:
    """Validate the observation configuration and resolve missing observation sets.

    The input is an observation dictionary `obs` containing observation groups and a configuration dictionary
    `obs_groups` where the keys are the observation sets and the values are lists of observation groups.

    The configuration dictionary could for example look like::

        {
            "actor": ["group_1", "group_2"],
            "critic": ["group_1", "group_3"],
        }

    This means that the 'actor' observation set will contain the observations "group_1" and "group_2" and the 'critic'
    observation set will contain the observations "group_1" and "group_3". This function will check that all the
    observations in the 'actor' and 'critic' observation sets are present in the observation dictionary from the
    environment.

    Additionally, if one of the `default_sets`, e.g. "critic", is not present in the configuration dictionary, this
    function will:

    1. Check if a group with the same name exists in the observations and assign this group to the observation set.
    2. If 1. fails, it will assign the 'policy' observation group to the missing observation set.
    3. If 2. fails, an error is raised.

    Args:
        obs: Observations from the environment in the form of a dictionary.
        obs_groups: Dictionary mapping observation sets to lists of observation groups.
        default_sets: Default observation set names used by the algorithm. If not provided in ``obs_groups``, a
            default behavior gets triggered.

    Returns:
        The resolved observation groups.

    Raises:
        ValueError: If any observation set is an empty list.
        ValueError: If any observation set contains an observation term that is not present in the observations.
        ValueError: If a default observation set cannot be resolved according to the rules above.
    """
    # Check if obs_groups dictionary is empty
    if len(obs_groups) == 0:
        warnings.warn(
            "The observation configuration dictionary 'obs_groups' is empty and thus likely not configured. Consider"
            " configuring the 'obs_groups' dictionary explicitly"
        )
    else:
        # Check all observation sets for valid observation groups
        for set_name, groups in obs_groups.items():
            # Check if the list is empty
            if len(groups) == 0:
                raise ValueError(f"The '{set_name}' key in the 'obs_groups' dictionary can not be an empty list.")
            # Check groups exist inside the observations from the environment
            for group in groups:
                if group not in obs:
                    raise ValueError(
                        f"Observation '{group}' in observation set '{set_name}' not found in the observations from the"
                        f" environment. Available observations from the environment: {list(obs.keys())}"
                    )

    # Fill missing observation sets
    for default_set_name in default_sets:
        if default_set_name not in obs_groups:
            if default_set_name in obs:
                obs_groups[default_set_name] = [default_set_name]
                warnings.warn(
                    f"The observation configuration dictionary 'obs_groups' does not contain the '{default_set_name}'"
                    f" key. As an observation group with the name '{default_set_name}' was found, this is assumed to be"
                    f" the appropriate observation. Consider adding the '{default_set_name}' key to the 'obs_groups'"
                    f" dictionary for clarity. This behavior will be removed in a future version."
                )
            elif "policy" in obs:
                obs_groups[default_set_name] = ["policy"]
                warnings.warn(
                    f"The observation configuration dictionary 'obs_groups' does not contain the '{default_set_name}'"
                    f" key. As an observation group with the name 'policy' was found, this is assumed to be the"
                    f" appropriate observation. Consider adding the '{default_set_name}' key to the 'obs_groups'"
                    f" dictionary for clarity. This behavior will be removed in a future version."
                )
            else:
                raise ValueError(
                    f"The observation configuration dictionary 'obs_groups' does not contain the '{default_set_name}'"
                    f" key and no suitable observation could be found in the observations from the environment."
                    f" Please refer to `rsl_rl.utils.resolve_obs_groups()` for information on how to configure the"
                    f" 'obs_groups' dictionary correctly."
                )

    # Print the final parsed observation sets
    print("-" * 80)
    print("Resolved observation sets: ")
    for set_name, groups in obs_groups.items():
        print("\t", set_name, ": ", groups)
    print("-" * 80)

    return obs_groups


def find_nonfinite(
    obs: TensorDict, rewards: torch.Tensor, dones: torch.Tensor, extras: dict | None = None
) -> dict[str, torch.Tensor]:
    """Return a flag per environment output that is ``True`` if the output contains NaN or Inf values.

    .. note::
        If ``extras`` contains ``"final_obs"``, the final observations of environments that are done are checked as
        well.
    """
    flags = {f"observation group '{key}'": ~torch.isfinite(tensor).all() for key, tensor in obs.items()}
    flags["rewards"] = ~torch.isfinite(rewards).all()
    flags["dones"] = ~torch.isfinite(dones).all()
    final_obs = extras.get("final_obs") if extras is not None else None
    if final_obs is not None:
        done_mask = dones.reshape(-1).bool()
        for key, tensor in final_obs.items():
            mask = done_mask.to(tensor.device).reshape(-1, *([1] * (tensor.ndim - 1)))
            flags[f"final observation group '{key}'"] = ~(torch.isfinite(tensor) | ~mask).all()
    return flags


def raise_if_nonfinite(flags: dict[str, torch.Tensor]) -> None:
    """Raise ``ValueError`` naming the environment outputs whose flag from :func:`find_nonfinite` is set."""
    if not flags:
        return
    device = next(iter(flags.values())).device
    values = torch.stack([flag.to(device) for flag in flags.values()]).tolist()
    sources = [source for source, value in zip(flags, values) if value]
    if sources:
        raise ValueError(
            f"The {', '.join(sources)} returned by the environment contained NaN or Inf values. This usually indicates"
            " a bug in the environment's step() or reset() function."
        )


def compile_model(model: torch.nn.Module, mode: str | None = None) -> torch.nn.Module:
    """Wrap a model with :func:`torch.compile`, validating the compile mode.

    Args:
        model: The model to compile.
        mode: The :func:`torch.compile` mode. CUDA-graph modes (``"reduce-overhead"``, ``"max-autotune"``) are rejected
        because they are incompatible with the multi-model forward patterns used by the algorithms (graph replay
        overwrites the previous call's output buffer). Use ``"default"`` or ``"max-autotune-no-cudagraphs"`` instead.
        Defaults to ``None``, in which case compilation is disabled.

    Returns:
        The compiled model, or the original model if ``mode`` is ``None``.

    Raises:
        ValueError: If ``mode`` is one of the unsupported CUDA-graph modes.
    """
    if mode is None:
        return model
    if mode in ("reduce-overhead", "max-autotune"):
        raise ValueError(
            f"torch_compile_mode='{mode}' uses CUDA graphs which are incompatible with the algorithms' multi-model "
            f"forward pattern. Use 'default' or 'max-autotune-no-cudagraphs', or set to None to disable."
        )
    return torch.compile(model, mode=mode)  # type: ignore


def configure_optimizer_capture(optimizer: torch.optim.Optimizer, *, use_cuda_graph: bool, device: str) -> None:
    """Set the optimizer's capture mode, learning rate representation, and step-counter device."""
    for param_group in optimizer.param_groups:
        if use_cuda_graph and "capturable" not in param_group:
            raise ValueError("CUDA graphs require a capturable optimizer such as Adam or AdamW.")
        if "capturable" in param_group:
            param_group["capturable"] = use_cuda_graph
        if use_cuda_graph:
            param_group["lr"] = torch.as_tensor(param_group["lr"], device=device)
        else:
            param_group["lr"] = float(param_group["lr"])

    for state in optimizer.state.values():
        if "step" in state:
            state["step"] = state["step"].to(device if use_cuda_graph else "cpu")


class CudaGraphCallable:
    """Run a function in a CUDA graph after a few eager warm-up calls.

    The inputs of each call are copied into static buffers before the graph is replayed. The function must only use
    tensor operations that are valid during graph capture and return a dictionary of tensors.
    """

    def __init__(self, fn: Callable[..., dict[str, torch.Tensor]], device: str, num_warmup: int = 3) -> None:
        """Initialize the graph wrapper.

        Args:
            fn: Function to capture. Must return a dictionary of tensors.
            device: CUDA device on which to run warm-up calls and capture the graph.
            num_warmup: Number of eager calls before graph capture.
        """
        self.fn = fn
        self.num_warmup = num_warmup
        self.num_calls = 0
        self.graph: torch.cuda.CUDAGraph | None = None
        self._stream = torch.cuda.Stream(device=device)

    def __call__(self, *args: torch.Tensor | TensorDict) -> dict[str, torch.Tensor]:
        """Run an eager warm-up call or replay the captured graph with new inputs."""
        with torch.cuda.device(self._stream.device):
            if self.graph is None and self.num_calls < self.num_warmup:
                # Run eager warm-up calls on the capture stream before recording the graph
                self.num_calls += 1
                self._stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self._stream):
                    outputs = self.fn(*args)
                torch.cuda.current_stream().wait_stream(self._stream)
                return outputs
            if self.graph is None:
                # Capture the function using inputs with fixed memory addresses
                self._static_args = tuple(arg.clone() for arg in args)
                self.graph = torch.cuda.CUDAGraph()
                with torch.inference_mode(False):
                    self.graph.register_generator_state(torch.cuda.default_generators[self._stream.device.index])
                with torch.cuda.graph(self.graph, stream=self._stream):
                    self._static_outputs = self.fn(*self._static_args)
            else:
                # Copy new inputs into the buffers referenced by the captured graph
                for static, arg in zip(self._static_args, args):
                    static.copy_(arg)

            # Replay the graph and return independent copies of its outputs
            self.graph.replay()
            return {key: value.clone() for key, value in self._static_outputs.items()}


def reduce_gradients_in_buckets(params: Iterable[torch.nn.Parameter], world_size: int, bucket_mb: float) -> None:
    """Average gradients across GPUs in bounded-size buckets.

    Gradients are packed into buffers of at most ``bucket_mb`` and reduced with a single
    ``all_reduce`` call per buffer. A gradient larger than the bucket on its own is reduced in
    contiguous slices instead. This bounds the size of the temporary packed buffer while still
    batching small gradients together to limit the number of collective calls.

    Args:
        params: Parameters whose gradients should be reduced. Parameters with no gradient are skipped.
        world_size: Number of distributed processes to average the summed gradients over.
        bucket_mb: Maximum size, in megabytes, of a single packed buffer.
    """
    bucket_bytes = int(bucket_mb * 1024 * 1024)
    grads = [param.grad.view(-1) for param in params if param.grad is not None]
    start = 0
    while start < len(grads):
        nbytes = grads[start].numel() * grads[start].element_size()
        if nbytes > bucket_bytes:
            # A single gradient larger than the bucket is reduced in contiguous slices
            flat_grad = grads[start]
            chunk_numel = max(1, bucket_bytes // flat_grad.element_size())
            for offset in range(0, flat_grad.numel(), chunk_numel):
                chunk = flat_grad.narrow(0, offset, min(chunk_numel, flat_grad.numel() - offset))
                torch.distributed.all_reduce(chunk, op=torch.distributed.ReduceOp.SUM)
                chunk /= world_size
            start += 1
            continue

        filled_bytes = 0
        end = start
        while end < len(grads):
            # A smaller gradient is packed with others until the bucket is full
            grad_bytes = grads[end].numel() * grads[end].element_size()
            if filled_bytes + grad_bytes > bucket_bytes:
                break
            filled_bytes += grad_bytes
            end += 1

        packed = torch.cat(grads[start:end])
        torch.distributed.all_reduce(packed, op=torch.distributed.ReduceOp.SUM)
        packed /= world_size
        offset = 0
        for flat_grad in grads[start:end]:
            numel = flat_grad.numel()
            flat_grad.copy_(packed[offset : offset + numel])
            offset += numel
        start = end


def split_and_pad_trajectories(
    tensor: torch.Tensor | TensorDict, dones: torch.Tensor
) -> tuple[torch.Tensor | TensorDict, torch.Tensor]:
    """Split trajectories at done indices.

    Split trajectories, concatenate them and pad with zeros up to the length of the longest trajectory. Return masks
    corresponding to valid parts of the trajectories.

    Example (transposed for readability):
        Input: [[a1, a2, a3, a4 | a5, a6],
                [b1, b2 | b3, b4, b5 | b6]]

        Output:[[a1, a2, a3, a4], | [[True, True, True, True],
                [a5, a6, 0, 0],   |  [True, True, False, False],
                [b1, b2, 0, 0],   |  [True, True, False, False],
                [b3, b4, b5, 0],  |  [True, True, True, False],
                [b6, 0, 0, 0]]    |  [True, False, False, False]]

    Assumes that the input has the following order of dimensions: [time, number of envs, additional dimensions]
    """
    dones = dones.clone()
    dones[-1] = 1
    # Permute the buffers to have the order (num_envs, num_transitions_per_env, ...) for correct reshaping
    flat_dones = dones.transpose(1, 0).reshape(-1, 1)
    # Get length of trajectory by counting the number of successive not done elements
    done_indices = torch.cat((flat_dones.new_tensor([-1], dtype=torch.int64), flat_dones.nonzero()[:, 0]))
    trajectory_lengths = done_indices[1:] - done_indices[:-1]
    trajectory_lengths_list = trajectory_lengths.tolist()
    # Extract the individual trajectories
    if isinstance(tensor, TensorDict):
        padded_trajectories = {}
        for k, v in tensor.items():
            # Split the tensor into trajectories
            trajectories = torch.split(v.transpose(1, 0).flatten(0, 1), trajectory_lengths_list)
            # Add at least one full length trajectory
            trajectories = (*trajectories, torch.zeros(v.shape[0], *v.shape[2:], device=v.device))
            # Pad the trajectories to the length of the longest trajectory
            padded_trajectories[k] = torch.nn.utils.rnn.pad_sequence(trajectories)  # type: ignore
            # Remove the added trajectory
            padded_trajectories[k] = padded_trajectories[k][:, :-1]
        padded_trajectories = TensorDict(
            padded_trajectories, batch_size=[tensor.batch_size[0], len(trajectory_lengths_list)], device=tensor.device
        )
    else:
        # Split the tensor into trajectories
        trajectories = torch.split(tensor.transpose(1, 0).flatten(0, 1), trajectory_lengths_list)
        # Add at least one full length trajectory
        trajectories = (*trajectories, torch.zeros(tensor.shape[0], *tensor.shape[2:], device=tensor.device))
        # Pad the trajectories to the length of the longest trajectory
        padded_trajectories = torch.nn.utils.rnn.pad_sequence(trajectories)  # type: ignore
        # Remove the added trajectory
        padded_trajectories = padded_trajectories[:, :-1]
    # Create masks for the valid parts of the trajectories
    trajectory_masks = trajectory_lengths > torch.arange(0, tensor.shape[0], device=tensor.device).unsqueeze(1)
    return padded_trajectories, trajectory_masks


class _UnpadTrajectoryFn(torch.autograd.Function):
    """Differentiable trajectory unpadding using direct ``index_copy_`` for unique valid indices."""

    @staticmethod
    def forward(
        ctx: torch.autograd.function.FunctionCtx,
        trajectories: torch.Tensor,
        flat_idx: torch.Tensor,
        num_steps: int,
        num_trajs: int,
    ) -> torch.Tensor:
        """Gather valid trajectory elements with ``index_select``."""
        num_envs = flat_idx.shape[0] // num_steps
        ctx.save_for_backward(flat_idx)
        ctx.num_steps = num_steps
        ctx.num_trajs = num_trajs
        return (
            trajectories.reshape(-1, *trajectories.shape[2:])
            .index_select(0, flat_idx)
            .reshape(num_envs, num_steps, *trajectories.shape[2:])
            .transpose(1, 0)
        )

    @staticmethod
    def backward(
        ctx: torch.autograd.function.FunctionCtx, grad_output: torch.Tensor
    ) -> tuple[torch.Tensor, None, None, None]:
        """Scatter gradients into the padded trajectory buffer via ``index_copy_``."""
        (flat_idx,) = ctx.saved_tensors
        num_steps: int = ctx.num_steps
        num_trajs: int = ctx.num_trajs
        grad_input = torch.zeros(
            num_steps * num_trajs,
            *grad_output.shape[2:],
            dtype=grad_output.dtype,
            device=grad_output.device,
        )
        grad_input.index_copy_(0, flat_idx, grad_output.transpose(1, 0).reshape(-1, *grad_output.shape[2:]))
        return grad_input.reshape(num_steps, num_trajs, *grad_output.shape[2:]), None, None, None


def _unpad_tensor(tensor: torch.Tensor, flat_idx: torch.Tensor, num_steps: int) -> torch.Tensor:
    """Unpad a single trajectory tensor using precomputed flat valid indices."""
    if torch.is_grad_enabled() and tensor.requires_grad:
        return _UnpadTrajectoryFn.apply(tensor, flat_idx, num_steps, tensor.shape[1])
    return (
        tensor.reshape(-1, *tensor.shape[2:])
        .index_select(0, flat_idx)
        .reshape(-1, num_steps, *tensor.shape[2:])
        .transpose(1, 0)
    )


def _unpad_tensordict(td: TensorDict, flat_idx: torch.Tensor, num_steps: int) -> TensorDict:
    """Unpad a TensorDict of trajectories using precomputed flat valid indices."""
    out_batch = [num_steps, flat_idx.shape[0] // num_steps] if num_steps > 0 else [0, 0]
    return TensorDict(
        {
            key: (
                _unpad_tensordict(val, flat_idx, num_steps)
                if isinstance(val, TensorDict)
                else _unpad_tensor(val, flat_idx, num_steps)
            )
            for key, val in td.items()
        },
        batch_size=out_batch,
        device=td.device,
    )


def unpad_trajectories(trajectories: torch.Tensor | TensorDict, masks: torch.Tensor) -> torch.Tensor | TensorDict:
    """Do the inverse operation of `split_and_pad_trajectories()`."""
    num_steps, num_trajs = masks.shape
    traj_idx, step_idx = masks.transpose(1, 0).nonzero(as_tuple=True)
    flat_idx = step_idx * num_trajs + traj_idx
    if isinstance(trajectories, TensorDict):
        return _unpad_tensordict(trajectories, flat_idx, num_steps)
    return _unpad_tensor(trajectories, flat_idx, num_steps)
