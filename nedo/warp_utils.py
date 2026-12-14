from contextlib import nullcontext
import ctypes
from functools import lru_cache

import torch
try:
    import torch_musa  # noqa: F401
except ImportError:
    pass
import triton
import warp as wp


def is_gpu_device(device: torch.device | str) -> bool:
    dtype = device if isinstance(device, str) else device.type
    return dtype.startswith("musa") or dtype.startswith("cuda")


def is_gpu_tensor(tensor: torch.Tensor) -> bool:
    return tensor.device.type in ("musa", "cuda")


def gpu_backend(device: torch.device | None = None):
    if device is not None:
        if device.type == "musa":
            return torch.musa
        if device.type == "cuda":
            return torch.cuda
    if hasattr(torch, "musa") and torch.musa.is_available():
        return torch.musa
    return torch.cuda


def gpu_synchronize(device: torch.device | None = None):
    mod = gpu_backend(device)
    if device is not None and device.type in ("musa", "cuda"):
        mod.synchronize(device)
    else:
        mod.synchronize()


def gpu_stream(device: torch.device):
    return gpu_backend(device).Stream(device=device)


def gpu_current_stream(device: torch.device):
    return gpu_backend(device).current_stream(device)


def gpu_stream_ctx(stream, device: torch.device | None = None):
    return gpu_backend(device).stream(stream)


def gpu_graph(device: torch.device | None = None):
    mod = gpu_backend(device)
    cls = getattr(mod, "MUSAGraph", None) or getattr(mod, "CUDAGraph")
    return cls()


def gpu_graph_ctx(graph, *, stream=None, pool=None, device: torch.device | None = None):
    mod = gpu_backend(device)
    if pool is not None:
        return mod.graph(graph, pool=pool, stream=stream)
    return mod.graph(graph, stream=stream)


def gpu_mem_pool(device: torch.device | None = None):
    mod = gpu_backend(device)
    pool_cls = getattr(mod, "MemPool", None)
    return pool_cls() if pool_cls is not None else None


def gpu_use_mem_pool(pool, device: torch.device | None = None):
    if pool is None:
        return nullcontext()
    return gpu_backend(device).use_mem_pool(pool)


def gpu_graph_pool_handle(device: torch.device | None = None):
    return gpu_backend(device).graph_pool_handle()


def retire_musa_graph(obj) -> None:
    """Keep replaced MUSA conditional graph objects alive until process exit to avoid MUSA 5.2 driver teardown segfaults."""
    if obj is not None:
        ctypes.pythonapi.Py_IncRef(ctypes.py_object(obj))


_CONDITIONAL_WARMED: set[int] = set()


def warmup_conditional_graph(device: torch.device):
    """Pre-load Warp's MUSA conditional graph helper module during solver initialization."""
    if device.type != "musa":
        return
    idx = 0 if device.index is None else int(device.index)
    if idx in _CONDITIONAL_WARMED:
        return
    _CONDITIONAL_WARMED.add(idx)
    wp.init()
    cond = torch.zeros(1, dtype=torch.int32, device=device)
    cond_wp = wp.from_torch(cond)
    stream = gpu_stream(device)
    stream.wait_stream(gpu_current_stream(device))
    warp_s = stream_from_torch(stream)
    graph = gpu_graph(device)
    with gpu_graph_ctx(graph, stream=stream, device=device), wp.ScopedStream(warp_s, sync_enter=False, sync_exit=False):
        wp.capture_begin(stream=warp_s, external=True)
        try:
            wp.capture_if(cond_wp, lambda: None, stream=warp_s)
        finally:
            wp_g = wp.capture_end(stream=warp_s)
    gpu_current_stream(device).wait_stream(stream)
    gpu_synchronize(device)
    retire_musa_graph((graph, wp_g, cond, cond_wp))


@lru_cache(maxsize=1)
def triton_warp_size() -> int:
    try:
        return int(triton.runtime.driver.active.get_current_target().warp_size)
    except Exception:
        return 128 if (hasattr(torch, "musa") and torch.musa.is_available()) else 32


def warps_for_threads(threads: int) -> int:
    ws = triton_warp_size()
    return max(1, (int(threads) + ws - 1) // ws)


@lru_cache(maxsize=32)
def stream_from_torch(stream):
    return wp.stream_from_torch(stream)


@lru_cache(maxsize=16)
def device_from_torch(device):
    return wp.device_from_torch(device)


def warp_stream(device):
    if device.type not in ("musa", "cuda"):
        return None
    return stream_from_torch(gpu_current_stream(device))


def from_torch(tensor, *, dtype=None):
    return wp.from_torch(tensor, dtype=dtype, requires_grad=False)


def _param_key(value):
    if isinstance(value, torch.Tensor):
        return (torch.Tensor, value.data_ptr(), value.shape, value.stride(), value.dtype, None)
    if isinstance(value, tuple):
        tensor, dtype = value
        return (torch.Tensor, tensor.data_ptr(), tensor.shape, tensor.stride(), tensor.dtype, dtype)
    if isinstance(value, wp.array):
        return (wp.array, value.ptr, value.shape, value.strides)
    if isinstance(value, wp.uint64):
        return (wp.uint64, value.value)
    return value


def _to_warp_arg(value):
    if isinstance(value, torch.Tensor):
        return from_torch(value)
    if isinstance(value, tuple):
        tensor, dtype = value
        return from_torch(tensor, dtype=dtype)
    return value


def _arg_device(value):
    if isinstance(value, torch.Tensor):
        return device_from_torch(value.device)
    if isinstance(value, tuple):
        return device_from_torch(value[0].device)
    return value.device


class KernelLauncher:
    """Cache Warp Launch descriptors per (kernel, stream) without pinning temporary GPU tensors."""

    def __init__(self, *, max_blocks=0):
        self.commands = {}
        self.max_blocks = max_blocks

    def launch(self, kernel, count, inputs, *, device=None):
        dev = _arg_device(inputs[0]) if device is None else device
        stream = wp.get_stream(dev)
        key = (kernel, stream)
        cached = self.commands.get(key)
        keys = [_param_key(value) for value in inputs]
        if cached is None:
            wp_inputs = [_to_warp_arg(value) for value in inputs]
            command = wp.launch(kernel, count, inputs=wp_inputs, device=dev, stream=stream,
                                record_cmd=True, max_blocks=self.max_blocks if getattr(kernel, "grid_stride", False) else 0)
        else:
            command, old_count, old_keys = cached
            if count != old_count:
                command.set_dim(count)
            for index, (value, param_key, old_key) in enumerate(zip(inputs, keys, old_keys)):
                if param_key != old_key:
                    command.set_param_at_index(index, _to_warp_arg(value))
        self.commands[key] = (command, count, keys)
        command.launch()
