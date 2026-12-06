"""vLLM custom ops around the parts of Qwen4 that torch.compile cannot trace.

These are Python loops over requests, `.tolist()` and memory-mapped files. Each op looks its module up by name in the
forward context, as vLLM's attention and Gated DeltaNet ops do, and writes into an output tensor that the caller
allocates; torch.compile traces the rest of the model.
"""

import mmap
from pathlib import Path
import warnings

import torch
from vllm.config import get_current_vllm_config
from vllm.forward_context import get_forward_context
from vllm.utils.torch_utils import direct_register_custom_op

import vllm

# The ops of ../../../../vllm-frame/qwen4/qwen4_ops.cpp, if built into the image
_OPS = Path(vllm.__file__).parent / "_C_frame_qwen4.abi3.so"
HAS_OPS: bool = _OPS.exists()
if HAS_OPS:
    torch.ops.load_library(str(_OPS))

    @torch.library.register_fake("frame_qwen4::gemv_bf16")
    def _gemv_bf16_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _module(name: str) -> torch.nn.Module:
    return get_forward_context().no_compile_layers[name]


def register_module(module: torch.nn.Module, name: str) -> None:
    """Make the module findable by the ops (vLLM's static forward context)."""
    context = get_current_vllm_config().compilation_config.static_forward_context
    if name in context:
        raise ValueError(f"Duplicate layer name: {name}")
    context[name] = module


def frame_qwen4_run(inputs: list[torch.Tensor], out: torch.Tensor, layer_name: str) -> None:
    """Calls module.run_op(*inputs, out=out) of the named module."""
    _module(layer_name).run_op(*inputs, out=out)


def _run_fake(inputs: list[torch.Tensor], out: torch.Tensor, layer_name: str) -> None:
    return None


direct_register_custom_op(op_name="frame_qwen4_run", op_func=frame_qwen4_run, mutates_args=["out"],
                          fake_impl=_run_fake)


def run(module_name: str, out: torch.Tensor, *inputs: torch.Tensor) -> torch.Tensor:
    """Run the named module's run_op as an op opaque to torch.compile; returns out."""
    torch.ops.vllm.frame_qwen4_run(list(inputs), out, module_name)
    return out


def readonly_tensor(mm: mmap.mmap) -> torch.Tensor:
    """A uint8 tensor over a read-only memory map.

    A shared mapping: a private one of a 41 GB file exceeds the commit limit. PyTorch warns that the buffer is not
    writable; the tensors are only read.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return torch.frombuffer(mm, dtype=torch.uint8)
