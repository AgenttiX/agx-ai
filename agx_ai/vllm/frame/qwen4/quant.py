"""The int8 and BF16 linear layers of Qwen4 on the CPU (with the ops of qwen4_ops.cpp).

PyTorch's BF16 matrix-vector products are slow on the Steam Frame's CPU (~5 GB/s): the 81 hyper-connections (2 x 4 MiB
of low-rank projections each) took 1.7 ms each per token, the lm_head (1 GiB) ~36 ms. convert_qwen4.py stores them in
int8 (groups of 32, as Q8_0), which matmul_i8 multiplies with SDOT (0.17 ms per hyper-connection). In int4 (KleidiAI),
they were faster but lost quality: 4 layers compared with transformers (README.md), the mean difference of the
log-probabilities grew from 0.078 to 0.196 with int4 hyper-connections and to 0.103 with an int4 lm_head; int8 0.080
and 0.086 (BF16 0.086).
"""

import json
import os
from pathlib import Path
import struct
import sys
import time

import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod

GROUP = 32
# The lm_head's candidates per row that TwoStageLMHead computes exactly (0: the whole int8 lm_head)
LM_HEAD_CANDIDATES = int(os.environ.get("FRAME_QWEN4_LM_HEAD_CANDIDATES", "64"))
DEBUG_TIMING = "FRAME_QWEN4_DEBUG_TIMING" in os.environ


def pack_int4(w: torch.Tensor) -> torch.Tensor:
    """KleidiAI's packed int4 weight (groups of 32, BF16 scales) of w [N, K] (any float dtype)."""
    n, k = w.shape[0], w.numel() // w.shape[0]
    w = w.float().reshape(n, k // GROUP, GROUP)
    scale = w.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 7
    u = (torch.round(w / scale).clamp(-8, 7).to(torch.int32).view(n, k) + 8).to(torch.uint8)
    packed = (u[:, 1::2] << 4 | u[:, ::2]).contiguous()
    return torch.ops.aten._dyn_quant_pack_4bit_weight(  # noqa: SLF001 - PyTorch's op for KleidiAI
        packed, scale.squeeze(-1).to(torch.bfloat16), None, GROUP, k, n)


class Int8Linear(nn.Module):
    """y = x W^T with W in int8 and float32 scales in groups of 32, from convert_qwen4.py.

    The parameters are `weight_q` [N, K] and `weight_s` [N, K / 32].
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__()
        self.in_features: int = in_features
        self.out_features: int = out_features
        self.weight_q: nn.Parameter = nn.Parameter(torch.empty(out_features, in_features, dtype=torch.int8),
                                                   requires_grad=False)
        self.weight_s: nn.Parameter = nn.Parameter(
            torch.empty(out_features, in_features // GROUP, dtype=torch.float32), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """float32 [..., N]."""
        y = torch.ops.frame_qwen4.matmul_i8(x, self.weight_q, self.weight_s)
        return y.view(*x.shape[:-1], self.out_features)


class FrameUnquantizedLinearMethod(UnquantizedLinearMethod):
    """vLLM's unquantized (BF16) linear method with qwen4_ops.cpp's NEON GEMV for up to 8 rows (decoding).

    oneDNN took ~100 us for the router (256 x 2048), the GEMV 2-5 times less (gemv_bf16 uses PyTorch's linear for more
    rows). It keeps the BF16 weight (vLLM's CPU method replaces it with oneDNN's packed copy).
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        pass

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        y = torch.ops.frame_qwen4.gemv_bf16(x, layer.weight)
        return y if bias is None else y + bias


def use_frame_bf16_linears(model: torch.nn.Module) -> None:
    """FrameUnquantizedLinearMethod for the model's unquantized linear layers."""
    for module in model.modules():
        # Not the Gated DeltaNet's conv1d (a "linear" layer with a 3-D weight that vLLM repacks for its convolution).
        if (isinstance(module, LinearBase) and type(module.quant_method) is UnquantizedLinearMethod
                and module.weight.ndim == 2):
            module.quant_method = FrameUnquantizedLinearMethod()


def _topk_indices(x: torch.Tensor, k: int, parts: int = 32) -> torch.Tensor:
    """The indices of the k largest values of each row of x [M, N], in no particular order.

    torch.topk over a row runs on one thread (1.7 ms for 248320 values); over `parts` slices of each row, it runs on
    all, and the slices' candidates are then merged (0.34 ms).
    """
    m, n = x.shape
    if n % parts or n // parts < k:
        return torch.topk(x, k, dim=-1).indices
    values, idx = x.view(m * parts, n // parts).topk(k, dim=-1)
    idx = (idx + (torch.arange(parts) * (n // parts)).repeat(m).unsqueeze(1)).view(m, -1)
    return idx.gather(1, values.view(m, -1).topk(k, dim=-1).indices)


class TwoStageLMHead(Int8Linear):
    """The int8 lm_head in two stages: an int4 copy for all logits, then int8 for the largest ones.

    The int4 copy (KleidiAI, groups of 32) gives all logits, then the LM_HEAD_CANDIDATES largest of each row are
    computed again from the int8 values, exactly as Int8Linear does.

    The int4 copy is made from the int8 weight after loading. With `source`, the safetensors file and name of the int8
    weight, its rows are then read from that file (`read_rows` of qwen4_ops.cpp, the page cache keeping the frequent
    ones), and the int8 weight is not kept in memory.
    """

    def __init__(self, in_features: int, out_features: int) -> None:
        super().__init__(in_features, out_features)
        self.packed: torch.Tensor | None = None
        self.fd: int = -1
        self.offset: int = 0
        self.times: list[float] = [0.0, 0.0, 0.0]
        self.calls: int = 0

    def finish_loading(self, source: tuple[Path, str] | None) -> None:
        """Packs the int4 copy (and drops the int8 weight with `source`); does nothing without candidates."""
        if LM_HEAD_CANDIDATES <= 0:
            return
        # Requantized from the int8 values (in chunks: the BF16 weight would take 1 GiB); KleidiAI's layout is per
        # block of 8 output rows, so the chunks' packed bytes concatenate.
        n, k = self.out_features, self.in_features
        self.packed = torch.cat([
            pack_int4(self.weight_q[i : i + 16384].float().view(-1, k // GROUP, GROUP)
                      * self.weight_s[i : i + 16384].unsqueeze(-1))
            for i in range(0, n, 16384)])
        if source is not None:
            path, name = source
            with path.open("rb") as f:
                header_len = struct.unpack("<Q", f.read(8))[0]
                info = json.loads(f.read(header_len))[name]
            assert info["dtype"] == "I8", info
            assert info["shape"] == [n, k], info
            self.offset = 8 + header_len + info["data_offsets"][0]
            self.fd = os.open(path, os.O_RDONLY)
            self.weight_q = nn.Parameter(torch.empty(0, k, dtype=torch.int8), requires_grad=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.packed is None:
            return super().forward(x)
        k, c = self.in_features, LM_HEAD_CANDIDATES
        t0 = time.perf_counter()
        xf = x.reshape(-1, k).float()
        logits = torch.ops.aten._dyn_quant_matmul_4bit(xf, self.packed, GROUP, k, self.out_features)  # noqa: SLF001
        t1 = time.perf_counter()
        cand = _topk_indices(logits, c)
        t2 = time.perf_counter()
        for m in range(xf.shape[0]):
            ids = cand[m]
            if self.fd >= 0:
                rows = torch.ops.frame_qwen4.read_rows(self.fd, self.offset + ids * k, k).view(torch.int8)
            else:
                rows = self.weight_q[ids]
            logits[m, ids] = torch.ops.frame_qwen4.matmul_i8(xf[m : m + 1], rows, self.weight_s[ids])[0]
        if DEBUG_TIMING:
            self._log(t0, t1, t2)
        return logits.view(*x.shape[:-1], self.out_features)

    def _log(self, t0: float, t1: float, t2: float) -> None:
        """FRAME_QWEN4_DEBUG_TIMING: the mean time of the stages, every 200 calls."""
        for i, d in enumerate((t1 - t0, t2 - t1, time.perf_counter() - t2)):
            self.times[i] += d
        self.calls += 1
        if self.calls % 200 == 0:
            int4, topk, exact = (t / self.calls * 1e3 for t in self.times)
            print(f"lm_head: {self.calls} calls; int4 {int4:.2f} ms, top-k {topk:.2f} ms, "
                  f"int8 candidates {exact:.2f} ms", file=sys.stderr)
