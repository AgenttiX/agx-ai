# SPDX-License-Identifier: Apache-2.0
"""agx-ai: the routed experts of some layers of Qwen4-35B-A3B on a Radeon VII.

The Radeon VII expert worker of agx-ai (vllm-rtx3090/rvii_experts: qwen4_rvii_worker.hip and its protocol
qwen4_rvii_protocol.h) keeps the routed experts of the layers in QWEN4_RVII_LAYERS (e.g. "0-39") in the Radeon VII's
VRAM. For those layers, the RTX 3090 computes the router, writes the routing and x into the worker's shared memory
(/dev/shm/qwen4-rvii, host-registered, so the GPU writes it directly), publishes the request's seq, and polls the
response's seq in a kernel before it reads y. All of it is GPU work, so it is captured in the decode CUDA graphs (the
seq comes from a counter in GPU memory). The shared expert runs meanwhile on its own stream.

The layers' experts are loaded as usual, and their weights on the RTX 3090 are released at the first forward pass
(the startup's profiling run, before the KV cache is allocated), so their VRAM goes to the KV cache.

A decode request (up to MAXT tokens, no microbatch) takes two launches on the RTX 3090: _route_commit computes the
router GEMV in split-K slices (as ops/moe_route.py), writes x into the request from all its programs and, in the last
one, the softmax top-k ids and weights, T and layer, and after a system-scope fence the seq; _wait_copy polls the
response's seq (one program) and copies y. They replace vLLM's router (GEMM, split-K reduction, top-k), the copy of x,
two memcpy nodes of the CUDA graph for the ids and weights (~10 us each with their gaps), _commit, _poll and _copy:
~45 instead of ~25 us per layer before the wait, generation +10 % with 29 layers on the Radeon VII. It is set up at
each layer's first eager call and checked there against vLLM's router (QWEN4_RVII_FUSED=0 turns it off). With
QWEN4_RVII_CHECK=N, they are kept, and the first N results of each layer are compared with vLLM's own (eager calls
only). max-num-batched-tokens must not exceed the worker's Q4R_PF_MAXT (with dual batch overlap: each microbatch).

With dual batch overlap (enable-dbo, dbo-schedule offload-overlap), vLLM splits a prefill chunk into two
microbatches, each in its own thread and prefill slot of the worker: after committing a request, a microbatch yields
to the other (dbo_yield), which computes its attention while the Radeon VII computes the first one's experts. All of
it stays on one CUDA stream; only the CPU-side order of the kernels changes. Both microbatches yield at every layer of
the Radeon VII, also with no tokens, as the threads hand off to each other in turn.
"""

import mmap
import os
import re
import struct
import time
from typing import Any

import torch
import triton
import triton.language as tl
from vllm.logger import init_logger
from vllm.utils.torch_utils import direct_register_custom_op, get_accelerator_view_from_cpu_tensor
from vllm.v1.worker.ubatching import dbo_current_ubatch_id, dbo_enabled, dbo_yield

logger: Any = init_logger(__name__)

SHM = "/dev/shm/qwen4-rvii"
MAGIC = 0x4949565234345751
VERSION = 2
PF_SLOTS = 2
L: int = 40
E: int = 256
H: int = 2048
INTER: int = 512
TOPK: int = 8
MAXT: int = 8
# Offsets of qwen4_rvii_protocol.h
MAP = 4096
REQ = 65536
REQ_IDS = REQ + 64
REQ_W = REQ_IDS + 4 * MAXT * TOPK
REQ_X = REQ + 4096
RESP = REQ_X + 4 * MAXT * H
RESP_Y = RESP + 64
PF = RESP_Y + 4 * MAXT * H + 4096
# The decode request's slot of want/bad (the prefill slots s are 1 + s)
DECODE = 0
# ~1 us per poll of the host memory: ~5 s before a request counts as lost.
MAX_SPIN = 5_000_000


def parse_layers(spec: str) -> set[int]:
    """Parse a list of layers: '0-3,8' -> {0, 1, 2, 3, 8}."""
    out: set[int] = set()
    for part in spec.split(","):
        if part.strip():
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
    return out


LAYERS: set[int] = parse_layers(os.environ.get("QWEN4_RVII_LAYERS", ""))
CHECK: int = int(os.environ.get("QWEN4_RVII_CHECK", "0"))
# Decode requests (up to MAXT tokens, no microbatch) in two launches: _route_commit (the router, its top-k and the
# request) and _wait_copy (the response). QWEN4_RVII_FUSED=0: vLLM's router and the separate copies and kernels.
FUSED: bool = os.environ.get("QWEN4_RVII_FUSED", "1") != "0"
# _route_commit's split-K of the router GEMV (E / RC_BLOCK_E x RC_SPLIT programs)
RC_SPLIT: int = 8
RC_BLOCK_E: int = 32
RC_BLOCK_K: int = 256
_LAYER_RE = re.compile(r"(?<![a-z_])model\.layers\.(\d+)\.mlp$")


def layer_of(prefix: str) -> int | None:
    """The index of a decoder layer's MoE block from its prefix if the Radeon VII computes its experts.

    None for the other layers and for those of the MTP drafter.
    """
    m = _LAYER_RE.search(prefix)
    if m is None or "mtp" in prefix:
        return None
    layer = int(m.group(1))
    return layer if layer in LAYERS else None


@triton.jit
def _commit(hdr_ptr, seq_ptr, ctr_ptr, want_ptr, T, layer):
    # The request's T and layer, then seq = ++counter after a system-scope fence (so that the worker sees the copies of
    # the earlier kernels and T and layer first). Plain stores: atomics to host memory would need PCIe AtomicOps. want
    # (GPU memory, one per slot) = the seq that the slot's poll waits for, as the other microbatch's commit may come
    # before this poll.
    i = tl.arange(0, 2)
    tl.store(hdr_ptr + i, tl.where(i == 0, T, layer))
    seq = tl.load(ctr_ptr + i * 0) + 1
    tl.store(ctr_ptr + i, seq, mask=i == 0)
    tl.store(want_ptr + i, seq, mask=i == 0)
    seq = tl.inline_asm_elementwise(
        "fence.sc.sys; mov.b64 $0, $1;", "=l,l", [seq], dtype=tl.int64, is_pure=False, pack=1
    )
    tl.store(seq_ptr + i, seq, mask=i == 0)


@triton.jit
def _poll(resp_ptr, want_ptr, bad_ptr, err_ptr, MAX: tl.constexpr):
    # Polls the response's seq (in host memory, volatile loads at the system scope). bad (GPU memory) = whether the
    # request got no response in time, which also sets err (host memory, read by Python).
    seq = tl.load(want_ptr)
    cur = tl.load(resp_ptr, volatile=True)
    spins = 0
    while (cur != seq) & (spins < MAX):
        spins += 1
        cur = tl.load(resp_ptr, volatile=True)
    tl.store(bad_ptr, (cur != seq).to(tl.int32))
    if cur != seq:
        tl.store(err_ptr, 1)


@triton.jit
def _copy(y_ptr, out_ptr, bad_ptr, N, BLOCK: tl.constexpr):
    # y from host memory; .cv: no line that the GPU's caches may hold from an earlier response. (Volatile loads and
    # polling in every program, as first written, took 6.7 instead of 0.19 ms for 1152 tokens.) Zeros if bad.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    y = tl.load(y_ptr + offs, mask=m, other=0.0, cache_modifier=".cv")
    y = tl.where(tl.load(bad_ptr) == 0, y, 0.0)
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=m)


@triton.jit
def _route_commit(
    x_ptr, gw_ptr, part_ptr, count_ptr, hx_ptr, hids_ptr, hw_ptr, hdr_ptr, seq_ptr, ctr_ptr, want_ptr,
    M, stride_x, layer,
    E: tl.constexpr, K: tl.constexpr, TOPK: tl.constexpr, SPLIT: tl.constexpr, BLOCK_E: tl.constexpr,
    BLOCK_K: tl.constexpr, RENORM: tl.constexpr, ROUND_LOGITS: tl.constexpr, MP: tl.constexpr, MAXT: tl.constexpr,
):
    # A decode request in one launch (the router of ops/moe_route.py without moe_align_block_size): each program
    # computes a slice of the router GEMV (FP32 partials) and writes its slice of x (FP32) into the request; the last
    # one (an atomic counter, reset for the next call) adds the partials in a fixed order, rounds the logits to the
    # router's output dtype if asked, and writes the softmax top-k (ties to the lower expert index, renormalized) as
    # the request's ids and weights, then T and layer, and after a system-scope fence the seq (as _commit).
    K_PER_SPLIT: tl.constexpr = K // SPLIT
    pid_e = tl.program_id(0)
    split = tl.program_id(1)
    rows = tl.arange(0, 16)  # tl.dot needs 16 rows
    rmask = rows[:, None] < M
    cols = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
    kk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((16, BLOCK_E), tl.float32)
    for kb in tl.range(0, K_PER_SPLIT // BLOCK_K, num_stages=2):
        k = split * K_PER_SPLIT + kb * BLOCK_K + kk
        w = tl.load(gw_ptr + cols[:, None] * K + k[None, :])
        x = tl.load(x_ptr + rows[:, None] * stride_x + k[None, :], rmask, other=0.0)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(part_ptr + (split * 16 + rows[:, None]) * E + cols[None, :], acc, rmask)
    # This program's slice of x: K / (number of programs) columns of every row.
    NPROG: tl.constexpr = (E // BLOCK_E) * SPLIT
    XC: tl.constexpr = K // NPROG
    xc = (split * (E // BLOCK_E) + pid_e) * XC + tl.arange(0, XC)
    xv = tl.load(x_ptr + rows[:, None] * stride_x + xc[None, :], rmask, other=0.0)
    tl.store(hx_ptr + rows[:, None] * K + xc[None, :], xv.to(tl.float32), rmask)
    # No fence here: the last program acquires the others' writes through the counter, and its fence.sc.sys before
    # the seq orders them before the seq too (cumulativity), as for the copies of earlier kernels before _commit.
    done = tl.atomic_add(count_ptr, 1, sem="acq_rel")
    if done == NPROG - 1:
        r = tl.arange(0, MP)
        tmask = r[:, None] < M
        e = tl.arange(0, E)
        logits = tl.zeros((MP, E), tl.float32)
        for i in tl.static_range(SPLIT):
            logits += tl.load(part_ptr + (i * 16 + r[:, None]) * E + e[None, :], tmask, other=0.0,
                              cache_modifier=".cg")
        if ROUND_LOGITS:
            logits = logits.to(gw_ptr.dtype.element_ty).to(tl.float32)
        mx = tl.max(logits, axis=1)
        p = tl.exp(logits - mx[:, None])
        p = p / tl.sum(p, axis=1)[:, None]
        kc = tl.arange(0, TOPK)
        tw = tl.zeros((MP, TOPK), tl.float32)
        tid = tl.zeros((MP, TOPK), tl.int32)
        for j in tl.static_range(TOPK):
            best = tl.max(p, axis=1)
            idx = tl.min(tl.where(p == best[:, None], e[None, :], E), axis=1)
            tw = tl.where(kc[None, :] == j, best[:, None], tw)
            tid = tl.where(kc[None, :] == j, idx[:, None], tid)
            p = tl.where(e[None, :] == idx[:, None], -1.0, p)
        if RENORM:
            tw = tw / tl.sum(tw, axis=1)[:, None]
        tl.store(hw_ptr + r[:, None] * TOPK + kc[None, :], tw, tmask)
        tl.store(hids_ptr + r[:, None] * TOPK + kc[None, :], tid, tmask)
        i2 = tl.arange(0, 2)
        tl.store(hdr_ptr + i2, tl.where(i2 == 0, M, layer))
        seq = tl.load(ctr_ptr + i2 * 0) + 1
        tl.store(ctr_ptr + i2, seq, mask=i2 == 0)
        tl.store(want_ptr + i2, seq, mask=i2 == 0)
        seq = tl.inline_asm_elementwise(
            "fence.sc.sys; mov.b64 $0, $1;", "=l,l", [seq], dtype=tl.int64, is_pure=False, pack=1
        )
        tl.store(seq_ptr + i2, seq, mask=i2 == 0)
        tl.atomic_xchg(count_ptr, 0)


@triton.jit
def _wait_copy(resp_ptr, want_ptr, got_ptr, bad_ptr, err_ptr, y_ptr, out_ptr, N, MAX: tl.constexpr,
               BLOCK: tl.constexpr):
    # _poll and _copy of a decode response in one launch of a few programs: program 0 polls the response's seq in
    # host memory (one poller, as more of them slow down the RTX 3090's other kernels) and publishes it in got (GPU
    # memory), on which the others spin; each then copies its part of y.
    seq = tl.load(want_ptr)
    if tl.program_id(0) == 0:
        cur = tl.load(resp_ptr, volatile=True)
        spins = 0
        while (cur != seq) & (spins < MAX):
            spins += 1
            cur = tl.load(resp_ptr, volatile=True)
        tl.store(bad_ptr, (cur != seq).to(tl.int32))
        if cur != seq:
            tl.store(err_ptr, 1)
        tl.atomic_xchg(got_ptr, seq, sem="release")
    else:
        cur = tl.atomic_add(got_ptr, 0, sem="acquire")
        while cur != seq:
            cur = tl.atomic_add(got_ptr, 0, sem="acquire")
    ok = tl.load(bad_ptr, volatile=True) == 0
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = (offs < N) & ok
    y = tl.load(y_ptr + offs, mask=m, other=0.0, cache_modifier=".cv")
    tl.store(out_ptr + offs, y.to(out_ptr.dtype.element_ty), mask=offs < N)


class Client:
    """The RTX 3090's side of the protocol: the worker's segment mapped into this process and the GPU."""

    def __init__(self) -> None:
        deadline = time.monotonic() + float(os.environ.get("QWEN4_RVII_WAIT_S", "600"))
        while True:
            hdr = self._header()
            if hdr is not None and hdr[2] == 1:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"qwen4_rvii: the Radeon VII expert worker is not ready ({SHM}: {hdr})")
            logger.info("qwen4_rvii: waiting for the Radeon VII expert worker (%s)", SHM)
            time.sleep(5)
        magic, version, _, l_, e_, h_, i_, topk, maxt, pf_maxt = hdr
        if (magic, version, l_, e_, h_, i_, topk, maxt) != (MAGIC, VERSION, L, E, H, INTER, TOPK, MAXT):
            raise RuntimeError(f"qwen4_rvii: unexpected worker segment {hdr}")
        self.pf_maxt: int = pf_maxt
        pf_ids = PF + 4096
        pf_w = pf_ids + 4 * pf_maxt * TOPK
        pf_x = pf_w + 4 * pf_maxt * TOPK
        pf_resp = pf_x + 2 * pf_maxt * H
        pf_y = pf_resp + 4096
        # The prefill slots (qwen4_rvii_protocol.h): slot s at slot_bytes * s from slot 0
        slot_bytes = (pf_y + 2 * pf_maxt * H - PF + 4095) // 4096 * 4096
        size = PF + PF_SLOTS * slot_bytes
        fd = os.open(SHM, os.O_RDWR)
        try:
            # The worker keeps the segment (it does not unlink it), so this mapping stays valid across its restarts.
            self.mm: mmap.mmap = mmap.mmap(fd, size)
        finally:
            os.close(fd)
        layer_map = torch.frombuffer(self.mm, dtype=torch.int16, count=L * E, offset=MAP).view(L, E)
        missing = sorted(x for x in LAYERS if bool((layer_map[x] < 0).any()))
        if missing:
            raise RuntimeError(f"qwen4_rvii: the worker does not hold all experts of layers {missing}")
        host = torch.frombuffer(self.mm, dtype=torch.uint8)
        cudart = torch.cuda.cudart()
        if cudart.cudaHostRegister(host.data_ptr(), size, 0) != cudart.cudaError.success:
            raise RuntimeError("qwen4_rvii: cudaHostRegister of the worker's segment failed")
        self._host: torch.Tensor = host
        dev = get_accelerator_view_from_cpu_tensor(host)

        def view(off: int, n: int, dtype: torch.dtype) -> torch.Tensor:
            return dev[off : off + n * dtype.itemsize].view(dtype)

        self.req_hdr: torch.Tensor = view(REQ + 8, 2, torch.int32)
        self.req_seq: torch.Tensor = view(REQ, 1, torch.int64)
        self.req_ids: torch.Tensor = view(REQ_IDS, MAXT * TOPK, torch.int32).view(MAXT, TOPK)
        self.req_w: torch.Tensor = view(REQ_W, MAXT * TOPK, torch.float32).view(MAXT, TOPK)
        self.req_x: torch.Tensor = view(REQ_X, MAXT * H, torch.float32).view(MAXT, H)
        self.resp_seq: torch.Tensor = view(RESP, 1, torch.int64)
        self.resp_y: torch.Tensor = view(RESP_Y, MAXT * H, torch.float32)
        self.pf: list[tuple[torch.Tensor, ...]] = []
        for s in range(PF_SLOTS):
            o = s * slot_bytes
            self.pf.append(
                (
                    view(o + PF + 8, 2, torch.int32),
                    view(o + PF, 1, torch.int64),
                    view(o + pf_ids, pf_maxt * TOPK, torch.int32).view(pf_maxt, TOPK),
                    view(o + pf_w, pf_maxt * TOPK, torch.float32).view(pf_maxt, TOPK),
                    view(o + pf_x, pf_maxt * H, torch.bfloat16).view(pf_maxt, H),
                    view(o + pf_resp, 1, torch.int64),
                    view(o + pf_y, pf_maxt * H, torch.bfloat16),
                )
            )
        # The seq counter (GPU) continues from the segment's last request, so that no old response matches.
        last = max(
            [struct.unpack_from("<q", self.mm, REQ)[0]]
            + [struct.unpack_from("<q", self.mm, PF + s * slot_bytes)[0] for s in range(PF_SLOTS)]
        )
        self.ctr: torch.Tensor = torch.tensor([last], dtype=torch.int64, device="cuda")
        # The seq that each slot's poll waits for, and whether its request got no response (decode, then prefill)
        self.want: torch.Tensor = torch.zeros(1 + PF_SLOTS, dtype=torch.int64, device="cuda")
        # Lost requests (pinned host memory, readable without a synchronization)
        self.err_host: torch.Tensor = torch.zeros(1, dtype=torch.int32, pin_memory=True)
        self.err: torch.Tensor = get_accelerator_view_from_cpu_tensor(self.err_host)
        self.bad: torch.Tensor = torch.zeros(1 + PF_SLOTS, dtype=torch.int32, device="cuda")
        self.checked: dict[int, int] = {}
        # _route_commit's partials and arrival counter
        self.rc_part: torch.Tensor = torch.zeros((RC_SPLIT, 16, E), dtype=torch.float32, device="cuda")
        self.rc_count: torch.Tensor = torch.zeros(1, dtype=torch.int32, device="cuda")
        # _wait_copy: the last decode seq that its poller saw
        self.got: torch.Tensor = torch.zeros(1, dtype=torch.int64, device="cuda")
        logger.info(
            "qwen4_rvii: the Radeon VII computes the experts of layers %s (prefill up to %d tokens)",
            sorted(LAYERS),
            pf_maxt,
        )

    @staticmethod
    def _header() -> tuple[int, ...] | None:
        try:
            with open(SHM, "rb") as f:  # noqa: PTH123
                b = f.read(44)
        except OSError:
            return None
        return struct.unpack("<Q9I", b) if len(b) == 44 else None

    def commit(self, layer: int, x: torch.Tensor, ids: torch.Tensor, w: torch.Tensor, ubatch: int | None) -> int:
        """Sends the request; returns its slot of want/bad. ubatch: the microbatch (its prefill slot), or None."""
        T = x.shape[0]
        if T <= MAXT and ubatch is None:
            self.req_x[:T].copy_(x)
            self.req_ids[:T].copy_(ids)
            self.req_w[:T].copy_(w)
            _commit[(1,)](self.req_hdr, self.req_seq, self.ctr, self.want[DECODE:], T, layer)
            return DECODE
        s = ubatch or 0
        hdr, seq, pids, pw, px = self.pf[s][:5]
        px[:T].copy_(x)
        pids[:T].copy_(ids)
        pw[:T].copy_(w)
        _commit[(1,)](hdr, seq, self.ctr, self.want[1 + s :], T, layer)
        return 1 + s

    def route_commit(self, layer: int, x: torch.Tensor, gate_weight: torch.Tensor, renorm: bool,
                     round_logits: bool) -> None:
        """A decode request (T <= MAXT, no microbatch) with the routing computed here, in one launch."""
        T = x.shape[0]
        _route_commit[(E // RC_BLOCK_E, RC_SPLIT)](
            x, gate_weight, self.rc_part, self.rc_count, self.req_x, self.req_ids, self.req_w, self.req_hdr,
            self.req_seq, self.ctr, self.want[DECODE:], T, x.stride(0), layer,
            E=E, K=H, TOPK=TOPK, SPLIT=RC_SPLIT, BLOCK_E=RC_BLOCK_E, BLOCK_K=RC_BLOCK_K, RENORM=renorm,
            ROUND_LOGITS=round_logits, MP=triton.next_power_of_2(T), MAXT=MAXT, num_warps=8,
        )

    def wait_decode(self, T: int, out: torch.Tensor) -> torch.Tensor:
        """Waits for the decode response and copies its y into out, in one launch."""
        n = T * H
        block = 1024
        _wait_copy[(triton.cdiv(n, block),)](
            self.resp_seq, self.want[DECODE:], self.got, self.bad[DECODE:], self.err, self.resp_y, out, n, MAX=MAX_SPIN,
            BLOCK=block,
        )
        return out

    def wait(self, slot: int, T: int, out: torch.Tensor) -> torch.Tensor:
        """Waits for the response of the request in slot and copies its y into out."""
        if slot == DECODE:
            resp, y = self.resp_seq, self.resp_y
        else:
            resp, y = self.pf[slot - 1][5:]
        n = T * H
        block = 1024
        _poll[(1,)](resp, self.want[slot:], self.bad[slot:], self.err, MAX=MAX_SPIN)
        _copy[(triton.cdiv(n, block),)](y, out, self.bad[slot:], n, BLOCK=block)
        return out


_client: Client | None = None
_blocks: dict[str, Any] = {}


def _release_weights() -> None:
    """Frees the RTX 3090's copies of the routed experts of the registered blocks (not the router's gate)."""
    keep = set()
    for block in _blocks.values():
        for name in ("gate", "shared_expert", "shared_expert_gate"):
            for owner in (block, block.experts):
                m = getattr(owner, name, None)
                if isinstance(m, torch.nn.Module):
                    keep.update(id(t) for t in m.parameters())
                    keep.update(id(t) for t in m.buffers())
    before = torch.cuda.memory_allocated()
    n = 0
    for block in _blocks.values():
        tensors = list(block.experts.parameters()) + list(block.experts.buffers())
        for t in tensors:
            if id(t) in keep or not t.is_cuda or t.numel() == 0:
                continue
            # The storage itself, as the quantization method may keep other references to the tensors.
            t.data.untyped_storage().resize_(0)
            n += 1
    torch.cuda.empty_cache()
    logger.info(
        "qwen4_rvii: released %d tensors of the experts on the GPU (%.2f GiB)",
        n,
        (before - torch.cuda.memory_allocated()) / 2**30,
    )


def register(name: str, block: Any) -> None:
    """Registers a MoE block whose experts the Radeon VII computes (see layer_of)."""
    _blocks[name] = block


def _moe(x: torch.Tensor, name: str) -> torch.Tensor:
    global _client  # noqa: PLW0603 (created at the first request, when the worker is needed)
    block = _blocks[name]
    runner = block.experts
    if _client is None:
        _client = Client()
        if not CHECK:
            _release_weights()
    if _client.err_host[0].item() and not torch.cuda.is_current_stream_capturing():
        raise RuntimeError("qwen4_rvii: the Radeon VII expert worker did not answer (is it running?)")
    T = x.shape[0]
    if _client.pf_maxt < T:
        raise ValueError(f"qwen4_rvii: {T} tokens, more than the worker's Q4R_PF_MAXT ({_client.pf_maxt})")
    # Microbatches (dual batch overlap): each in its own prefill slot, yielding to the other while the worker computes.
    ubatch = dbo_current_ubatch_id() if dbo_enabled() else None
    if T == 0:
        if ubatch is not None:
            dbo_yield()
        return torch.zeros_like(x)
    fused = _fused_route(_client, block, runner, x) if ubatch is None and T <= MAXT else None
    if fused is not None:
        _client.route_commit(block.rvii_layer, x, *fused)
        y = _client.wait_decode(T, torch.empty_like(x))
    else:
        logits, _ = runner.gate(x)
        w, ids = runner.router.select_experts(hidden_states=x, router_logits=logits)
        slot = _client.commit(block.rvii_layer, x, ids, w, ubatch)
        if ubatch is not None:
            dbo_yield()
        y = _client.wait(slot, T, torch.empty_like(x))
    if CHECK and not torch.cuda.is_current_stream_capturing():
        n = _client.checked.get(block.rvii_layer, 0)
        if n < CHECK:
            _client.checked[block.rvii_layer] = n + 1
            ref = runner(hidden_states=x, router_logits=x)
            err = ((y.float() - ref.float()).abs().max() / ref.float().abs().max().clamp_min(1e-30)).item()
            logger.info("qwen4_rvii: layer %d, %d tokens: max |y - ref| / max |ref| = %.2e", block.rvii_layer, T, err)
    return y


# Per layer: (gate weight, renormalize, round the logits) of the fused decode path, or None if it does not apply.
_fused: dict[int, tuple[torch.Tensor, bool, bool] | None] = {}


def _fused_route(client: Client, block: Any, runner: Any, x: torch.Tensor) -> tuple[torch.Tensor, bool, bool] | None:
    """The arguments of route_commit for the layer, set up and checked at its first (eager) call."""
    layer = block.rvii_layer
    if layer in _fused:
        return _fused[layer]
    if not FUSED or torch.cuda.is_current_stream_capturing() or x.stride(1) != 1:
        return None
    router = runner.router
    weight = getattr(getattr(runner, "gate", None), "weight", None)
    reasons = []
    if type(router).__name__ != "FusedTopKRouter" or getattr(router, "scoring_func", None) != "softmax":
        reasons.append(f"router {type(router).__name__} {getattr(router, 'scoring_func', None)}")
    if getattr(router, "top_k", None) != TOPK:
        reasons.append("top_k")
    if getattr(runner, "routed_scaling_factor", 1.0) != 1.0:
        reasons.append("routed scaling")
    if weight is None or weight.dtype not in (torch.bfloat16, torch.float16) or tuple(weight.shape) != (E, H):
        reasons.append("gate weight")
    if reasons or weight is None:
        logger.info_once("qwen4_rvii: the fused decode routing is not used (%s)", ", ".join(reasons))
        _fused[layer] = None
        return None
    weight = weight.contiguous()
    # Checked on random hidden states (the warmup may feed zeros) against the runner's router: the same experts for
    # most tokens (near-ties of the 8th and 9th expert may fall either way with another summation order) and the same
    # weights where the experts are the same; the request is read back from the shared memory.
    gen = torch.Generator(device=x.device).manual_seed(0)
    xt = torch.randn((MAXT, H), generator=gen, device=x.device, dtype=torch.float32).to(x.dtype)
    logits, _ = runner.gate(xt)
    round_logits = logits.dtype != torch.float32
    ref_w, ref_ids = router.select_experts(hidden_states=xt, router_logits=logits)
    args = (weight, bool(router.renormalize), round_logits)
    client.route_commit(layer, xt, *args)
    y = client.wait_decode(MAXT, torch.empty_like(xt))  # the worker's answer to the check's request
    torch.cuda.synchronize()
    ids, w = client.req_ids.clone(), client.req_w.clone()
    same = (ids.sort(dim=1).values == ref_ids.to(torch.int32).sort(dim=1).values).all(dim=1)
    diff = (w.sort(dim=1).values - ref_w.float().sort(dim=1).values)[same].abs()
    werr = diff.max().item() if bool(same.any()) else 1.0
    xerr = (client.req_x - xt.float()).abs().max().item()
    ok = int(same.sum()) >= MAXT - 2 and werr < 1e-2 and xerr == 0.0 and bool(client.bad[DECODE] == 0)
    logger.info("qwen4_rvii: fused decode routing of layer %d: same experts for %d of %d tokens, weights %.1e, x %.1e, "
                "%s", layer, int(same.sum()), MAXT, werr, xerr, "used" if ok else "NOT used")
    del y
    _fused[layer] = args if ok else None
    return _fused[layer]


def _moe_fake(x: torch.Tensor, name: str) -> torch.Tensor:
    return torch.empty_like(x)


direct_register_custom_op(op_name="qwen4_rvii_moe", op_func=_moe, fake_impl=_moe_fake)
