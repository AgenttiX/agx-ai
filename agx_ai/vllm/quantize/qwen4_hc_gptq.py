#!/usr/bin/env python3
r"""Calibrated (GPTQ) int4 hyper-connections for the Qwen4-35B-A3B checkpoint of ../convert_qwen4_gptq_dp4a.py.

The converter quantizes the hyper-connection projections (BF16 in the GPTQ checkpoint) to int4 with group size 32 by
rounding each weight to the nearest value. This script chooses the same integers and scales with GPTQ instead: the
rounding error of a column is compensated in the later columns, weighted by the correlations of the projection's real
inputs. The format, size and speed stay the same, so only the bytes of these tensors in the checkpoint change.

The commands, in order. ``fetch``, ``client`` and ``score`` run with network access or next to the server, the others
in the vLLM image with this repository at /work (PYTHONPATH=/work):

1. ``fetch OUT.safetensors``: only the BF16 projections (0.68 GB) of the GPTQ checkpoint, with HTTP range requests.
2. A server with the hook: a copy of vLLM's models/qwen4_exp/nvidia/model.py with the lines of ``HOOK`` at its end,
   mounted over the original, this repository at /work, and a directory for control file and recordings at /hc.
3. ``client record --url URL --control DIR --texts FILE...``: prompts of one prefill chunk each, whose inputs of the
   down projections go to DIR/record (16 KiB per token and module: 29 GB for 5 chunks of 4352 tokens).
4. ``quantize BF16.safetensors DIR/record OUT.safetensors``: GPTQ of the 81 modules, one at a time.
5. ``client eval ... --variants NAME[=WEIGHTS.safetensors]...``: the final hidden states of other prompts, with the
   checkpoint's own projections or with those of a file (BF16 or int4, computed in FP16), and ``score`` for the
   next-token loss of each variant and its KL divergence from the first.
6. ``apply CHECKPOINT OUT.safetensors --backup OLD.safetensors``: swaps the tensors in place, and with OLD back again.
"""

import argparse
from collections.abc import Callable, Iterator
import contextlib
import json
import math
import os
from pathlib import Path
import re
import struct
import time
from typing import Any
import urllib.request

import torch  # pyrefly: ignore[missing-import]

REPO: str = "processreap/Qwen4-35B-A3B-W4A16"
PREFIX: str = "model.language_model."
NAMES: re.Pattern[str] = re.compile(
    r"^model\.language_model\.(layers\.\d+\.(attn|mlp)_hyper_connection|hyper_connection_mixer)\."
    r"(input_mix_weight_down|input_mix_weight_up|block_inject_weight)\.weight$"
)
GROUP: int = 32
HC_COUNT: int = 4
CONTROL: Path = Path("/hc")
HOOK: str = """
import sys as _sys
_sys.path.insert(0, "/work")
from agx_ai.vllm.quantize.qwen4_hc_gptq import install_hook
install_hook(Qwen4ExpDecoderLayer, Qwen4ExpModel, GatedResidual)
"""


def module_name(key: str) -> str:
    """The name in the checkpoint of a module key: "07.attn" and "07.mlp" of layer 7, or "mixer"."""
    if key == "mixer":
        return PREFIX + "hyper_connection_mixer."
    layer, kind = key.split(".")
    return f"{PREFIX}layers.{int(layer)}.{kind}_hyper_connection."


# ---- Checkpoint files


def read_header(path: Path) -> tuple[dict[str, Any], int]:
    """The header of a safetensors file and the offset of its data."""
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return json.loads(f.read(n)), 8 + n


def fetch(out: Path) -> None:
    """Download only the BF16 hyper-connection projections of REPO."""

    def get(name: str, first: int | None = None, last: int | None = None) -> bytes:
        headers = {"User-Agent": "safetensors-range-reader"}
        if first is not None:
            headers["Range"] = f"bytes={first}-{last}"
        url = f"https://huggingface.co/{REPO}/resolve/main/{name}"
        for attempt in range(5):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as r:
                    return r.read()
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(3)
        raise AssertionError

    weight_map = json.loads(get("model.safetensors.index.json"))["weight_map"]
    names = sorted(k for k in weight_map if NAMES.search(k))
    header: dict[str, Any] = {}
    plan: list[tuple[str, int, int]] = []
    size = 0
    for shard in sorted({weight_map[k] for k in names}):
        n = struct.unpack("<Q", get(shard, 0, 7))[0]
        tensors = json.loads(get(shard, 8, 8 + n - 1))
        for k in (k for k in names if weight_map[k] == shard):
            a, b = tensors[k]["data_offsets"]
            header[k] = {**tensors[k], "data_offsets": [size, size + b - a]}
            size += b - a
            plan.append((shard, 8 + n + a, 8 + n + b - 1))
    head = json.dumps(header).encode()
    head += b" " * (-len(head) % 8)
    with out.open("wb") as f:
        f.write(struct.pack("<Q", len(head)) + head)
        for part in plan:
            f.write(get(*part))
    print(f"{len(names)} tensors, {size / 1e6:.0f} MB")


def apply(checkpoint: Path, new: Path, backup: Path | None) -> int:
    """Overwrite the tensors of the file `new` in the checkpoint's shards (same dtypes and shapes), after a backup."""
    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    header, base = read_header(new)
    header.pop("__metadata__", None)
    headers = {shard: read_header(checkpoint / shard) for shard in {weight_map[k] for k in header}}
    old: list[tuple[str, dict[str, Any], int]] = []
    for name, info in header.items():
        shard = weight_map[name]
        target, data = headers[shard]
        if any(target[name][k] != info[k] for k in ("dtype", "shape")):
            raise ValueError(f"{name}: {target[name]} in the checkpoint, {info} in {new}")
        old.append((name, target[name], data))
    if backup is not None:
        if backup.exists():
            raise FileExistsError(backup)
        parts, saved, size = [], {}, 0
        for name, info, data in old:
            a, b = info["data_offsets"]
            with (checkpoint / weight_map[name]).open("rb") as f:
                f.seek(data + a)
                parts.append(f.read(b - a))
            saved[name] = {**info, "data_offsets": [size, size + b - a]}
            size += b - a
        head = json.dumps(saved).encode()
        head += b" " * (-len(head) % 8)
        backup.write_bytes(struct.pack("<Q", len(head)) + head + b"".join(parts))
    with new.open("rb") as source:
        for name, info, data in old:
            a, b = header[name]["data_offsets"]
            source.seek(base + a)
            with (checkpoint / weight_map[name]).open("r+b") as f:
                f.seek(data + info["data_offsets"][0])
                f.write(source.read(b - a))
    return len(old)


# ---- Quantization


def dequantize(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """The FP32 weights of int4 values [rows, columns] and scales [rows, columns / 32]."""
    return q.float() * s.float().repeat_interleave(GROUP, dim=1)


def gptq(
    w: torch.Tensor, hessian: torch.Tensor, damp: float = 0.01, block: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    """The int4 values and FP16 scales of w [rows, columns], given the mean of x x^T of its inputs.

    GPTQ in the order of the columns, whose 32-value groups the kernels need. The scale of a group is the one of the
    least squared error (quant_sym) of its weights with the errors of the columns before it added.
    """
    from agx_ai.vllm.repack.gemma4_qat import quant_sym  # noqa: PLC0415 - needs the vLLM image

    n = w.shape[1]
    h = hessian.clone()
    diagonal = h.diagonal()
    diagonal += (diagonal == 0).float() + damp * diagonal.mean()
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(h))
    del h, diagonal
    u = torch.linalg.cholesky(inverse, upper=True)
    del inverse
    w = w.float().clone()
    q = torch.zeros_like(w, dtype=torch.int8)
    s = torch.zeros(w.shape[0], n // GROUP, dtype=torch.float16, device=w.device)
    for a in range(0, n, block):
        b = min(a + block, n)
        errors = torch.zeros(w.shape[0], b - a, device=w.device)
        for j in range(a, b):
            if j % GROUP == 0:
                s[:, j // GROUP] = quant_sym(w[:, j : j + GROUP], 4, "mse")[1][:, 0]
            scale = s[:, j // GROUP].float()
            value = torch.clamp(torch.round(w[:, j] / scale), -8, 7)
            q[:, j] = value.to(torch.int8)
            errors[:, j - a] = (w[:, j] - value * scale) / u[j, j]
            w[:, j + 1 : b] -= errors[:, j - a, None] * u[j, j + 1 : b]
        w[:, b:] -= errors @ u[a:b, b:]
    return q, s


def batches(x: torch.Tensor, rows: int = 4096, device: str = "cpu") -> Iterator[torch.Tensor]:
    """The FP32 rows of x in batches on the device."""
    for i in range(0, x.shape[0], rows):
        yield x[i : i + rows].to(device).float()


def second_moment(parts: Iterator[torch.Tensor]) -> torch.Tensor:
    """The mean of x x^T over the rows of the batches."""
    total, rows = None, 0
    for x in parts:
        total = x.T @ x if total is None else total.add_(x.T @ x)
        rows += x.shape[0]
    assert total is not None
    return total.div_(rows)


def quantize(source: Path, records: Path, out: Path, device: str = "cpu") -> None:
    """GPTQ of every projection with recordings, written as the checkpoint's pack-quantized tensors.

    Each module is saved in the directory OUT.parts first, so that an interrupted run continues where it was.
    """
    import numpy as np  # noqa: PLC0415
    from safetensors import safe_open  # noqa: PLC0415  # pyrefly: ignore[missing-import]
    from safetensors.torch import load_file, save_file  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    from agx_ai.vllm.repack.gemma4_qat import packed, quant_sym  # noqa: PLC0415 - needs the vLLM image

    silu = torch.nn.functional.silu
    parts = out.with_name(out.name + ".parts")
    parts.mkdir(exist_ok=True)
    paths = sorted(records.glob("*.bin"))
    with safe_open(str(source), framework="pt") as f:
        available = set(f.keys())
        missing = [p.stem for p in paths if module_name(p.stem) + "input_mix_weight_down.weight" not in available]
        if missing or not paths:
            raise ValueError(f"no weights in {source} for the recordings {missing} of {len(paths)}")
        for path in paths:
            if (parts / f"{path.stem}.safetensors").exists():
                continue
            start = time.time()
            base = module_name(path.stem)
            down = f.get_tensor(base + "input_mix_weight_down.weight").to(device).float()
            up = f.get_tensor(base + "input_mix_weight_up.weight").to(device).float()
            rank = down.shape[0]
            if path.stem != "mixer":  # one projection in vLLM, with the same input
                inject = f.get_tensor(base + "block_inject_weight.weight").to(device).float()
                down = torch.cat([down, inject])
            x = torch.from_numpy(np.fromfile(path, dtype=np.float16).reshape(-1, down.shape[1]))
            q, s = gptq(down, second_moment(batches(x, device=device)))
            new = dequantize(q, s)[:rank]
            # The up projection's input as the quantized down projection gives it
            qu, su = gptq(up, second_moment(silu(b @ new.T / HC_COUNT) for b in batches(x, device=device)))
            modules = {"input_mix_weight_down": (q[:rank], s[:rank]), "input_mix_weight_up": (qu, su)}
            if path.stem != "mixer":
                modules["block_inject_weight"] = (q[rank:], s[rank:])
            result: dict[str, torch.Tensor] = {}
            for name, (a, b) in modules.items():
                result.update({k: v.contiguous() for k, v in packed(base + name, a.cpu(), b.cpu(), 4).items()})
            # The gates' error on the last rows (seen in the calibration: only a check)
            tail = x[-1024:].to(device).float()
            want = silu(tail @ down[:rank].T / HC_COUNT) @ up.T
            nearest = [dequantize(*quant_sym(w, 4, "mse")) for w in (down[:rank], up)]
            error = [
                float((silu(tail @ d.T / HC_COUNT) @ u.T - want).norm() / want.norm())
                for d, u in (nearest, (new, dequantize(qu, su)))
            ]
            save_file(result, str(parts / f"{path.stem}.part"), metadata={"format": "pt"})
            (parts / f"{path.stem}.part").rename(parts / f"{path.stem}.safetensors")
            print(f"{path.stem}: {x.shape[0]} rows, error of the gates {error[0]:.4f} -> {error[1]:.4f}, "
                  f"{time.time() - start:.0f} s", flush=True)
    tensors: dict[str, torch.Tensor] = {}
    for path in paths:
        tensors.update(load_file(str(parts / f"{path.stem}.safetensors")))
    save_file(tensors, str(out), metadata={"format": "pt"})


def load_weights(path: Path) -> dict[str, torch.Tensor]:
    """The FP16 projections of a file (BF16 or pack-quantized int4), the down projections with the injection."""
    from safetensors import safe_open  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    weights: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt") as f:
        names = set(f.keys())

        def get(name: str) -> torch.Tensor:
            if name + ".weight" in names:
                return f.get_tensor(name + ".weight").to(torch.float16)
            words = f.get_tensor(name + ".weight_packed")
            values = torch.stack([(words >> (4 * i)) & 15 for i in range(8)], dim=-1).flatten(1).to(torch.int8) - 8
            return dequantize(values, f.get_tensor(name + ".weight_scale")).to(torch.float16)

        for base in sorted({n.split("input_mix_weight_up")[0] for n in names if "input_mix_weight_up" in n}):
            down = get(base + "input_mix_weight_down")
            if "mixer" not in base:
                down = torch.cat([down, get(base + "block_inject_weight")])
            weights[base + "down"], weights[base + "up"] = down, get(base + "input_mix_weight_up")
    return weights


# ---- The server's side: recording, other projections and the final hidden states of prefill chunks


def install_hook(layer_class: Any, model_class: Any, residual_class: Any) -> None:
    """Wrap Qwen4Exp's classes, controlled by CONTROL/control.json (see client()), without which nothing changes."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_gate_mix  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    keys: dict[int, str] = {}
    loaded: dict[str, dict[str, torch.Tensor]] = {}
    control: dict[str, Any] = {}  # of the current chunk

    def wrap(cls: Any, name: str, make: Callable[[Callable[..., Any]], Callable[..., Any]]) -> None:
        setattr(cls, name, make(getattr(cls, name)))

    def layer_init(original: Callable[..., Any]) -> Callable[..., Any]:
        def init(self: Any, *args: Any, **kwargs: Any) -> None:
            original(self, *args, **kwargs)
            keys[id(self.attn_hyper_connection)] = f"{self.layer_idx:02d}.attn"
            keys[id(self.mlp_hyper_connection)] = f"{self.layer_idx:02d}.mlp"
        return init

    def model_init(original: Callable[..., Any]) -> Callable[..., Any]:
        def init(self: Any, *args: Any, **kwargs: Any) -> None:
            original(self, *args, **kwargs)
            keys[id(self.hyper_connection_mixer)] = "mixer"
        return init

    def model_forward(original: Callable[..., Any]) -> Callable[..., Any]:
        def forward(self: Any, *args: Any, **kwargs: Any) -> Any:
            control.clear()
            if not torch.cuda.is_current_stream_capturing():
                with contextlib.suppress(OSError, ValueError):
                    control.update(json.loads((CONTROL / "control.json").read_text()))
            path = control.get("weights")
            if path and path not in loaded:
                loaded.clear()
                loaded[path] = load_weights(Path(path))
            out = original(self, *args, **kwargs)
            if "hidden" in control and out.shape[0] > 16:
                torch.save(out.cpu(), CONTROL / control["hidden"])
            return out
        return forward

    def down(original: Callable[..., Any]) -> Callable[..., Any]:
        def forward(self: Any, xn: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
            key = keys.get(id(self))
            if key is None or not control or xn.shape[0] <= 16:
                return original(self, xn)
            if "record" in control:
                with (CONTROL / control["record"] / f"{key}.bin").open("ab") as f:
                    xn.to(torch.float16).cpu().numpy().tofile(f)
            if "weights" not in control:
                return original(self, xn)
            w = loaded[control["weights"]][module_name(key) + "down"].to(xn.device)
            y = torch.nn.functional.linear(xn, w)
            low = torch.nn.functional.silu(y[:, : self.hc_lowrank].float() / HC_COUNT).to(xn.dtype)
            return low, (y[:, self.hc_lowrank :].contiguous() if self.use_combine else None)
        return forward

    def up(original: Callable[..., Any]) -> Callable[..., Any]:
        def forward(self: Any, lowrank: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
            key = keys.get(id(self))
            if key is None or "weights" not in control or xn.shape[0] <= 16:
                return original(self, lowrank, xn)
            w = loaded[control["weights"]][module_name(key) + "up"].to(xn.device)
            out = xn.new_empty(xn.shape[0], xn.shape[1] // HC_COUNT)
            for a in range(0, xn.shape[0], 1024):
                part = slice(a, a + 1024)
                out[part] = hc_gate_mix(xn[part], torch.nn.functional.linear(lowrank[part], w), HC_COUNT)
            return out
        return forward

    wrap(layer_class, "__init__", layer_init)
    wrap(model_class, "__init__", model_init)
    wrap(model_class, "forward", model_forward)
    wrap(residual_class, "_down_and_inject", down)
    wrap(residual_class, "_up_gate_mix", up)


# ---- The client's side


def client(args: argparse.Namespace) -> None:
    """Send prompts of one prefill chunk each to a server with the hook, to record or to evaluate."""
    key = os.environ.get("LLAMA_API_KEY", "")
    if args.env_file:
        found = re.search(r"^LLAMA_API_KEY=['\"]?([^'\"\n]*)", args.env_file.read_text(), re.MULTILINE)
        key = found.group(1) if found else key

    def post(path: str, body: dict[str, Any]) -> Any:
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
        request = urllib.request.Request(args.url + path, json.dumps(body).encode(), headers)
        with urllib.request.urlopen(request, timeout=1800) as r:
            return json.load(r)

    # Each prompt has an equal share of every text; the evaluation takes the prompts after those of the recording.
    streams = [
        post("/tokenize", {"model": args.model, "prompt": p.read_text(), "add_special_tokens": False})["tokens"]
        for p in args.texts
    ]
    share = args.tokens // len(streams)
    if (shortest := min(map(len, streams))) < (args.first + args.prompts) * share:
        raise SystemExit(f"a text has only {shortest} tokens")
    prompts = [
        [t for s in streams for t in s[i * share : (i + 1) * share]]
        for i in range(args.first, args.first + args.prompts)
    ]
    variants = dict(v.partition("=")[::2] for v in args.variants)
    control_file: Path = args.control / "control.json"
    if args.mode == "record":
        (args.control / "record").mkdir(exist_ok=True)
    try:
        for i, prompt in enumerate(prompts, args.first):
            for name, weights in {"record": ""}.items() if args.mode == "record" else variants.items():
                control = {"record": "record"} if args.mode == "record" else {"hidden": f"{name}.{i}.pt"}
                if weights:
                    control["weights"] = weights
                control_file.write_text(json.dumps(control))
                start = time.time()
                post("/v1/completions", {
                    "model": args.model, "prompt": prompt, "max_tokens": 1, "temperature": 0,
                    "cache_salt": f"hc{name}{i}x{time.time_ns()}",
                })
                print(f"{name}, prompt {i}: {len(prompt)} tokens, {time.time() - start:.1f} s", flush=True)
            if args.mode == "eval":
                torch.save(torch.tensor(prompt), args.control / f"prompt.{i}.pt")
    finally:
        control_file.unlink(missing_ok=True)


def score(checkpoint: Path, control: Path, variants: list[str]) -> None:
    """The next-token loss of the variants' final hidden states, and the KL divergence from the first variant."""
    from safetensors import safe_open  # noqa: PLC0415  # pyrefly: ignore[missing-import]

    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    with safe_open(str(checkpoint / weight_map["lm_head.weight_packed"]), framework="pt") as f:
        words = f.get_tensor("lm_head.weight_packed")
        values = torch.stack([(words >> (4 * i)) & 15 for i in range(8)], dim=-1).flatten(1).to(torch.int8) - 8
        head = dequantize(values, f.get_tensor("lm_head.weight_scale"))
    losses: dict[str, list[torch.Tensor]] = {v: [] for v in variants}
    divergences: dict[str, list[torch.Tensor]] = {v: [] for v in variants}
    for path in sorted(control.glob("prompt.*.pt")):
        i = path.name.split(".")[1]
        targets = torch.load(path)[1:]
        hidden = {v: torch.load(control / f"{v}.{i}.pt").float()[:-1] for v in variants}
        for a in range(0, len(targets), 256):
            reference = None
            for v in variants:
                logp = torch.log_softmax(hidden[v][a : a + 256] @ head.T, dim=-1)
                losses[v].append(-logp.gather(1, targets[a : a + 256, None])[:, 0])
                reference = logp if reference is None else reference
                divergences[v].append((reference.exp() * (reference - logp)).sum(dim=-1))
    first = torch.cat(losses[variants[0]])
    for v in variants:
        loss, kl = torch.cat(losses[v]), torch.cat(divergences[v])
        change = loss - first
        error = float(change.std()) / math.sqrt(len(change))
        print(f"{v}: loss {float(loss.mean()):.4f} ({float(change.mean()):+.4f} +- {error:.4f}), KL divergence mean "
              f"{float(kl.mean()):.4f}, median {float(kl.median()):.5f}, 99 % {float(kl.quantile(0.99)):.3f}, "
              f"{len(loss)} tokens")


def main() -> None:
    """The command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("fetch", help="download the BF16 projections")
    p.add_argument("out", type=Path)
    p = sub.add_parser("hook", help="write a copy of vLLM's model.py with the hook")
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p = sub.add_parser("client", help="record or evaluate on a server with the hook")
    p.add_argument("mode", choices=("record", "eval"))
    p.add_argument("--url", required=True)
    p.add_argument("--env-file", type=Path, help="with LLAMA_API_KEY")
    p.add_argument("--model", default="qwen/qwen4-35b-a3b")
    p.add_argument("--control", type=Path, required=True, help="the directory that the server has at /hc")
    p.add_argument("--texts", type=Path, nargs="+", required=True)
    p.add_argument("--tokens", type=int, default=4352, help="tokens per prompt: at most a prefill chunk")
    p.add_argument("--first", type=int, default=0, help="the first prompt (after those of the recording)")
    p.add_argument("--prompts", type=int, default=5)
    p.add_argument("--variants", nargs="+", default=["checkpoint"], help="NAME or NAME=WEIGHTS (a path on the server)")
    p = sub.add_parser("quantize", help="GPTQ with the recorded inputs")
    p.add_argument("source", type=Path)
    p.add_argument("records", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p = sub.add_parser("score", help="the loss of the evaluated variants")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("control", type=Path)
    p.add_argument("variants", nargs="+")
    p = sub.add_parser("apply", help="swap the tensors in a checkpoint")
    p.add_argument("checkpoint", type=Path)
    p.add_argument("new", type=Path)
    p.add_argument("--backup", type=Path, help="write the replaced tensors to this new file")
    args = parser.parse_args()
    if args.command == "fetch":
        fetch(args.out)
    elif args.command == "hook":
        args.out.write_text(args.source.read_text() + HOOK)
    elif args.command == "client":
        client(args)
    elif args.command == "quantize":
        quantize(args.source, args.records, args.out, args.device)
    elif args.command == "score":
        score(args.checkpoint, args.control, args.variants)
    else:
        print(f"{apply(args.checkpoint, args.new, args.backup)} tensors replaced")


if __name__ == "__main__":
    main()
