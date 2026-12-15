"""Compare variants of the Vulkan shaders by GPU time, compiler statistics and output, without rebuilding the image.

Run in the build stage of the image, which has glslangValidator and Turnip, with an extension built by build.sh:

podman build --target vulkan -t vllm-frame:build -f vllm-frame/Dockerfile .
podman run --rm --device /dev/dri --group-add keep-groups -v ./vllm-frame/vulkan_gemm:/t:ro -v /tmp/vk:/w \
    -e PATH=/opt/venv/bin:/opt/glslang/bin:/usr/bin:/bin \
    -e VK_ICD_FILENAMES=/opt/turnip/share/vulkan/icd.d/freedreno_icd.aarch64.json \
    --entrypoint taskset vllm-frame:build -c 3-7 python3 /t/bench_shaders.py --ext /w/ext.so \
    --case gate_up down --variant "base=" "tile=gemm_q4_bf16:BM=64,BN=128" "new=gemm_q4_bf16@/w/new.comp"

A variant is LABEL=SPEC, with the SPEC of changed shaders separated by spaces: SHADER[@SOURCE.comp][:DEFINE=VALUE,...].
BM and BN of gemm_q4* and attn_pv are passed on to the host code. The variants run in turn, each in its own process,
--rounds times; the table has the medians of the GPU time per call, and whether the output is the same as that of the
first variant, or its relative RMS difference (sums in another order differ by the rounding: ~1e-3 in bf16). Weights and
inputs are random but the same for each variant. --freq prints the GPU clock.

--stats prints for the main loop of each changed shader, from Turnip's disassembly: the cycles to issue its instructions
once (with the nops), the dot products, the loads and stores of shared memory (ldl, stl) and the loads of buffers (isam,
...), and the register conflicts: instructions with three distinct full registers of the same parity, which take about
three times as long on the Adreno 750 (README.md#the-gemm-shader-again-2026-12-10).
"""

import argparse
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
# (N, K, tokens): E4B's linear layers with the half chunk of the pipelined prefill
GEMMS = {
    "gate_up": (20480, 2560, 512),
    "down": (2560, 10240, 512),
    "qkv": (3072, 2560, 512),
    "o": (2560, 2048, 512),
    "ple": (256, 2560, 512),
}
# Qwen4-35B-A3B's routed experts (hidden 2048, intermediate 512), 64 experts side by side with m rows each: the work of
# each workgroup is that of a grouped GEMM over the experts of a prompt chunk (m rows per expert), but all experts
# share the same m rows of X (64 experts' weights fit the 128 MiB of a buffer)
for _m in (8, 16, 32, 64, 128, 256):
    GEMMS[f"moe_gu{_m}"] = (64 * 1024, 2048, _m)
    GEMMS[f"moe_down{_m}"] = (64 * 2048, 512, _m)
# Qwen4-35B-A3B's hyper-connections (4 streams of 2048, rank 256) for a prompt chunk of 2304 tokens: the existing int4
# shader as a bound for their int8 weights on the GPU (2026-12-15)
GEMMS["hc_down"] = (256, 8192, 2304)
GEMMS["hc_up"] = (8192, 256, 2304)
# Tokens of context, query tokens
ATTENTION = {"attn2k": (2048, 512), "attn16k": (16384, 512), "attn47k": (47104, 512)}
FREQ = Path("/sys/class/devfreq/3d00000.gpu/cur_freq")


def worker(ext: str, cases: list[str], seconds: float, out_dir: Path) -> None:
    """Time the cases with the shaders of FRAME_VK_SHADER_DIR; prints a JSON line per case.

    The output of the first worker becomes the reference in out_dir, which the others are compared with.
    """
    import torch  # noqa: PLC0415 (only the worker needs it)

    torch.ops.load_library(ext)
    torch.set_num_threads(5)
    vk = torch.ops.frame_vk
    for case in cases:
        torch.manual_seed(0)
        if case in GEMMS:
            n, k, m = GEMMS[case]
            q = torch.randint(0, 256, (n, k // 2), dtype=torch.uint8)
            s = (torch.rand(n, k // 32) * 0.02 + 0.002).bfloat16()
            pack = torch.ops.aten._dyn_quant_pack_4bit_weight  # noqa: SLF001
            w = vk.adopt(pack(q, s, None, 32, k, n))
            x = torch.randn(m, k)

            def run(x=x, w=w, k=k, n=n) -> torch.Tensor:
                return vk.linear_result(vk.linear_submit(x, w, 32, k, n, 0, True))
        else:
            length, t = ATTENTION[case]
            hkv, hq, d, bs = 2, 8, 512, 32
            blocks = length // bs
            # Random int8 keys and values with their scales, in vLLM's layout [2][blocks][KV heads][tokens][D + 4]
            kv = vk.kv_buffer(2 * blocks * hkv * bs * (d + 4))
            kv.random_(-127, 128)
            cache = kv.view(2, blocks, hkv, bs // 16, 16 * (d + 4))
            scales = torch.rand(2, blocks, hkv, bs // 16, 16) * 0.01 + 0.005
            cache[..., 16 * d :] = scales.contiguous().view(torch.int8)
            key, value = kv.view(2, blocks, hkv, bs, d + 4)
            query = torch.randn(t, hq, d).bfloat16()
            out = torch.empty(t, hq, d, dtype=torch.bfloat16)
            table = torch.arange(blocks - 1, -1, -1, dtype=torch.int32)[None]
            start, lens = torch.tensor([0, t], dtype=torch.int32), torch.tensor([length], dtype=torch.int32)

            def run(a=(query, key, value, out, start, lens, table, d**-0.5, 0, 0.0)) -> torch.Tensor:
                vk.wait(vk.attention_submit(*a))
                return a[3]

        # Warm up until the GPU has reached its highest clock
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 0.5:
            y = run()
        ref = out_dir / f"{case}.pt"
        if not ref.exists():
            torch.save(y.clone(), ref)
        y0 = torch.load(ref)
        diff = 0.0 if torch.equal(y, y0) else ((y.float() - y0.float()).norm() / y0.float().norm()).item()
        vk.timings()
        calls, freqs, t0 = 0, [], time.perf_counter()
        while calls < 3 or time.perf_counter() - t0 < seconds:
            run()
            calls += 1
            freqs.append(int(FREQ.read_text()) // 1000000 if FREQ.exists() else 0)
        wall = (time.perf_counter() - t0) / calls * 1e3
        gpu = {a: float(ms) / calls for a, _, ms in (line.split() for line in vk.timings().splitlines())}
        print(json.dumps({"case": case, "wall": wall, "gpu": gpu, "diff": diff, "mhz": min(freqs)}), flush=True)


def build(spec: str, out: Path) -> dict[str, str]:
    """Compile the changed shaders of a variant into out; returns the environment variables it needs."""
    env = {"FRAME_VK_SHADER_DIR": str(out)}
    for item in spec.split():
        head, _, defines = item.partition(":")
        name, _, source = head.partition("@")
        flags = [f"-D{d}" for d in defines.split(",") if d]
        base = name
        if name == "gemm_q4_bf16":
            base = "gemm_q4"
            flags.append("-DOUT_BF16")
        source = source or str(HERE / f"{base}.comp")
        cmd = ["glslangValidator", "-V", "--target-env", "vulkan1.3", *flags, f"-I{HERE}", source]
        r = subprocess.run([*cmd, "-o", str(out / f"{name}.spv")], capture_output=True, text=True, check=False)
        if r.returncode:
            sys.exit(f"{spec}: {r.stdout}{r.stderr}")
        prefix = {"gemm_q4": "GEMM", "attn_pv": "PV", "attn_qk": "QK"}.get(base)
        for d in defines.split(","):
            key, _, value = d.partition("=")
            if prefix and key in ("BM", "BN", "SUBGROUP"):
                env[f"FRAME_VK_{prefix}_{key}"] = value
    return env


def loop_stats(disasm: list[str]) -> str:
    """The counts of --stats for the longest loop of a shader in Turnip's disassembly (IR3_SHADER_DEBUG=cs)."""
    labels: dict[str, int] = {}
    start, end = 0, len(disasm)
    best = 0
    for i, line in enumerate(disasm):
        if m := re.fullmatch(r"(l\d+):", line):
            labels[m[1]] = i
        elif (m := re.search(r"\b(?:jump|br\S*)\b.*#(l\d+)", line)) and m[1] in labels and i - labels[m[1]] > best:
            start, end, best = labels[m[1]], i + 1, i - labels[m[1]]
    issue = conflicts = 0
    count = dict.fromkeys(("dp4acc", "ldl", "stl", "stp", "ldp"), 0)
    buffers = 0
    for line in disasm[start:end]:
        op = re.sub(r"\([a-z]+\d*\)", "", line).split()
        if not op or op[0].endswith(":"):
            continue
        issue += 1 + sum(int(n) for n in re.findall(r"\((?:rpt|nop)(\d+)\)", line))
        name = op[0].split(".")[0]
        if name in count:
            count[name] += 1
        buffers += name in {"isam", "ldib", "ldg", "sam"}
        regs = [int(n) * 4 + "xyzw".index(c) for n, c in re.findall(r"(?<![a-z])r(\d+)\.([xyzw])", line)][1:]
        conflicts += len(set(regs)) == 3 and len({n % 2 for n in regs}) == 1
    ops = ", ".join(f"{n} {name}" for name, n in count.items())
    return f"loop: {issue} cycles to issue, {conflicts} register conflicts, {ops}, {buffers} buffer loads"


def print_stats(label: str, shaders: set[str], stderr: str) -> None:
    """Print the statistics of the changed shaders (all if none is changed) from the output of a worker."""
    block: list[str] = []
    inside = False
    for raw in stderr.splitlines():
        line = raw.removeprefix("MESA: info: ").strip()
        if line.startswith("Native code"):
            block, inside = [], True
        elif m := re.match(r"frame_vk stats of (\w+):(.*)", line):
            if not shaders or m[1] in shaders:
                st = dict(re.findall(r" ([^=;]+)=([^;]+);", m[2]))
                print(
                    f"[{label}] {m[1]}: {st.get('Registers used')} registers, "
                    f"{st.get('Max Waves Per Core')} waves per core, {loop_stats(block)}"
                )
            inside = False
        elif inside and not line.startswith(";"):
            block.append(line)


def main() -> None:
    """Parse the variants, run them in turn and print the medians."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ext", required=True, help="the extension built by build.sh")
    parser.add_argument("--case", nargs="+", default=["gate_up", "down"], choices=[*GEMMS, *ATTENTION])
    parser.add_argument("--variant", nargs="+", default=["base="], help="LABEL=SPEC, the first is the reference")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--seconds", type=float, default=1.0, help="per case and round")
    parser.add_argument("--stats", action="store_true", help="print the compiler statistics of the changed shaders")
    parser.add_argument("--freq", action="store_true", help="print the lowest GPU clock seen")
    parser.add_argument("--out", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.ext, args.case, args.seconds, args.out)
        return
    results: dict[tuple[str, str], list[dict]] = {}
    with tempfile.TemporaryDirectory() as tmp:
        variants = {}
        for v in args.variant:
            label, _, spec = v.partition("=")
            out = Path(tmp) / label
            out.mkdir()
            variants[label] = (build(spec, out), {i.split(":")[0].split("@")[0] for i in spec.split()})
        for i in range(args.rounds):
            for label, (variant_env, shaders) in variants.items():
                env = os.environ | variant_env | {"FRAME_VK_TIMESTAMPS": "1"}
                if args.stats and i == 0:
                    env |= {"FRAME_VK_SHADER_STATS": "1", "IR3_SHADER_DEBUG": "cs", "MESA_SHADER_CACHE_DISABLE": "1"}
                cmd = [
                    sys.executable,
                    __file__,
                    "--worker",
                    "--ext",
                    args.ext,
                    "--seconds",
                    str(args.seconds),
                    "--out",
                    tmp,
                ]
                r = subprocess.run([*cmd, "--case", *args.case], env=env, capture_output=True, text=True, check=False)
                if r.returncode:
                    print(f"{label}: failed\n{r.stderr[-1500:]}", file=sys.stderr)
                for line in r.stdout.splitlines():
                    d = json.loads(line)
                    results.setdefault((d["case"], label), []).append(d)
                if args.stats and i == 0:
                    print_stats(label, shaders, r.stderr)
    for case in args.case:
        for label in variants:
            runs = results.get((case, label), [])
            if not runs:
                continue
            gpu = [sum(r["gpu"].values()) for r in runs]
            parts = " ".join(f"{n}={statistics.median(r['gpu'][n] for r in runs):.2f}" for n in runs[0]["gpu"])
            same = f"diff {runs[0]['diff']:.1e}" if runs[0]["diff"] else "same"
            mhz = f" {min(r['mhz'] for r in runs)} MHz" if args.freq else ""
            print(
                f"{case:8} {label:14} GPU {statistics.median(gpu):7.2f} ms ({min(gpu):.2f}-{max(gpu):.2f}) "
                f"wall {statistics.median(r['wall'] for r in runs):7.2f} ms {same}{mhz}  {parts}"
            )


if __name__ == "__main__":
    main()
