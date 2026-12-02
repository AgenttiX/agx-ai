#!/usr/bin/env python3
"""Generate figures of the local AI server setup of ../docker-compose.yml.

- agx-ai-structure-specs.svg: with the hostnames and the hardware specifications of the computers
- agx-ai-structure.svg: without the hostnames and the hardware specifications, except for the GPUs

The logos in ./logos are embedded as data URIs, so that each figure is a single self-contained file
that works also in an <img> tag (e.g. in reveal.js). The figures are also rendered to PNG
with headless Chrome or Chromium. Run with: python3 generate.py

This file contains the machines and their performance results.
The drawing code is in ../agx_ai/structure/.
"""

import pathlib
import sys

# Allow running without installing agx_ai, e.g. with "python3 generate.py".
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agx_ai.structure.draw import HEIGHT, WIDTH
from agx_ai.structure.layout import build
from agx_ai.structure.machine import Machine, pub, spec
from agx_ai.structure.png import render_png

DIR = pathlib.Path(__file__).resolve().parent
LOGOS = DIR / "logos"
OUT = DIR / "agx-ai-structure.svg"
OUT_SPECS = DIR / "agx-ai-structure-specs.svg"
TITLE = "Structure of the agx-ai local AI server"


def machines() -> list[Machine]:
    """Return the LLM backends from left to right. The last one is the remote server behind the SSH jump host."""
    llama = "llama-cpp.svg"
    vllm = "vllm.png"
    gemma_moe = "Gemma 4 26B A4B QAT"
    # Speeds of single requests with the current configurations, from the READMEs, presets and benchmark/results of
    # the backends. Generation: the generation test of agx_ai/benchmark/bench_http.py (256 tokens, short prompt)
    # where it is valid, otherwise chat. Prompt processing: a prompt of about 4k tokens where measured, otherwise the
    # nearest length that was measured (in the comments).
    return [
        Machine("laptop", 150, pub("ThinkPad L14 Gen 5"), [spec("Core Ultra 5 125U, 32 GB RAM")],
                # llama-cpp-l14/README.md: b12723, 26B-A4B and E4B without MTP and checkpoints, chat and the
                # 3.5k-token depth test (Qwen3.5-9B is not shown for llama.cpp, as OVMS generates it over twice
                # as fast);
                # openvino-l14-e4b/README.md: E4B QAT (converted) on the iGPU with OVMS, short prompts and a
                # 4.1k-token prompt;
                # openvino-l14/README.md: Qwen3.5-9B on the iGPU with OVMS, 3.9k-token prompt;
                # openvino-l14-26b-a4b/README.md: 26B A4B (not QAT) on the CPU with OVMS, chat test and a 3.7k-token
                # prompt;
                # openvino-l14-35b-a3b/README.md: Qwen3.6-35B-A3B on the CPU with OVMS, short prompts and a 3.7k-token
                # prompt;
                # openvino-l14-embeddinggemma2/README.md: EmbeddingGemma 2 on the NPU (no speeds, as for the other
                # embedding models)
                [(llama, gemma_moe, "8.5–9.2", "125"), (llama, "Gemma 4 E4B QAT", "7.5–7.9", "288"),
                 ("openvino.svg", "Gemma 4 26B A4B", "8.0", "35"),
                 ("openvino.svg", "Qwen3.6-35B-A3B", "9.4–9.8", "28"),
                 ("openvino.svg", "Gemma 4 E4B QAT", "13.5–14.4", "149"),
                 ("openvino.svg", "Qwen3.5-9B", "12.2–12.7", "149"),
                 ("openvino.svg", "EmbeddingGemma 2", "", "")], ["kubuntu.svg"],
                [(llama, "llama.cpp", "Vulkan, iGPU"), ("openvino.svg", "OpenVINO", "CPU, iGPU, NPU")]),
        Machine("laptop", 402, pub("ThinkPad T480"), [spec("Core i7-8550U, 32 GB RAM"), pub("GeForce MX150 (2 GB)")],
                # Both backends for all models: vLLM generates faster; llama.cpp processes 26B-A4B prompts a bit faster.
                # llama-cpp-t480/README.md (b12843, 2026-11-30): 4096-token prompt;
                # vllm-t480/README.md (vLLM v0.34.0 built for Pascal, 2026-12-01): 26B-A4B with its experts on the CPU
                # for decode, E2B with MTP 2 (chat, as the generation test is not valid with MTP; 4096-token prompts
                # with the fast prefill of the KV-shared layers, 2026-12-02: 642-677 t/s in three runs), llama.cpp
                # b12843 with E2B (UD-Q4_K_XL, MTP 2, chat) for comparison
                # there; 4096-token prompts. Qwen3.6-35B-A3B (2026-12-01) with its experts on the CPU for decode in
                # both: chat (vLLM 11.5 in the full run and 12.2 in the same session as without CPU KV offloading,
                # llama.cpp bartowski IQ4_XS) and a 6.4k-token code context
                [(llama, gemma_moe, "7.4", "83"), (vllm, gemma_moe, "11.1", "78"),
                 (llama, "Gemma 4 E2B QAT", "27", "658"), (vllm, "Gemma 4 E2B QAT", "34", "642–677"),
                 (llama, "Qwen3.6-35B-A3B", "7.2", "98"), (vllm, "Qwen3.6-35B-A3B", "11.5–12.2", "121")],
                ["kubuntu.svg"],
                [(llama, "llama.cpp", "CUDA + CPU"), (vllm, "vLLM", "CUDA + CPU")]),
        Machine("laptop", 654, spec("Windows laptop"),
                [spec("Core i7-1260P, 32 GB RAM"), pub("T550 Laptop GPU (4 GB)")],
                # vllm-t550/README.md with the CUDA-core kernels of vllm/vllm.patch at the 30 W power limit, vLLM
                # v0.34.0 (2026-11-30): 26B-A4B with its experts on the CPU for decode (llama.cpp natively: chat
                # 7.9 t/s, 92 t/s), E4B (llama.cpp at 30 W: chat 39.5 t/s, 262 t/s) and E2B (llama.cpp natively:
                # chat 67.3 t/s, 835 t/s) with the fast prefill of the KV-shared layers (2026-12-02); chat, as the
                # generation test is not valid with vLLM's MTP there; 4096-token prompts
                [(vllm, gemma_moe, "18", "385"), (vllm, "Gemma 4 E4B QAT", "49", "706"),
                 (vllm, "Gemma 4 E2B QAT", "83", "2377")], ["windows.svg"],
                [(vllm, "vLLM", "CUDA + CPU, WSL 2")]),
        Machine("desktop", 925, spec("agx-z2e"),
                [spec("Threadripper 3970X, 128 GB RAM"), pub("RTX 3090 (24 GB)")],
                # RTX 3090: vllm-rtx3090-hyperqwen/README.md (Qwen3.8-27B, Terminal-RSI-27B), vllm-rtx3090/README.md
                # (Qwen3.8-Flash-Next with vllm-rtx3090-flash-next, its Radeon VII experts in decode and prefill:
                # generation with the RAM at DDR4-3466, 2026-11-25; prompt processing with the split prefill at the
                # stock DDR4-2666, 2026-12-02);
                # Gemma 4 31B with llama-cpp-rtx3090/README.md, which is twice as fast as vLLM for it.
                # Radeon VII: llama-cpp-radeon-vii/README.md (image b12230-rocm-10.1, 2026-11-12), which is faster
                # than vllm-radeon-vii.
                # benchmark/results/agx-z2e-kubuntu.jsonl: 6.4k-token prompt (depth test); Qwen3.8-27B: prompt
                # processing with the GPU unlock (2026-10-31), generation from 2026-10-26 (the unlock did not change
                # it); Terminal-RSI-27B: the final DFlash2 configuration of 2026-11-11
                [(vllm, "Qwen3.8-27B", "128", "1713"), (vllm, "Terminal-RSI-27B", "133", "1830"),
                 (vllm, "Qwen3.8-Flash-Next", "74", "2262"),
                 (llama, "Gemma 4 31B QAT", "77", "1060"), pub("Radeon VII (16 GB)"),
                 (llama, gemma_moe, "142", "1280")], ["kubuntu.svg"],
                [(vllm, "vLLM", "CUDA + CPU + 2x GPU"), (llama, "llama.cpp", "ROCm, Radeon VII")]),
        Machine("server", 1210, spec("agx-ai (agx-h12)"), [spec("EPYC 7302, 256 GB RAM"), pub("RTX 3070 (8 GB)")],
                # Gemma 4 26B-A4B with llama-cpp-rtx3070/README.md, which is 1.7 times as fast as vLLM for it:
                # 36.5k-token prompt (depth test); Qwen3.8-Flash-Next: vllm-rtx3070/README.md (the flash-next service
                # with vllm-rtx3090-flash-next), 6.4k-token prompt (depth test); benchmark/results/agx-ai.jsonl
                [(llama, gemma_moe, "55", "1547"), (vllm, "Qwen3.8-Flash-Next", "24.5", "353")],
                ["proxmox.svg", "ubuntu.svg"],
                [(vllm, "vLLM", "CUDA, experts on the CPU")]),
        Machine("server", 1452, spec("RTX A4000 server"),
                [spec("Threadripper PRO 3975WX"), spec("192 GB RAM"), pub("2 × RTX A4000 (16 GB)")],
                # vllm-rtx-a4000/README.md, configurations 3 (Qwen3.8-27B with HyperQwen) and 2 (Gemma 4 26B-A4B);
                # benchmark/results/big-machine.jsonl: 6.4k-token prompt (depth test)
                [("", "PaperQA2 RAG", "", ""), (vllm, "Qwen3.8-27B", "102", "1449"), (vllm, gemma_moe, "254", "4760"),
                 (vllm, "Qwen3-Embedding-4B", "", "")],
                ["ubuntu.svg"], [(vllm, "vLLM", "CUDA, 2 GPUs")]),
    ]


def main() -> None:
    """Generate the SVG and PNG figures with and without the specifications."""
    for out, specs in ((OUT, False), (OUT_SPECS, True)):
        svg = build(
            machines(), specs, LOGOS, TITLE, host="agx-ai", remote="RTX A4000 server", ssh_host="ssh-rtx-a4000",
        )
        out.write_text(svg, encoding="utf-8")
        print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
        png = out.with_suffix(".png")
        render_png(out, png, WIDTH, HEIGHT)
        print(f"Wrote {png} ({png.stat().st_size / 1024:.0f} KiB)")


if __name__ == "__main__":
    main()
