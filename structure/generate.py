#!/usr/bin/env python3
"""Generate figures of the local AI server setup of ../docker-compose.yml.

- agx-ai-structure-specs.svg: with the hostnames and the hardware specifications of the computers
- agx-ai-structure.svg: without the hostnames and the hardware specifications, except for the GPUs
- agx-ai-intelligence.html and agx-ai-progress.html: interactive figures of the release dates of the models of
  ../models.yaml and their Intelligence Index or Progress Index

The logos in ./logos are embedded as data URIs, so that each SVG figure is a single self-contained file
that works also in an <img> tag (e.g. in reveal.js). The SVG figures are also rendered to PNG
with headless Firefox, Chrome or Chromium (native or Flatpak). The interactive figures load Plotly from its CDN.
Run with: uv run structure/generate.py

This file contains the machines and their performance results.
The drawing code is in ../agx_ai/structure/.
"""

import pathlib
import sys

# Allow running without installing agx_ai, e.g. with "python3 generate.py".
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agx_ai.structure.draw import HEIGHT, WIDTH
from agx_ai.structure.evolution import Index, figure, render_html, title
from agx_ai.structure.layout import build
from agx_ai.structure.machine import Machine, pub, spec
from agx_ai.structure.png import render_png
from agx_ai.utils.models import read_models

DIR = pathlib.Path(__file__).resolve().parent
LOGOS = DIR / "logos"
OUT = DIR / "agx-ai-structure.svg"
OUT_SPECS = DIR / "agx-ai-structure-specs.svg"
EVOLUTION: dict[Index, pathlib.Path] = {
    "intelligence_index": DIR / "agx-ai-intelligence.html", "progress_index": DIR / "agx-ai-progress.html"}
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
        Machine("headset", 154, pub("Steam Frame"), [spec("Snapdragon 8 Gen 3, 16 GB RAM")],
                # vllm-frame/README.md (vLLM v0.34.0 CPU image with vllm-cpu.patch, v0.35.0 is as fast; prompts on the
                # Adreno 750 through the Vulkan shaders of vllm-frame/vulkan_gemm, decode on the CPU,
                # 2026-12-10; E4B's chat 2026-12-23, 18.9-19.8 t/s): E4B and E2B
                # with the MTP drafter (chat, as the generation test is not valid with MTP), Qwen4-35B-A3B with its
                # experts read from the SSD (n-gram drafts: chat as well; v0.35.0, whole-layer decoding ops, the unit's
                # settings, 4096-token prompt, 2026-12-15: a cache policy for the prompts' experts, 2304-token
                # chunks, a GPU share of the experts and the hyper-connections' products on the GPU; 2026-12-16:
                # gdn_prefill with BF16 products; chat 9.4, prompt 184.6-192.8 t/s in two runs); 2048-token prompts
                [
                    (vllm, "Qwen4-35B-A3B", "9.4", "185"),
                    (vllm, "Gemma 4 E4B QAT", "19.8", "557"),
                    (vllm, "Gemma 4 E2B QAT", "29.5", "1574")
                ],
                ["steam-frame.svg"],
                [(vllm, "vLLM", "GPU (Vulkan) + CPU")]),
        Machine("laptop", 416, pub("ThinkPad L14 Gen 5"), [spec("Core Ultra 5 125U, 32 GB RAM")],
                # vllm-l14/README.md (vLLM v0.35.0 with the OpenCL C kernels of vllm-intel on the iGPU, the xe driver,
                # the v2 Level Zero adapter, 2026-12-22): the generation test and the 6.4k-token code context.
                # vLLM replaces llama.cpp
                # (llama-cpp-l14: 26B-A4B 8.5-9.2 t/s and 125 t/s, E4B 7.5-7.9 t/s and 288 t/s) and OVMS for 26B A4B
                # (CPU: 8.0 t/s and 35 t/s), E4B (iGPU: 13.5-14.4 t/s and 149 t/s) and Qwen3.6-35B-A3B (CPU: 9.4-9.8
                # t/s and 28 t/s), all measured with i915: it generates 2.3-5.1 times as fast.
                # openvino-l14/README.md: Qwen3.5-9B on the iGPU with OVMS, 3.9k-token prompt;
                # openvino-l14-embeddinggemma2/README.md: EmbeddingGemma 2 on the NPU (no speeds, as for the other
                # embedding models); Qwen4-35B-A3B with the qwen4 tag, the xe driver, MTP
                # and the v2 adapter (2026-12-22), and Qwen3.6 and Gemma 4 with MTP (Gemma 4: 2026-12-23; the chats of
                # both Qwen models with the drafts by the acceptance: 2026-12-31):
                # chat, as the generation test is not valid with MTP, and the 6.4k-token code context, text only
                [
                    (vllm, "Qwen4-35B-A3B", "23.8", "265"),
                    (vllm, "Qwen3.6-35B-A3B", "23.5", "366"),
                    (vllm, gemma_moe, "26.5", "312"),
                    (vllm, "Gemma 4 E4B QAT", "38.5", "276"),
                    (vllm, "Gemma 4 E2B QAT", "59.3", "540"),
                    ("openvino.svg", "Qwen3.5-9B", "12.2–12.7", "149"),
                    ("openvino.svg", "EmbeddingGemma 2", "", "")
                ],
                ["kubuntu.svg"],
                [(vllm, "vLLM", "iGPU (OpenCL) + CPU"), ("openvino.svg", "OpenVINO", "CPU, iGPU, NPU")]),
        Machine("laptop", 668, pub("ThinkPad T480"), [spec("Core i7-8550U, 32 GB RAM"), pub("GeForce MX150 (2 GB)")],
                # vLLM only: it generates faster than llama.cpp for all three models and processes E2B prompts as
                # fast (llama-cpp-t480/README.md, b12843: 26B-A4B 7.4 t/s and 83 t/s, E2B with MTP 2 chat 27 t/s and
                # 658 t/s; v1.1.1: Qwen4-35B-A3B chat 5.7-5.9 t/s and 60 t/s, with 41984 tokens of context against
                # vLLM's 131072; vLLM is the server of the laptop again since 2026-12-06).
                # vllm-t480/README.md (vLLM built for Pascal, v0.36.0 since 2026-12-30, as fast as v0.35.0, with which
                # these numbers were measured): 26B-A4B with its experts on
                # the CPU for decode (2026-12-01), 4096-token prompt; E2B with MTP 2 (chat, as the generation test is
                # not valid with MTP), 4096-token prompts with the fast prefill of the KV-shared layers and the
                # drafter's prompt pass on the last token only (the image of 2026-12-03: the mean of 720 and 721 t/s);
                # Qwen4-35B-A3B with its experts on the CPU for decode and the KV cache in RAM (2026-12-06, 131072
                # tokens of context, the GPU copy of the Gated DeltaNet states, the QSA prefill on CUDA cores;
                # 2026-12-07: the QSA decode attention on the CPU, the indexer's prefill on CUDA cores; 2026-12-10: the
                # CPU limited to 72 °C and undervolted; 2026-12-11: prefill chunks of 2176 tokens and the n-gram rows
                # with direct I/O, on a warm laptop; 2026-12-12: chunks of 3264 tokens and the decode kernels, the
                # full benchmark of the published image; 2026-12-13: the CPU experts' rows in pairs with prefetches
                # and the sampling parameters on the GPU, the full benchmark of the published image with the fan at
                # full speed; 2026-12-14: the CPU experts' compact scales, the full benchmark of the published image;
                # 2026-12-21: the NVFP4 KV cache with FP8 indexer keys, 262144 tokens, images and video, the CPU's
                # two-key indexer scores, the full benchmark with the files mounted into the image of 2026-12-20):
                # chat (15.5 t/s) and a 6.4k-token code context (135.2 t/s).
                # Qwen3.6-35B-A3B (chat 13 t/s, 93 t/s), whose checkpoint was deleted on 2026-12-05, is superseded by
                # Qwen4.
                # Embedding models in place of the LLM: vllm-t480-embedding/README.md (vLLM v0.35.0 with
                # embedding.patch, 2026-12-16; v0.36.0 is as fast), bench_http.py --tests embedding --embed-texts 64
                # --embed-tokens 500 as
                # on the other GPUs (no generation: an en dash; the faster of two runs): EmbeddingGemma 2 1706-1849 t/s,
                # Qwen3-Embedding-0.6B with its token embedding in RAM 609-621 t/s.
                [
                    (vllm, "Qwen4-35B-A3B", "15.5", "135"),
                    (vllm, gemma_moe, "11", "78"),
                    (vllm, "Gemma 4 E2B QAT", "34", "721"),
                    (vllm, "EmbeddingGemma 2", "–", "1849"),
                    (vllm, "Qwen3-Embedding-0.6B", "–", "621")
                ],
                ["kubuntu.svg"],
                [(vllm, "vLLM", "CUDA + CPU")]),
        Machine("laptop", 920, spec("Windows laptop"),
                [spec("Core i7-1260P, 32 GB RAM"), pub("T550 Laptop GPU (4 GB)")],
                # vllm-t550/README.md with the CUDA-core kernels of vllm/v0.34.patch at the 30 W power limit, vLLM
                # v0.34.0 (2026-11-30): 26B-A4B with its experts on the CPU for decode (llama.cpp natively: chat
                # 7.9 t/s, 92 t/s), E4B (llama.cpp at 30 W: chat 39.5 t/s, 262 t/s) and E2B (llama.cpp natively:
                # chat 67.3 t/s, 835 t/s) with the fast prefill of the KV-shared layers (2026-12-02); chat, as the
                # generation test is not valid with vLLM's MTP there; 4096-token prompts, with the dp4a P V of the
                # prefill attention (2026-12-03/04) and the two-block KV loads of the attention (2026-12-05; E4B with
                # its chunks of 256 tokens); E4B's chat with 3 MTP drafts (2026-12-06); Qwen4-35B-A3B with its experts
                # in RAM (computed on the CPU for decode) and its n-gram table on the SSD, 106496 tokens of context
                # (2026-12-06): chat and a 4096-token prompt (with prefill chunks of 2176 tokens and the internal
                # prefill checkpoints of the recurrent Gated DeltaNet prefill, 2026-12-08, and the CUDA-core QSA
                # attention and FP16 linear layers of 2026-12-08: 343 t/s, 305 t/s in another run; with the n-gram
                # rows read with direct I/O, 2026-12-09: chat 15.9 t/s and 346 t/s, 15.2 t/s and 338 t/s in another run;
                # chat 18.7 t/s with 3264-token chunks and the CPU kernels of 2026-12-13 to 2026-12-22, 322 t/s there);
                # vLLM v0.35.0 (2026-12-23): 26B-A4B's prompts; vLLM v0.36.0 (2026-12-29): E4B, E2B's prompts and
                # Qwen4's prompts with 4352-token chunks
                [
                    (vllm, "Qwen4-35B-A3B", "18.7", "385"),
                    (vllm, gemma_moe, "18", "403"),
                    (vllm, "Gemma 4 E4B QAT", "55", "789"),
                    (vllm, "Gemma 4 E2B QAT", "83", "2846")
                ],
                ["windows.svg"],
                [(vllm, "vLLM", "CUDA + CPU, WSL 2")]),
        Machine("desktop", 1191, spec("agx-z2e"),
                [spec("Threadripper 3970X, 128 GB RAM"), pub("RTX 3090 (24 GB)")],
                # RTX 3090: vllm-rtx3090-hyperqwen/README.md (Qwen3.8-27B, Terminal-RSI-27B), vllm-rtx3090/README.md
                # (Qwen3.8-Flash-Next with vllm-rtx3090-flash-next, its Radeon VII experts in decode and prefill:
                # generation with the RAM at DDR4-3466, 2026-11-25; prompt processing with the split prefill at the
                # stock DDR4-2666, 2026-12-02);
                # Gemma 4 31B with vLLM v0.35.0 (chat, as its generation test is not valid with 6 drafted tokens,
                # 2026-12-10).
                # Radeon VII: vllm-radeon-vii/README.md (the kernels of agx_gfx906, chat, 2026-12-10).
                # benchmark/results/agx-z2e-kubuntu.jsonl: 6.4k-token prompt (depth test); Qwen3.8-27B: prompt
                # processing with the GPU unlock (2026-10-31), generation from 2026-10-26 (the unlock did not change
                # it); Terminal-RSI-27B: the final DFlash2 configuration of 2026-11-11; Qwen4-35B-A3B:
                # vllm-rtx3090-hyperqwen-qwen4/README.md, 512k (HyperQwen, the K/V in RAM, 2026-12-15; the default
                # with 1M tokens of context: 268 / 6813, 2026-12-22; vllm-rtx3090/qwen4.md's 129024-token configuration:
                # 275 / 7702).
                # Embedding models on the Radeon VII: vllm-radeon-vii-embedding/README.md (vLLM v0.33.0, 2026-12-13),
                # texts of 500 tokens (no generation: an en dash); Qwen3-Embedding-4B with its int8 weights in groups
                # of 32 (2316-2330 t/s with the HIP attention of 2026-12-14; it retrieves as well as FP16);
                # EmbeddingGemma 2 with the attention with GEMMs and the tuned rocBLAS solutions of 2026-12-14.
                # Muse Glimmer 1.5 30B: vllm-rtx3090-muse-glimmer/README.md, Meta's INT4 checkpoint with its DFlash2
                # drafter and drafts from the context, 1M tokens of context (2026-12-23: chat 158 t/s, 6.4k-token
                # prompt 2369 t/s).
                # Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): vllm-rtx3090-mistral5/README.md, its experts on
                # the RTX 3090, the Radeon VII (next to the embedding pair) and the CPU, 1M tokens of context (up
                # to 4 requests at once and prompt chunks of 8192 tokens, 2026-12-20: chat 138-139 t/s; 6.4k-token
                # prompt 3298 t/s with the Radeon VII computing its experts in prompts too).
                [
                    (vllm, "Mistral 5 Nano", "139", "3298"),
                    (vllm, "Muse Glimmer 1.5", "158", "2369"),
                    (vllm, "Qwen4-35B-A3B", "297", "7014"),
                    (vllm, "Qwen3.8-Flash-Next", "74", "2262"),
                    (vllm, "Qwen3.8-27B", "128", "1713"),
                    (vllm, "Terminal-RSI-27B", "133", "1830"),
                    (vllm, "Gemma 4 31B QAT", "114", "1403"),
                    pub("Radeon VII (16 GB)"),
                    (vllm, gemma_moe, "177", "1435"),
                    (vllm, "EmbeddingGemma 2", "–", "28585"),
                    (vllm, "Qwen3-Embedding-4B int8", "–", "2330")
                ],
                ["kubuntu.svg"],
                [(vllm, "vLLM", "CUDA + ROCm + CPU")]),
        Machine("server", 1476, spec("agx-ai (agx-h12)"), [spec("EPYC 7302, 256 GB RAM"), pub("RTX 3070 (8 GB)")],
                # Gemma 4 26B-A4B with llama-cpp-rtx3070/README.md, which is 1.7 times as fast as vLLM for it:
                # 36.5k-token prompt (depth test); Qwen3.8-Flash-Next: vllm-rtx3070/README.md (the flash-next service
                # with vllm-rtx3090-flash-next), 6.4k-token prompt (depth test); benchmark/results/agx-ai.jsonl
                [
                    (vllm, "Qwen3.8-Flash-Next", "24.5", "353"),
                    (llama, gemma_moe, "55", "1547")
                ],
                ["proxmox.svg", "ubuntu.svg"],
                [(vllm, "vLLM", "CUDA + CPU")]),
        Machine("server", 1718, spec("RTX A4000 server"),
                [spec("Threadripper PRO 3975WX"), spec("192 GB RAM"), pub("2 × RTX A4000 (16 GB)")],
                # vllm-rtx-a4000/README.md, configurations 3 (Qwen3.8-27B with HyperQwen) and 2 (Gemma 4 26B-A4B);
                # Qwen4-35B-A3B: vllm-rtx-a4000-hyperqwen-qwen4/README.md, the default tp2-embedding variant (HyperQwen,
                # NVFP4 KV cache, chat as the generation test is not valid with MTP; since 2026-12-18 with the n-gram
                # table on the SSD with the threaded reader: chat 234 t/s, a 6.4k-token code prompt 4321 t/s; in memory
                # 230 and 4752 t/s);
                # benchmark/results/big-machine.jsonl: 6.4k-token prompt (depth test).
                # Embedding models (vllm-rtx-a4000/README.md, Embedding models, 2026-12-15), next to Qwen4, with
                # bench_http.py --tests embedding --embed-texts 64 --embed-tokens 500 as on the Radeon VII (no
                # generation: an en dash; "k" for thousands, to fit): EmbeddingGemma 2 as one copy per GPU
                # (config-embedding-dp2-gemma2.yaml) 125002-125974 t/s, Qwen3-Embedding-4B with its layers in RAM
                # 8704-8869 t/s. Qwen3-VL-Embedding-2B, the default with Qwen3-VL-Reranker-2B since 2026-12-17, with its
                # weights in RAM: 14819 t/s (vllm-rtx-a4000-hyperqwen-qwen4/README.md).
                # Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview): vllm-rtx-a4000-mistral5/README.md, TP 2 with 65
                # experts per block on each GPU on average (128 in the first blocks) that follow the conversation, all
                # in RAM, 1M tokens of context, next to the VL servers
                # (2026-12-19, the CPU servers sharing their jobs, experts in the fast part of the RAM, started
                # before the block's mixer, 2-3 drafts: chat 117-120 t/s; 2026-12-20, with a faster CPU
                # kernel: chat 123 t/s, 6.4k-token prompt 2772 t/s, up to 4 requests at once; 2026-12-21, the hot
                # experts next to the mixer and more layers in int8: chat 126 t/s, 2778 t/s; later that day, with the
                # image of e73c230 (also the RTX 3090's order of the prefetch) and the hot experts per block by the
                # routers' spread: chat 135 t/s, 2799 t/s; 2026-12-22, all-reduces
                # written into the other GPU's memory, expandable segments and 61 experts per block: chat 150 t/s,
                # 2859 t/s; 2026-12-23, the all-reduces of prompts through the copy engines, the experts' sum next to
                # the mixer and 65 experts per block: chat 155 t/s, 2894 t/s).
                [
                    ("", "PaperQA2 RAG", "", ""),
                    (vllm, "Mistral 5 Nano", "155", "2894"),
                    (vllm, "Qwen4-35B-A3B", "234", "4321"),
                    (vllm, "Qwen3.8-27B", "102", "1449"),
                    (vllm, gemma_moe, "254", "4760"),
                    (vllm, "Qwen3-VL-Embedding-2B", "–", "14.8k"),
                    (vllm, "Qwen3-VL-Reranker-2B", "–", "16k"),
                    (vllm, "Qwen3-Embedding-4B", "–", "8.9k"),
                    (vllm, "EmbeddingGemma 2", "–", "126k")
                ],
                ["ubuntu.svg"], [(vllm, "vLLM", "CUDA (2 GPUs)")]),
    ]


def main() -> None:
    """Generate the figures of the structure with and without the specifications, and those of the models."""
    ranking = read_models()
    for index, out in EVOLUTION.items():
        out.write_text(render_html(figure(ranking, index), title(index), out.stem), encoding="utf-8")
        print(f"Wrote {out} ({out.stat().st_size / 1024:.0f} KiB)")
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
