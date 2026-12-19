# TODO

- Test the shared code of 2026-12-19 (`../vllm-rtx3090-nemochonk/README.md`, "Kernels, part 3"), which was only run on one
  GPU: the cold experts sent before the mixer (which should also hide most of the wait in the profile), the new kernels
  and the second staging pool (~260 MB more VRAM per GPU, ~100 MB less from the router). Then turn on `NEMOCHONK_ADAPT` (the
  experts in the VRAM follow the conversation; ~10 GiB more RAM, so check `mem_limit`) and `NEMOCHONK_KV_VRAM` (306 MB per
  GPU), both off in `docker-compose.yml` until then.

- The two GPUs' CPU servers each compute only their own GPU's cold experts, and the all-reduce after each MoE block
  waits for the slower one: ~41 µs per block instead of ~5 (the profile in README.md), ~1.2 ms per step. Cold experts
  in shared memory that both servers can read, and each step's cold experts split evenly between them (by count and
  tokens, decided identically on both GPUs from the replicated router output), would remove most of it. A simulation
  from the usage corpus gave ~14 % fewer experts on the slower server.
- The CPU's share is partly compute: experts used by 2 of 3 tokens took ~30 % longer in `bench_server.cpp`. w1's rows
  are read whole for every token (only w2's zero rows are skipped).
- Re-rank the experts from more usage, checked out of sample (rank on some conversations, measure the coverage on
  others: `usage/corpus-2026-12-18.npz` has only the sums, so record the usage per conversation with
  `NEMOCHONK_USAGE`). `rankings.json` is shared with `../vllm-rtx3090-nemochonk`.
- The top-k with the gathered threshold bin falls back to full reads when more than 32768 positions fall into the
  first pass's bin (0.70x then, in a test with all scores in one quarter-octave): count how often real rows overflow.
- The int8 GEMVs with few programs (N = 3072: 96 programs on 48 SMs) below the bandwidth: narrower tiles or split-K.
- Prompts with the VL servers busy: their layers are streamed over the same PCIe links as the experts (a 300k-token
  prompt at 499 instead of 1040 t/s while both got texts without a pause).
- Images: the vision tower (1.6 GiB, split by TP) on the CPU or streamed from RAM, as on the RTX 3090.
- The quality measurement with the whole vocabulary and more text (the top 20 of 1641 tokens so far).
- Whether the socket's ~90 GB/s is capped by the mixed DIMMs (4 x 32 GB and 4 x 16 GB); it does not limit the two
  servers now (~83 GB/s together).
- Everything in the TODO of `../vllm-rtx3090-nemochonk` that applies (drafts by content).
