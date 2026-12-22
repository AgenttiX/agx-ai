# vLLM v0.35.0 keeps a CPU core busy while it waits for the GPU (2026-12-11)

While vLLM v0.35.0 generates text on an NVIDIA GPU, its engine thread uses 100 % of a CPU core to wait for the GPU.
With v0.34.0, the thread slept during this wait.

- **Cause:** v0.35.0 waits with `torch.Event(blocking=True)` instead of `torch.cuda.Event(blocking=True)`. Up to version 2.15,
  PyTorch accepts `blocking` in `torch.Event` but ignores it, so the wait polls instead of sleeping.
- **Effect:** one busy core per engine while generating. The output is correct. On a laptop that cools the CPU and the GPU
  with the same heatpipe, the GPU probably also gets slower (see [Measurements](#measurements)).
- **Affected:** vLLM v0.35.0 and its main branch of 2026-12-11 on CUDA, both with PyTorch 2.14.0.
- **Already known upstream:** fixed in PyTorch 2.16 (released on 2026-12-17; vLLM's main branch still requires 2.14.0 on
  2026-12-22). vLLM has no issue of its own for it, but
  an open pull request describes the same behaviour (see [Upstream](#upstream)).
- **Here:** fixed by [`v0.35.patch`](v0.35.patch) in all images of this repository with vLLM v0.35.0 for CUDA.

## Reproduction

Without vLLM, with PyTorch 2.14.0 and any CUDA GPU. The script starts about a second of work on the GPU, and compares the CPU
time of the waiting process with the elapsed time:

```python
import time

import torch

x = torch.randn(3000, 3000, device="cuda")


def work():
    y = x
    for _ in range(12):
        y = y @ x * 1e-3


for name, mk in (
    ("torch.cuda.Event(blocking=True)", lambda: torch.cuda.Event(blocking=True)),
    ("torch.Event(blocking=True)", lambda: torch.Event(blocking=True)),
    ("torch.Event()", lambda: torch.Event()),
):
    work()
    torch.cuda.synchronize()
    e = mk()
    work()
    e.record()
    w, c = time.perf_counter(), time.process_time()
    e.synchronize()
    w, c = time.perf_counter() - w, time.process_time() - c
    print(f"{name:34} waited {w * 1000:.0f} ms, CPU busy {100 * c / w:.0f} %")
print(torch.__version__)
```

Output on an MX150 with PyTorch 2.14.0+cu126:

```text
torch.cuda.Event(blocking=True)    waited 761 ms, CPU busy 0 %
torch.Event(blocking=True)         waited 768 ms, CPU busy 100 %
torch.Event()                      waited 817 ms, CPU busy 100 %
```

With vLLM: send a long generation request to v0.35.0, and look at the threads of the `VLLM::EngineCore` process with `top -H`.

## Cause

**PyTorch:** the constructor of `torch.Event` reads the argument and drops it
([`torch/csrc/Event.cpp`](https://github.com/pytorch/pytorch/blob/v2.14.0/torch/csrc/Event.cpp#L50-L54) of v2.14.0):

```cpp
  // TODO: blocking and interprocess are not supported yet. To support them, the
  // flag system of c10::Event needs to be refactored. c10::Event should also
  // provide a generic constructor to support blocking and interprocess events.
  (void)blocking;
  (void)interprocess;
```

So the CUDA event is created without `cudaEventBlockingSync`, and `synchronize()` polls. `torch.cuda.Event` has its own constructor,
which sets the flag.

**vLLM:** [#67724](https://github.com/vllm-project/vllm/pull/67724) (merged on 2026-11-17, first released in v0.35.0) replaced
`torch.cuda.Event` by `torch.Event` to support other accelerators. Its description says that the behaviour on CUDA is unchanged,
which is not true of `blocking=True`. The comment above the event still describes the intention:

```python
        # Blocking (sleep) event to avoid busy-polling the accelerator driver lock.
        self.copy_event = torch.Event(blocking=True)
```

The places with `torch.Event(blocking=True)` in vLLM's main branch (commit `81444e56e0`, 2026-12-11):

| File in `vllm/v1/worker/` | Lines | Used for |
|---|---|---|
| `gpu/async_utils.py` | 144, 279, 325 | the results of each step |
| `gpu/spec_decode/utils.py` | 88 | the draft tokens for structured outputs |
| `gpu/spec_decode/adaptive_verification.py` | 277, 292 | adaptive verification (not used here) |
| `mm_encoder_model_runner.py` | 51 | the encoder's inputs (already so in v0.34.0; not used here) |

## Measurements

ThinkPad T480: Core i7-8550U (4 cores), GeForce MX150 (2 GB, Pascal), driver 580.196.11, PyTorch 2.14.0+cu126 with both versions of
vLLM. Model: Gemma 4 E2B QAT with MTP, one request at a time ([`../vllm-t480`](../vllm-t480/changelog.md#vllm-v0350-2026-12-11-to-2026-12-14)).

CPU time while generating for 40 s, as a share of one core:

| | v0.34.0 | v0.35.0 | v0.35.0 with the fix |
|---|---|---|---|
| Engine thread | 34 % | **100 %** | 37 % |
| All processes of the server | 43 % | **102 %** | 45-46 % |

Only generation is affected here: during prompts, the engine thread was at ~100 % of a core with all three.

**Speed.** In alternating runs on a warm laptop, v0.35.0 was slower: chat by 5 %, prompts by 7-12 %. In one such pair, the CPU
was at 72.0 °C instead of 68.3 °C, and the GPU at 1258 MHz instead of 1353 MHz at the same GPU temperature (68.9 °C). With the fix,
v0.35.0 is as fast as v0.34.0 (chat 35.4 against 35.1 t/s).

That the busy core caused this is **likely but not proven**. The run with the fix also had new malloc settings, which were meant for the
vision tower on the CPU and should not matter for text. Single requests were about equally fast with and without the fix.

**On a desktop** (RTX 3090 of agx-z2e, Qwen3.8-27B, measured later on 2026-12-11): the engine took 101 % of a core while
generating without the fix and 14 % with it, at the same speed (91.3 and 91.4 t/s in chat), so there it costs only the power of
one core. Other GPUs were not measured. In vLLM's
pull request #47081 (below), polling also delayed some steps with tensor parallelism on 4 GPUs, with the older V1 model runner.

## Fix

[`v0.35.patch`](v0.35.patch) adds a function to `v1/worker/gpu/async_utils.py`, and uses it in the two places there that v0.35.0 has,
and in `spec_decode/utils.py`:

```python
def blocking_event() -> torch.Event:
    if current_platform.is_cuda_alike():
        return torch.cuda.Event(blocking=True)
    return torch.Event(blocking=True)
```

- Other accelerators keep `torch.Event`, so the purpose of #67724 is preserved.
- vLLM's lint rule forbids new uses of `torch.cuda`. `torch.get_device_module().Event(blocking=True)` passes it and gives the same
  event on CUDA, but cannot replace the function on all platforms: `torch.xpu.Event` of PyTorch 2.14.0 has no `blocking` argument.
- The patch can be dropped once vLLM uses PyTorch 2.16.

## Upstream

| Date | What | Where |
|---|---|---|
| 2026-06-30 | vLLM replaces `torch.cuda.Event` by `torch.Event` for the first time | [vLLM #47140](https://github.com/vllm-project/vllm/pull/47140) |
| 2026-07-03 | It is noticed that `torch.Event` ignores `blocking` on CUDA | [vLLM #47081](https://github.com/vllm-project/vllm/pull/47081#issuecomment-4874967250) |
| 2026-07-06 | The replacement is reverted for this reason | [vLLM #47668](https://github.com/vllm-project/vllm/pull/47668) |
| 2026-07-07 | vLLM starts to use `torch.cuda.Event(blocking=True)` | [vLLM #47081](https://github.com/vllm-project/vllm/pull/47081) |
| 2026-10-06 | `torch.Event` respects `blocking`, in PyTorch's main branch | [PyTorch #189017](https://github.com/pytorch/pytorch/pull/189017) |
| 2026-11-17 | **vLLM replaces the event again**, still with PyTorch 2.14.0 | [vLLM #67724](https://github.com/vllm-project/vllm/pull/67724) |
| 2026-11-30 | A pull request for the Jetson Thor describes the polling (96 % of a core), open | [vLLM #70886](https://github.com/vllm-project/vllm/pull/70886) |
| 2026-12-08 | vLLM v0.35.0 is released with the bug | |
| 2026-12-17 | PyTorch 2.16.0 is released with the fix; vLLM's main branch still requires 2.14.0 (checked on 2026-12-22) | [PyPI](https://pypi.org/project/torch/2.16.0/) |

PyTorch's fix is in 2.16.0, but not in 2.14.1 or 2.15.0. #70886 changes only the Thor, so all other CUDA GPUs keep
polling until vLLM moves to PyTorch 2.16. A search on 2026-12-11 found no issue about it in vLLM's repository.

**What is left to report:** nothing to PyTorch. For vLLM, a short issue could still help, as the fix is small, and a release with
PyTorch 2.16 may take a while. It should name #67724 as the cause and #47668 as the precedent.

**Check when the event sleeps again:** on the Jetson Thor, #70886 found that a sleeping wait returns one step late, so that the tokens
arrive in pairs. A DGX Spark did not have this problem. It was not checked on the GPUs of this repository, where vLLM v0.34.0 already
slept in the same way.
