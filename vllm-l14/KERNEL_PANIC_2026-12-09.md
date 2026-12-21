# Kernel panic in i915 during a vLLM benchmark (2026-12-09)

The ThinkPad L14 Gen 5 froze with a black screen and a blinking Caps Lock light while vLLM was generating on its iGPU.

- **What crashed:** the i915 graphics driver, in `signal_irq_work()`, the interrupt work that handles finished GPU
  requests. It called a function pointer that did not point to any code.
- **Probable cause:** a use-after-free of GPU requests in i915, for which a patch was proposed in August 2026.
  This is likely but not proven.
- **Trigger:** the GPU load of the benchmark. Programs outside the kernel should not be able to cause this, so it is a
  driver bug, whatever vLLM or its kernels did.
- **Status:** not fixed in i915: the installed kernel was the newest that Ubuntu offered. Since 2026-12-10, the laptop
  runs the xe driver, with no panic in a night of the same benchmarks
  ([README.md](changelog.md#the-xe-driver-and-mtp-2026-12-10)).

## System

| | |
|---|---|
| Computer | Lenovo ThinkPad L14 Gen 5, Intel Core Ultra 5 125U, 32 GB of DDR5-5600 |
| GPU | Intel Graphics (Meteor Lake-U, Xe-LPG, PCI ID 8086:7d45, revision 08) |
| Kernel | Ubuntu 26.04.1, 7.0.0-48-generic, not tainted |
| GPU driver | i915 with GuC submission, GuC firmware 70.53.0 |
| In the container | intel-opencl-icd and libze-intel-gpu1 26.31.39395.16, libze1 1.32.0, libigc2 2.40.16 |
| Workload | vLLM (the qwen4 tag of [`../vllm-intel`](../vllm-intel/README.md)), Qwen4-35B-A3B with MTP 2 |
| Settings | `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, `VLLM_XPU_OCL_WAIT_EVERY_ALL=64` (a host wait every 64 OpenCL launches) |

## Timeline

Local time (UTC+2).

| Time | Event |
|---|---|
| 12-08 23:07, 23:28, 23:52 | Three MTP test servers hang: 41, 38 and 40 "Fence expiration time out" messages of i915 |
| 12-09 00:35:53 | The last test server starts, with a host wait every 64 launches |
| 00:39-00:53 | 17 requests of the benchmark (chat, code context) complete |
| 00:53:41 | The edit test starts: ~14.3 tokens/s, all drafts accepted |
| 00:54:51 | The last log line of the server, still generating normally |
| 00:55:04 | Page fault in `signal_irq_work()` on CPU 9, 1.2 s later "Kernel panic - not syncing: Fatal exception in interrupt" |
| 14:12 | Restart; systemd saves the panic dump from the EFI variables to `/var/lib/systemd/pstore` |

No fence timeout, GPU hang or GPU reset was logged for the last server, and none in the 63 minutes before the panic.
The journal on the disk ends 16 s before the panic without an error; only pstore has the crash.

## The crash

Excerpt of the dump:

```text
BUG: unable to handle page fault for address: ffffffffc33fe760
#PF: supervisor instruction fetch in kernel mode
#PF: error_code(0x0010) - not-present page
Oops: Oops: 0010 [#1] SMP NOPTI
CPU: 9 UID: 0 PID: 0 Comm: swapper/9 Not tainted 7.0.0-48-generic #48-Ubuntu PREEMPT(lazy)
RIP: 0010:0xffffffffc33fe760
RAX: ffffffffc33fe760 RBX: ffffd271c0370f50 RCX: 0000000000000000
RDX: 0000000000000000 RSI: ffff8e6a86c60630 RDI: ffff8e6b3b46f700
R10: 0000000000000000 R11: 0000000000000000 R12: ffff8e6b3b46f780
R13: ffff8e6b3b46f700 R14: 0000000000000000 R15: ffff8e6a86c605d8
Call Trace:
 <IRQ>
 ? signal_irq_work+0x2fa/0x5d0 [i915]
 irq_work_run_list+0x60/0xb0
 irq_work_run+0x18/0x60
 __sysvec_irq_work+0x20/0x100
 sysvec_irq_work+0x9a/0xd0
 </IRQ>
 cpuidle_enter_state+0xca/0x700
Kernel panic - not syncing: Fatal exception in interrupt
```

The CPU was idle, and the interrupt work ran on it. The instruction pointer equals RAX, so the crash was an indirect
call through RAX. The code before the return address `signal_irq_work+0x2fa` in the installed `i915.ko`:

```text
mov    -0x30(%r12),%rax     # rq->engine (r12 = rq + 0x80, so rq + 0x50)
lea    -0x80(%r12),%r13     # rq
mov    0x90(%rax),%rax      # engine->sched_engine
mov    0xc8(%rax),%rax      # sched_engine->retire_inflight_request_prio
test   %rax,%rax
je     signal_irq_work+0x2fa
mov    %r13,%rdi
call   *%rax                # through a retpoline
```

The offsets match the kernel's type information (BTF): `i915_request.engine` 0x50, `intel_engine_cs.sched_engine` 0x90
and `i915_sched_engine.retire_inflight_request_prio` 0xc8. So the failing call is

```c
rq->engine->sched_engine->retire_inflight_request_prio(rq);
```

With GuC submission, the pointer should be `guc_retire_inflight_request_prio`. The engine and its scheduler normally
live as long as the driver, so a wrong value there suggests that the request (`rq`) was no longer valid, or that
something had overwritten one of the three objects.

## Probable cause

Maarten Lankhorst's patch
["drm/i915/gt: Use signalers_lock to prevent starvation of irq_work"](https://ratatoskr.run/stable/2026/08/17444652/t)
(2026-08-21, for v5.12 and later) describes a use-after-free in this function: its loop may drop the last reference to
a request, whose memory can be reused before the loop reads the next list entry from it. The function would then
continue with wrong requests. The page shows an open review question and no merge. The changelog of the installed kernel
does not mention the patch.

A FreeBSD report,
["RCU use-after-free in signal_irq_work() during GPU-hang recovery"](https://github.com/freebsd/drm-kmod/issues/489),
has a crash on Meteor Lake inside `guc_retire_inflight_request_prio`, the function that should have been called here.
Its cause depends on how FreeBSD runs interrupt work, and it followed a GPU hang, so it is related but probably not the
same bug.

**For this cause:** the same function, an invalid object reached from a request, and a workload with many short
requests. **Missing:** the memory of the request was not saved, so the reuse itself is not visible.

## Other causes considered

| Cause | Assessment |
|---|---|
| Faulty RAM | Unlikely, not excluded. The lowest 12 bits of the address are 0x760, and those of the expected function 0x260: two bits differ, not one. No memory test was run |
| Other hardware errors | No machine check or memory error in the logs |
| Out of memory | No out-of-memory kill in the kernel log of that evening |
| Overheating | No thermal message. The CPU runs at 92-99 °C in these benchmarks, as in earlier ones without a panic |
| The preceding GPU hangs | Possible. They ended more than an hour before and their processes were gone, but the driver was not reloaded |
| MTP or the OpenCL C kernels | Not the bug itself. MTP and the host wait every 64 launches probably split the work into more requests, which gives a race more chances |

## The GPU hangs are a separate problem

In the hangs, a GPU kernel or a fence never completed, and the engine waited forever. The kernel stayed up. They are
not specific to MTP or to vLLM: the journal has the same "Fence expiration time out" messages of OpenVINO Model Server
(2026-11-25, 11-26 and 11-30), llama.cpp (2026-11-26) and vLLM (2026-12-04 and 12-06).

**Update (2026-12-10):** the MTP hangs also occurred with the xe driver. They came from vLLM's second queue for the
copies of the results, and stopped when the copies moved to the main queue
([README.md](changelog.md#the-gpu-hangs-a-second-queue)). The cause of the other programs' fence timeouts is not known.

## The xe driver

The xe driver does not have the code that crashed. It supports this GPU (8086:7d45) only if it is requested with these
kernel parameters:

```text
i915.force_probe=!7d45 xe.force_probe=7d45
```

For one boot, add them in GRUB's editor (`e`) to the end of the line that starts with `linux`. Removing them restores
i915. The plan for testing xe was:

1. `lspci -nnk -s 00:02.0` shows `Kernel driver in use: xe`, and the display, external monitors and suspend work.
2. The configuration without MTP: correct output, and the speed and memory against i915
   ([README.md](changelog.md#further-optimizations-of-qwen4-35b-a3b-2026-12-07-to-2026-12-08)).
3. MTP 2 with no additional host waits (`VLLM_XPU_OCL_WAIT_EVERY_ALL=0`), which hung within a few requests on i915.
4. The full benchmark, and then 1 and 3 drafted tokens.

**Result (2026-12-10):** without MTP, the output is correct and generation is 1.2-1.3 times as fast under sustained
load as with i915. MTP hung on xe too until the fix above, and then passed the full benchmarks with 1, 2 and 3 drafted
tokens. xe logged three resets of the copy engine ("Engine memory CAT error"), probably when hung servers were killed,
and none since the fix. External monitors and suspend were not tested by these benchmarks.

Long GPU loads on i915 can cause the panic again. If it returns, compare the new dump in
`/var/lib/systemd/pstore` (readable by root) with this one: the same function confirms the driver bug, and crashes in
unrelated places would point to the RAM.
