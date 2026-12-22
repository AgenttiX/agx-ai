# AGENTS.md

Instructions for the vLLM work on this laptop, in addition to those of the [repository](../AGENTS.md).

## Crashes of the engine
This laptop sometimes reads wrong bits from its RAM
([changelog](changelog.md#the-v2-level-zero-adapter-and-the-crash-2026-12-22)), so the engine can crash at any place
without a bug in the code. If the engine crashes with a segfault or another signal, or with an assertion that does
not come back (`!!!!!!! Segfault encountered !!!!!!!` in the container's log, or a new `VLLM::EngineCor` in
`coredumpctl list`):

1. Save the container's log.
2. Report the crash to the user straight away, with the time, the configuration, and the exact command for extracting
   the fault from the core dump, which only root can read. `coredumpctl info PID` gives its path (`Storage`) without
   sudo. Fill in the path and a name, and give the command on one line:

   ```bash
   sudo python3 /home/mika/Git/agx-ai/agx_ai/benchmark/core_fault.py /var/lib/systemd/coredump/core.….zst > /home/mika/Git/agx-ai/dev/fault-PID.txt
   ```

3. Run the benchmark again from its start, discard the results of the crashed run, and continue the work. Do not wait for the user,
   unless further work would delete the dump: systemd deletes the oldest ones when they exceed ~4 GB in total
   (0.4-0.5 GB each, `du -sh /var/lib/systemd/coredump`) or after two weeks.
4. If the same benchmark crashes again at the same place, look for a bug in the code instead.
5. When the user has extracted the fault, look for a pointer with one wrong bit, or a register that differs from the
   memory that it was loaded from: that is the RAM. Otherwise, investigate it as a bug. `dev/` is not in Git: the output may contain
   parts of prompts, so do not commit it.

List the crashes also in the final report. [`ramcheck.c`](../agx_ai/benchmark/ramcheck.c) tests the RAM next to a running model.
Remove this section when the memory has been repaired.
