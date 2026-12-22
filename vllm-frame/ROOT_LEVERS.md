# Root-only levers of the Steam Frame (to test)

Settings that could make vLLM on the Steam Frame faster or more efficient but need root, so they were not tried by the
agents that tuned this configuration. Each section says what to change, how to undo it, what it could gain (from
measurements without root) and how to measure it. Written on 2026-12-15 for Qwen4-35B-A3B
([vllm-qwen4.container](vllm-qwen4.container)); the same applies to Gemma ([vllm.container](vllm.container)).

All of these are lost at a reboot except the fan's drop-in (section 1), and none changes the repository's
configuration. Measure each one alone, alternating with the default on the same day (A, B, A, B), with
[power_sample.sh](power_sample.sh) running for the energy, clocks and temperatures:

```sh
~/Git/agx-ai/vllm-frame/power_sample.sh /tmp/power-A1.txt 1 &
uv run -m agx_ai.benchmark.bench_http --url http://localhost:8000 --no-embedding --tests chat edit prompt depth \
  --repeat 1 --depth 16000 --label "agx-frame, Qwen4-35B-A3B, <lever> A1"
kill %1
```

The figures to compare: t/s of each test, the device's power (`vph`) and so J per token, the hottest CPU (`tC7`) and the
clocks (`f2`, `f5`, `f7`; the compute threads are on CPUs 3-7: policy 2 = CPUs 2-4, A720 up to 3.15 GHz; policy 5 = CPUs
5-6, A720 up to 2.96 GHz; policy 7 = the X4, up to 3.05 GHz).

## 1. A higher fan cap

**Why:** during prompts the CPU reaches 95 °C within ~6 s with the fan at its cap and loses ~6 % of its clock
([changelog](changelog.md#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14)). Decoding, bound by the memory and the
SSD, runs at 85-86 °C with `wfe` and is not throttled, so it would gain little. **Expected:** prompts up to ~6 % faster
(less if the heat sink, not the airflow, limits), for more fan noise and a few hundred mW of fan power.

Valve's `deckard-fan-control.service` runs `/usr/share/deckard-fan-control/fancontrol.py`, which reads
`deckard-config.yaml` **from its own directory**, and caps the PWM (`pwm1` of the hwmon `slg4ax46073v`; 30 at idle) at
`fan_max_speed: 55`. `/usr` is read-only on SteamOS and replaced by updates, so run a copy from `/etc` with a systemd
drop-in:

```sh
sudo mkdir -p /etc/agx-fan-control
sudo cp /usr/share/deckard-fan-control/{fancontrol.py,PID.py,deckard-config.yaml} /etc/agx-fan-control/
sudo sed -i 's/^fan_max_speed: 55/fan_max_speed: 75/' /etc/agx-fan-control/deckard-config.yaml
sudo mkdir -p /etc/systemd/system/deckard-fan-control.service.d
sudo tee /etc/systemd/system/deckard-fan-control.service.d/agx.conf <<'EOF'
[Service]
ExecStart=
ExecStart=/etc/agx-fan-control/fancontrol.py --run
ExecStopPost=
ExecStopPost=/etc/agx-fan-control/fancontrol.py --stop
EOF
sudo systemctl daemon-reload && sudo systemctl restart deckard-fan-control
journalctl -u deckard-fan-control -n 20   # no errors; then watch the "pwm" column of power_sample.sh under load
```

Undo: `sudo rm -r /etc/systemd/system/deckard-fan-control.service.d /etc/agx-fan-control && sudo systemctl
daemon-reload && sudo systemctl restart deckard-fan-control`. Check after each SteamOS update whether Valve's script
changed (`diff /usr/share/deckard-fan-control/fancontrol.py /etc/agx-fan-control/`); the copy would otherwise stay on
the old one. Things to find out first: the PWM's scale (`pwm1`'s maximum; 0-100 if it is a percentage) and the fan's rpm
at 55 and at the new cap (`fan1_input`), and whether the noise is acceptable while the headset is worn. Try 65, 75 and
the maximum; a lower `fan_min_speed` is not needed (idle is unchanged).

**Measure:** `prompt` and `depth 16000` (the heat-bound tests) and chat; compare `tC7` and the clocks `f2`/`f5`/`f7`
during the prompts. If the clocks no longer drop and the prompts are not faster, the GPU's half of the pipeline limits
them, not the CPU.

## 2. Lower maximum clocks of the A720s while decoding

**Why:** decoding is memory-bound: a step reads ~2 GB at ~20 GB/s on average, the streaming stages run at 27-37 GB/s
and two cores already reach the cluster's 42-43 GB/s
([changelog](changelog.md#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14)). The clocks gave back at most 1-2 % of
speed when `wfe` removed the throttling, so lower clocks may cost little speed for less power (voltage falls with the
clock). **Expected:** a few percent less energy per token in chat and edits at ~the same t/s; prompts, which are bound
by the CPU's arithmetic and the GPU, would be slower with a static cap.

The governor is `schedutil`; write `scaling_max_freq` (kHz, one of `scaling_available_frequencies`):

```sh
P=/sys/devices/system/cpu/cpufreq
cat $P/policy{2,5,7}/scaling_max_freq            # the defaults: 3148800, 2956800, 3052800
echo 2438400 | sudo tee $P/policy2/scaling_max_freq $P/policy5/scaling_max_freq
# undo:
echo 3148800 | sudo tee $P/policy2/scaling_max_freq; echo 2956800 | sudo tee $P/policy5/scaling_max_freq
```

Try e.g. 2.44 GHz and 2.04 GHz for both A720 policies (the X4, policy 7, does the most work per thread; cap it in a
separate test, e.g. 2.50 GHz). **Measure:** chat and edit (t/s and J per token from `vph`), then prompt and depth to see
what a static cap costs there. If decoding keeps its speed at a lower clock, the next step is to switch the cap with
the server's state, e.g. a small root daemon that sets the cap while the engine is decoding and lifts it for prompts
(it could tell them apart from the server's `/metrics`: `vllm:num_requests_running` and the prompt tokens' counter),
or the `schedutil` rate limits (`$P/policy*/schedutil/rate_limit_us`).

Alternatively, a higher `ondemand`/`schedutil` responsiveness is not expected to help: the clocks already stay at
0.94-1.00 of the maximum under load.

## 3. The GPU's minimum clock and autosuspend delay

Already scripted: [gpu_power.sh](gpu_power.sh) raises the Adreno's minimum clock (default 231 MHz) and its runtime-PM
autosuspend delay (66 ms), so that the GPU does not power down between decoding steps. Needed by:

- the lm_head on the GPU and the CPU together during decoding (`FRAME_VK_GEMV_MIN_MB=64`, commented out in the units):
  at most ~2-3 ms of a ~100-130 ms step (~2-3 %), Gemma ([changelog](changelog.md#the-lm_head-on-the-gpu-2026-12-03)) and
  Qwen4 ([changelog](changelog.md#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14));
- probably the first prompt chunk after an idle period (the GPU resumes at 231 MHz), and the GPU share of the
  experts in prompts: not measured.

```sh
sudo ~/Git/agx-ai/vllm-frame/gpu_power.sh            # 578 MHz, 500 ms; or: gpu_power.sh 903 1000
sudo ~/Git/agx-ai/vllm-frame/gpu_power.sh --restore
```

**Measure:** chat and edit with `FRAME_VK_GEMV_MIN_MB=64` (edit the unit, `systemctl --user daemon-reload && systemctl
--user restart vllm-qwen4`) against without, both with `gpu_power.sh`, and the device's power at idle between requests
(the trade-off is the GPU's power while it stays awake).

## 4. The UFS controller's clock

**Why:** the SSD's reads of uncached experts cost decoding ~13 ms per token, nearly all single experts' transfer time
(~500 us each; [TODO](TODO.md), item 4). The UFS host controller scales its clock with `simple_ondemand`
(`/sys/class/devfreq/1d84000.ufshc`: 100, 201.5 or 403 MHz; readable without root). Under the server's load it is at
403 MHz most of the time, but it changed its clock ~26 000 times since boot (`trans_stat`), and a read that arrives
after a quiet period may start at 100 MHz. **Expected:** small (at most a part of the 13 ms), more likely in chat
(sporadic reads) than in prompts (continuous reads); costs some power of the UFS link while idle.

```sh
D=/sys/class/devfreq/1d84000.ufshc
cat $D/min_freq $D/trans_stat
echo 403000000 | sudo tee $D/min_freq
echo 100000000 | sudo tee $D/min_freq    # undo
```

**Measure:** chat and edit (the SSD waits show in the decoding ops' timers, `FRAME_QWEN4_DEBUG_TIMING=1`: the "wait" of `moe_experts_cached`, if needed), and
`bench_ssd_read.c`'s latency of single 1.5 MB reads after 10-100 ms of idle, with and without.

## 5. For the occasional slow mode of prompts

Not a lever: in one run in four of the full benchmark, long prompts were 15-25 % slower, also in layers outside the
experts ([TODO](TODO.md), item 6). These need **no** root on this device (checked on 2026-12-15:
`perf_event_paranoid` is 0, and the user can read the interconnect's debugfs):

- `perf stat -a -e cycles,instructions -I 1000` during the benchmark, for the cores' instructions per cycle (a drop
  with the same clocks would mean competition for the memory bus);
- `/sys/kernel/debug/interconnect/interconnect_summary`, line `ebi@interconnect-1`: the DDR's aggregated bandwidth
  votes (avg, peak in kB/s), which would show the memory bus held at a lower level;
- `power_sample.sh` (clocks, temperatures, GPU clock) and `/proc/vmstat` (page cache refaults, `pgmajfault`).

With root, the GPU's busy share from the `msm` driver's debugfs (`/sys/kernel/debug/dri/*/`) would show other GPU work
(SteamVR's compositor).
