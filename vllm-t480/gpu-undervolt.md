# Undervolting the MX150 with a clock offset

Instructions for the NVIDIA GeForce MX150 (Pascal GP108, PCI ID 10de:1d10) of the ThinkPad T480, driver 580.196.11 on
Kubuntu 26.04.1 LTS. **Status (2026-12-11): not applied yet.** The scripts were tested at the default clocks only;
how much this chip takes and how much it helps are not known.

## What it does

NVIDIA's Linux driver has no setting for the GPU's voltage, but it has an offset for the clock: with +100 MHz, each
voltage runs 100 MHz faster. Seen the other way, each clock needs less voltage and therefore less power.

That helps here because the GPU is limited by its temperature. The driver holds it at 70 °C by lowering the clock, to
~1200-1350 MHz on average under load instead of the maximum of 1911 MHz
([README](README.md#the-cpus-temperature-limit-and-undervolt-2026-12-10)). With an offset, it should reach a higher
clock at the same heat.

- **Prompts should gain the most**, as they are limited by the GPU's arithmetic.
- **Generation should gain less**: about half of each token is reading the weights from the VRAM, whose clock stays the
  same, and most of the rest is waiting for the CPU.
- As a comparison, the fan at full speed raised the GPU's clock by ~14 % over fan level 7, with prompts +12 % and chat
  +6 % ([README](README.md#the-fan-2026-12-10)), but that also cooled the CPU.

What this GPU does not offer (so guides for other cards do not apply): a limit for the clock (`nvidia-smi -lgc`), a
power limit (`-pl`), a temperature target (`-gtt`), and readings of the voltage and the power.

## Risks

- **Wrong results without a crash.** A chip that is slightly too fast for its voltage miscalculates now and then, and
  the model's answers get worse without any error message. Hence the check in step 3, which compares results bit by
  bit.
- **Crashes.** At a larger offset, the GPU stops responding (`Xid` in the kernel log) and the laptop may freeze. Save your
  work before testing. The iGPU drives the display, so it often stays usable, but only a reboot reliably brings the GPU back.
- **The highest clocks are the most dangerous, not the longest load.** As the clock cannot be capped, the offset also
  raises the maximum: a cool GPU that starts to work may go to 1911 MHz plus the offset. The check therefore pauses
  regularly, and step 5 tests a cold start.
- The offset does not raise the maximum voltage or the 70 °C limit. It is lost at a reboot, so a bad value is not
  permanent until the service of step 6 is installed.

## 1. Prepare

Run everything from the root of the repository. Stop the server, as the check needs the VRAM:

```bash
docker compose -f vllm-t480/docker-compose.yml stop
```

Show the present offsets. Both must be 0:

```bash
python3 vllm-t480/gpu_clock_offset.py
```

```
core: offset +0 (the driver accepts -200 to 1200), now at 139 MHz
memory: offset +0 (the driver accepts -2000 to 2000), now at 405 MHz
```

The large ranges are only what the driver accepts, not what the chip can do.

The driver forgets the offset when no program uses the GPU, unless the persistence daemon runs (it does on this
laptop):

```bash
systemctl is-active nvidia-persistenced
```

## 2. Save the reference at the default clocks

[`gpu_check.py`](gpu_check.py) repeats matrix products, integer arithmetic and copies over most of the VRAM, and
compares every result with a reference. The first run writes that reference, so it must be made **with both offsets at
0**:

```bash
mkdir -p ~/.cache/gpu-check
```

```bash
docker run --rm --gpus all -v "$PWD/vllm-t480:/check:ro" -v ~/.cache/gpu-check:/reference --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest /check/gpu_check.py --reference /reference/reference.json --minutes 10
```

It ends with `NO ERRORS`. Note the times per run, as a comparison for the next steps. After an update of the image,
delete `~/.cache/gpu-check/reference.json` and save a new reference at offset 0, as another version of CUDA may round differently.

## 3. Raise the offset in steps

Start with +50 MHz:

```bash
sudo python3 vllm-t480/gpu_clock_offset.py --core 50
```

Run the check, the same command as before:

```bash
docker run --rm --gpus all -v "$PWD/vllm-t480:/check:ro" -v ~/.cache/gpu-check:/reference --entrypoint python3 ghcr.io/agenttix/agx-ai/vllm-pascal:latest /check/gpu_check.py --reference /reference/reference.json --minutes 10
```

Look for GPU errors in the kernel log (no output is good):

```bash
journalctl -k -b 0 --no-pager | grep -E "NVRM: Xid"
```

To see the clock and the temperature during the check, in a second terminal:

```bash
nvidia-smi --query-gpu=clocks.gr,clocks.mem,temperature.gpu,clocks_event_reasons.active --format=csv -l 2
```

If there are no errors, go on to +100, +125, +150 and so on in steps of 25. Stop at the first error, `Xid`, freeze, or
when the times per run no longer get shorter. The script refuses more than +200 without `--force`; Pascal chips
usually fail somewhere around there, but every chip is different.

**Choose an offset of 50 MHz below the last one without errors**, e.g. +100 if +150 passed and +175 failed. The margin is for
aging, other temperatures and calculations that the check does not cover.

## 4. Go back

At any time:

```bash
sudo python3 vllm-t480/gpu_clock_offset.py --core 0 --memory 0
```

A reboot does the same. After an `Xid` or a freeze, reboot before the next test, even if the GPU seems to work.

## 5. Confirm the chosen offset

1. **A cold start.** Let the laptop idle for 15 minutes, so that the GPU starts at its highest clocks, and run the check
   for a minute (`--minutes 1`). Repeat this a few times.
2. **A long run** of the check on the warm laptop: `--minutes 60`.
3. **A real model.** Gemma 4 E2B runs entirely on the GPU and gave exactly the same log-probabilities even with two versions of
   vLLM, so any difference points to an error of the GPU. Run the retrieval test once at offset 0 and once with the offset:

   ```bash
   CACHE_VOLUME=vllm-t480_vllm-cache DOCKER_ARGS="-e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e TORCH_EXTENSIONS_DIR=/root/.cache/vllm/torch_extensions -e VLLM_DP4A_W4A8=1 -e VLLM_CUDA_CORE_ATTN=1 -e VLLM_DISABLED_KERNELS=MarlinLinearKernel -e VLLM_EXLLAMA_MAX_SCRATCH_MB=128 -e VLLM_EXLLAMA_ROW_CHUNK=50 -e GEMMA4_VISION_DEVICE=cpu -e GEMMA4_VISION_THREADS=4" uv run -m agx_ai.benchmark.vllm.test_server ghcr.io/agenttix/agx-ai/vllm-pascal:latest vllm-t480/config-gemma-4-e2b-qat.yaml llama-cpp/llama-cpp.env
   ```

   ```bash
   uv run -m agx_ai.benchmark.quality_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 8000 --logprobs 20 --label "E2B, GPU offset 0"
   ```

   ```bash
   uv run -m agx_ai.benchmark.quality_http --url http://localhost:9933 --env-file llama-cpp/llama-cpp.env --tests retrieval --depth 8000 --logprobs 20 --label "E2B, GPU offset +100" --reference "E2B, GPU offset 0"
   ```

   The KL divergence has to be exactly 0. The offset can be changed while the server runs. Remove the test server afterwards:

   ```bash
   docker rm -f vllm-test
   ```

4. **The speed** of Qwen4-35B-A3B. Start the normal server, wait until it is healthy, warm the laptop up with one run, and
   then compare offset 0, the offset, the offset and 0 (a warm laptop is up to 16 % slower than a cool one):

   ```bash
   docker compose -f vllm-t480/docker-compose.yml up -d
   ```

   ```bash
   uv run -m agx_ai.benchmark.bench_http --url http://localhost:9931 --env-file llama-cpp/llama-cpp.env --no-embedding --tests chat depth --depth 6400 --timeout 3600 --label "vllm-t480 qwen4-35b-a3b, GPU offset +100"
   ```

Keep the offset only if it is faster: less voltage is of no use by itself if neither the speed nor the fan changes.

## 6. Set it at every boot

Only after step 5. The script is copied, so that the service does not run a file that a normal user can change:

```bash
sudo install -m 755 vllm-t480/gpu_clock_offset.py /usr/local/sbin/gpu-clock-offset
```

Set the chosen value in place of 100 in [`gpu-clock-offset.service`](gpu-clock-offset.service), then install it:

```bash
sudo install -m 644 vllm-t480/gpu-clock-offset.service /etc/systemd/system/gpu-clock-offset.service
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now gpu-clock-offset.service
```

Check it now, after a reboot, and after waking the laptop from sleep. It is not known whether the driver keeps the offset
over sleep, so the service also runs after that:

```bash
python3 vllm-t480/gpu_clock_offset.py
```

To remove it:

```bash
sudo systemctl disable --now gpu-clock-offset.service && sudo python3 vllm-t480/gpu_clock_offset.py --core 0
```

**If the laptop freezes at every boot:** the vLLM container starts by itself and loads the GPU. In the GRUB menu, press `e`,
add `systemd.mask=gpu-clock-offset.service` to the line that starts with `linux`, and boot with Ctrl+X. Then disable the service
as above.

When the offset is in use, note it in the [README](README.md) with the measured speeds, and turn it off first when
investigating crashes or strange answers.

## Optional: the memory clock

Reading the weights from the VRAM takes ~36 of the ~80 ms per token (Qwen4-35B-A3B), at 80-90 % of the bandwidth, so a faster
memory would help generation. But it is an overclock, not an undervolt: the memory gets hotter and shares the
GPU's cooling, so the core may slow down. Try it only after the core's offset is settled, with the same steps:

```bash
sudo python3 vllm-t480/gpu_clock_offset.py --memory 100
```

- According to a [post in NVIDIA's forum](https://forums.developer.nvidia.com/t/overclocking-doesnt-work-on-maxwell-gpus/337911),
  the unit is the data rate, twice the clock that `nvidia-smi` shows, so +100 would give +50 MHz (3004 -> 3054). Check it under load.
- Raise it in steps of 100. GDDR5 can detect transfer errors and repeat the transfer, so too high a clock may show as
  *slower* copies instead of errors: compare the time of `memory` in the check.

## Technical notes

- [`gpu_clock_offset.py`](gpu_clock_offset.py) calls `nvmlDeviceSetGpcClkVfOffset` and `nvmlDeviceSetMemClkVfOffset` of the
  driver's NVML library. They need root, but no X server, `nvidia-settings` or Coolbits.
- NVIDIA's [documentation](https://docs.nvidia.com/deploy/nvml-api/api/group__nvmlDeviceCommands.html) marks both as to be
  deprecated in favour of `nvmlDeviceSetClockOffsets`. They exist in the 580 branch, the last one with Pascal support, so the script
  needs no change for this GPU.
- Under load, the GPU is in the performance state P0 with the memory at its full 3004 MHz.
