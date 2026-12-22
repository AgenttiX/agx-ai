#!/bin/bash
# Samples the Steam Frame's power rails, clocks, temperatures, fan and free memory once per interval (no root needed):
#   power_sample.sh OUTPUT [INTERVAL_S]      (stop it with kill)
# Columns: the rails in mW from the three MAX34417 monitors (apc0: CPUs 0-1 and probably the shared cluster logic,
# apc1: CPUs 5-7, apc2: CPUs 2-4, gfx: the GPU, vph: the whole device behind the battery/charger, s1c/s3c/s6c/bob:
# other supplies), the current clocks of the CPU policies 0/2/5/7 and the GPU in MHz, temperatures in degrees C
# (CPUs 7, 2-6 and the GPU, the heat sink), the fan's rpm and its PWM value (deckard-fan-control limits it to 55), and
# MemAvailable in MB. The rails' values are averages that update every ~2 s (deckard_power_monitor), so sample at 1 s.
# (changelog.md#qwen4-35b-a3b-energy-heat-and-the-ram-bandwidth-2026-12-14)
set -u
out=$1
iv=${2:-1}
hw() { for h in /sys/class/hwmon/hwmon*; do [ "$(cat "$h/name")" = "$1" ] && echo "$h" && return; done; }
tz() { for z in /sys/class/thermal/thermal_zone*; do [ "$(cat "$z/type")" = "$1" ] && echo "$z/temp" && return; done; }
A=$(hw max34417_9_12)  # apc0 apc2 apc1 nsp1
B=$(hw max34417_9_1a)  # gfx nsp2 bob
V=$(hw max34417_9_10)  # vph s1c s3c s6c
F=$(hw slg4ax46073v)
C=/sys/devices/system/cpu/cpufreq
SINK=/sys/bus/iio/devices/iio:device0/in_temp_pcba_at_heat_sink_fins_input
TEMPS=()
for z in cpu7-middle-thermal cpu2-bottom-thermal cpu3-bottom-thermal cpu4-bottom-thermal cpu5-bottom-thermal \
    cpu6-bottom-thermal gpuss-0-thermal; do TEMPS+=("$(tz $z)"); done
echo "t apc0 apc1 apc2 gfx vph s1c s3c s6c bob f0 f2 f5 f7 gpu tC7 tC2 tC3 tC4 tC5 tC6 tG0 sink fan pwm memMB" > "$out"
k() { echo $(($(cat "$1") / 1000)); }
while :; do
  line="$(date +%s.%N | cut -c1-14)"
  for f in $A/power1_input $A/power3_input $A/power2_input $B/power1_input $V/power1_input $V/power2_input \
      $V/power3_input $V/power4_input $B/power3_input $C/policy0/cpuinfo_cur_freq $C/policy2/cpuinfo_cur_freq \
      $C/policy5/cpuinfo_cur_freq $C/policy7/cpuinfo_cur_freq; do line+=" $(k "$f")"; done
  line+=" $(($(cat /sys/class/devfreq/3d00000.gpu/cur_freq) / 1000000))"
  for t in "${TEMPS[@]}" $SINK; do line+=" $(k "$t")"; done
  line+=" $(($(cat "$F/fan1_input") / 2)) $(cat "$F/pwm1")"
  line+=" $(awk '/MemAvailable/{print int($2 / 1024)}' /proc/meminfo)"
  echo "$line" >> "$out"
  sleep "$iv"
done
