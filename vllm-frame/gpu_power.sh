#!/bin/sh
# GPU power settings of the Steam Frame (agx-frame) for the lm_head on the GPU (FRAME_VK_GEMV_MIN_MB in
# vllm.container; see changelog.md). Between the speculative steps (~130 ms), the Adreno 750 is idle for longer than its
# runtime-PM autosuspend delay (66 ms), so it powers down and resumes at its lowest clock (231 MHz) for each lm_head
# product. This keeps it powered for a while after each use (AUTOSUSPEND_MS) and raises its lowest clock (MIN_MHZ).
# Both cost power on the headset's battery while the GPU is busy or within AUTOSUSPEND_MS of its last use, not while
# it is idle for longer. The settings are lost at reboot.
#
# usage: sudo ./gpu_power.sh [MIN_MHZ [AUTOSUSPEND_MS]]   (default 578 MHz, 500 ms; MIN_MHZ one of the frequencies
#                                                          of available_frequencies, e.g. 231-903)
#        sudo ./gpu_power.sh --restore                    (the values from before the first change, or the defaults)
#        ./gpu_power.sh --show
set -eu
DEVFREQ=/sys/class/devfreq/3d00000.gpu
POWER=$DEVFREQ/device/power
SAVED=/run/agx-frame-gpu-power.saved
# The defaults of SteamOS's kernel (2026-12-03), if nothing was saved
DEFAULT_MIN_FREQ=231000000
DEFAULT_AUTOSUSPEND_MS=66
DEFAULT_CONTROL=auto

show() {
    echo "min_freq $(cat $DEVFREQ/min_freq), max_freq $(cat $DEVFREQ/max_freq), cur_freq $(cat $DEVFREQ/cur_freq)," \
        "governor $(cat $DEVFREQ/governor)"
    echo "runtime PM: control $(cat $POWER/control), autosuspend_delay_ms $(cat $POWER/autosuspend_delay_ms)," \
        "status $(cat $POWER/runtime_status)"
}

case "${1:-}" in
--show)
    show
    exit 0
    ;;
--restore)
    if [ -f $SAVED ]; then
        # shellcheck disable=SC1090
        . $SAVED
    else
        min_freq=$DEFAULT_MIN_FREQ autosuspend_ms=$DEFAULT_AUTOSUSPEND_MS control=$DEFAULT_CONTROL
    fi
    echo "$min_freq" > $DEVFREQ/min_freq
    echo "$autosuspend_ms" > $POWER/autosuspend_delay_ms
    echo "$control" > $POWER/control
    rm -f $SAVED
    show
    exit 0
    ;;
-h | --help)
    sed -n '2,13p' "$0"
    exit 0
    ;;
esac

MIN_MHZ=${1:-578}
AUTOSUSPEND_MS=${2:-500}
if ! grep -qw "${MIN_MHZ}000000" $DEVFREQ/available_frequencies; then
    echo "MIN_MHZ must be one of (MHz): $(sed 's/000000//g' $DEVFREQ/available_frequencies)" >&2
    exit 1
fi
if [ ! -f $SAVED ]; then
    printf 'min_freq=%s autosuspend_ms=%s control=%s\n' "$(cat $DEVFREQ/min_freq)" \
        "$(cat $POWER/autosuspend_delay_ms)" "$(cat $POWER/control)" > $SAVED
fi
echo "${MIN_MHZ}000000" > $DEVFREQ/min_freq
echo "$AUTOSUSPEND_MS" > $POWER/autosuspend_delay_ms
echo auto > $POWER/control
show
