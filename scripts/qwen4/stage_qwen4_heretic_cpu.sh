#!/bin/bash
# Bounded CPU-only continuation. This script cannot open a GPU window or grant activation.
set -eu
umask 077
[[ $(id -u) == 1000 && $HOME == /home/user && -v CUDA_VISIBLE_DEVICES && -z $CUDA_VISIBLE_DEVICES ]]
repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
root=$HOME/.local/share/localllm-strata
state=$root/calibration/qwen4-heretic-20261204
python=$root/runtimes/0.1.73-q4lite-20261204/venv/bin/python
[[ -d $state && ! -L $state && -O $state && -x $python ]]
exec 9>"$state/cpu-stage.lock"
flock -n 9
/usr/bin/timeout -k 30 10800 /usr/bin/nice -n 19 /usr/bin/ionice -c 3 \
    /usr/bin/python3 -B "$repo/scripts/run.py" qwen4-fetch --model-only --ranges
/usr/bin/timeout -k 30 2700 /usr/bin/nice -n 19 /usr/bin/ionice -c 3 \
    "$python" -B "$repo/scripts/run.py" qwen4-prepare
