#!/usr/bin/env bash
# Private build directory on a separate, CUDA-hidden Linux development host only.
set -euo pipefail
umask 077
[[ $# == 4 && $(id -u) == 1000 && $(id -g) == 1000 && ${CUDA_VISIBLE_DEVICES-UNSET} == '' &&
   ${NVIDIA_VISIBLE_DEVICES-} == void && ! -e $3 && ! -L $3 && ! -e $4 && ! -L $4 ]] || {
    echo 'Need GPU-hidden UID/GID 1000, upstream Git repo, GCSA header, new workspace and new output' >&2
    exit 2
}
kit=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(realpath -e "$1")
header=$(realpath -e "$2")
workspace=$(realpath -m "$3")
output=$(realpath -m "$4")
: "${CXX:?use the pinned GCC 11.2 g++ wrapper}" "${CUDA_HOME:?use the private CUDA 12.9 SDK}"
[[ $CXX == /* && $CUDA_HOME == /* && $($CXX -dumpfullversion) == 11.2.0 ]]
"$CUDA_HOME/bin/nvcc" --version | grep -q 'V12.9.86'
[[ -x $CUDA_HOME/bin/cuobjdump ]]
export PYTHONDONTWRITEBYTECODE=1 GIT_NO_LAZY_FETCH=1 GIT_TERMINAL_PROMPT=0
unset LIBRARY_PATH
low() { ionice -c3 nice -n 15 "$@"; }
mkdir -m 700 "$workspace"
low python3 -B "$kit/bundle.py" source "$repo" "$workspace/tree"
low cmake -G Ninja -S "$workspace/tree/engine" -B "$workspace/build" \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_BUILD_HY4=OFF \
    -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86-real -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DSTRATA_PORTABLE=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++
low timeout 3600 ninja -C "$workspace/build" -j4 strata-hy4
low python3 -B "$kit/bundle.py" bundle "$repo" "$workspace/tree" "$workspace/build" "$header" "$output"
