#!/usr/bin/env bash
# Private CPU-only development host. A build is not a package or a launch permission.
set -euo pipefail
umask 077
[[ $# == 2 && $(id -u) == 1000 && $(id -g) == 1000 && ${CUDA_VISIBLE_DEVICES-UNSET} == '' &&
   ${NVIDIA_VISIBLE_DEVICES-} == void && ! -e $2 && ! -L $2 ]]
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
repo=$(realpath -e "$1")
workspace=$(realpath -m "$2")
[[ $CXX == /* && $CUDA_HOME == /* && $($CXX -dumpfullversion) == 11.2.0 ]]
[[ $(sha256sum "$CUDA_HOME/bin/nvcc" | cut -d' ' -f1) == df9974db233a0b7a6c6d59c0e5d74e011566104098bcb3553495ff1b95bdeaf6 ]]
[[ $(sha256sum "$CUDA_HOME/bin/cuobjdump" | cut -d' ' -f1) == 5a26d5abd391fb60e1d95f8d3d15d3467bd9515c496e187f1b1cbec225f67d9c ]]
export PYTHONDONTWRITEBYTECODE=1 GIT_NO_LAZY_FETCH=1 GIT_TERMINAL_PROMPT=0 LC_ALL=C
unset LIBRARY_PATH
low() { ionice -c3 nice -n 15 "$@"; }
mkdir -m 700 "$workspace"
low python3 -B "$here/source.py" "$repo" "$workspace/tree"
low cmake -G Ninja -S "$workspace/tree/engine" -B "$workspace/build" \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_BUILD_HY4_FLASH=ON -DSTRATA_BUILD_HY4=OFF \
    -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_INKLING=OFF -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_BUILD_TESTS=OFF -DCMAKE_CUDA_ARCHITECTURES=86-real -DCUDAToolkit_ROOT="$CUDA_HOME" \
    -DCMAKE_CUDA_HOST_COMPILER="$CXX" -DCMAKE_CUDA_COMPILER="$CUDA_HOME/bin/nvcc" \
    -DSTRATA_PORTABLE=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    '-DCMAKE_INSTALL_RPATH=$ORIGIN' -DCMAKE_EXE_LINKER_FLAGS=-static-libstdc++
low timeout 3600 ninja -C "$workspace/build" -j4 strata-hy4
echo COMBINED_COMPILE_COMPLETE
