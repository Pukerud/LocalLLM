#!/bin/bash
# Isolated CPU-only source/build phase. No installers, sudo, model launch or lifecycle actions.
set -euo pipefail
umask 077
[[ $(id -u) == 1000 && $HOME == /home/user && -v CUDA_VISIBLE_DEVICES && -z $CUDA_VISIBLE_DEVICES ]]
root=$HOME/.local/share/localllm-strata/runtimes/0.1.73-q4lite-20261204
cmake=$HOME/.local/share/localllm-strata/runtimes/orca-q4_k_s-0.1.39/tools/cmake-3.31.6/cmake/data/bin/cmake
cuda=/usr/local/cuda-12.9
pin=ac85058cad203cbd5aa2ea726fe2156a162eb0ef
[[ -d $root && ! -L $root && -O $root && -x $cmake && -x $cuda/bin/nvcc ]]
[[ $(df --output=avail -B1 "$root" | tail -1) -gt 120000000000 ]]
cd "$root"
exec 9>source-build.lock
flock -n 9
jobs=${1:-3}
[[ $jobs =~ ^[1234]$ ]]
if [[ ! -d source/.git ]]; then git init -q source; fi
cd source
if ! git cat-file -e "$pin^{commit}" 2>/dev/null; then
    git -c http.version=HTTP/1.1 -c fetch.fsckObjects=true fetch --depth=1 --no-tags https://github.com/saatvik-viniak/Strata.git "$pin"
fi
if ! git rev-parse --verify HEAD >/dev/null 2>&1; then git checkout --detach "$pin"; fi
[[ $(git rev-parse HEAD) == "$pin" ]]
[[ $(git status --porcelain --untracked-files=no -- engine terminal/tools/vision) == '' ]]
printf 'Pinned source: %s\n' "$pin"
"$cmake" --version
"$cmake" -S engine -B "$root/build-sm86" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER="$cuda/bin/nvcc" -DCUDAToolkit_ROOT="$cuda" \
    -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_ARCHITECTURES=86-real -DSTRATA_ENABLE_CUDA=ON \
    -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_PORTABLE=ON -DSTRATA_BUILD_TESTS=OFF \
    -DSTRATA_BUILD_INKLING=OFF -DSTRATA_BUILD_INKLING2=OFF -DSTRATA_BUILD_HY4=OFF -DSTRATA_BUILD_LING32=OFF
"$cmake" -S terminal/tools/vision -B "$root/build-vision-cpu" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=ON
"$cmake" --build "$root/build-vision-cpu" --target strata-vision -j "$jobs"
"$cmake" --build "$root/build-sm86" --target strata -j "$jobs"
# These informational paths terminate before CUDA startup; no model is supplied.
export LD_LIBRARY_PATH=$cuda/lib64
"$root/build-sm86/strata" --version
[[ $("$root/build-sm86/strata" --geometry) == q4_lite ]]
printf 'Native build complete (CPU only).\n'
