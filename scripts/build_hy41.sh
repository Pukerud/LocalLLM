#!/usr/bin/env bash
# Build the Hy4.1-only runtime as the ordinary operator, without using any GPUs.
set -euo pipefail
umask 077
[[ $EUID == 1000 ]] || { echo 'Build as the inference operator, not root.' >&2; exit 1; }
export CUDA_VISIBLE_DEVICES='' PATH="/usr/local/cuda-12.9/bin:$PATH"
patch=$(realpath "$(dirname "$0")/hy41-pool.patch")
work=/home/user/.local/share/localllm-hy41-20261228
commit=5f73971935fcf0c8a5fbd422d6423b9213c26948
mkdir -p "$work"
cd "$work"
if [[ ! -e llama.cpp ]]; then
    git init -q llama.cpp
    git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$commit"
    git -C llama.cpp checkout -q --detach FETCH_HEAD
fi
[[ $(git -C llama.cpp rev-parse HEAD) == "$commit" ]]
[[ $(sha256sum < "$patch" | cut -d' ' -f1) == 475ac99f85665bbe9125379f6f693b1b1c0c2536835f71209ec14d7483574156 ]]
if [[ -z $(git -C llama.cpp status --porcelain) ]]; then
    git -C llama.cpp apply "$patch"
fi
[[ $(git -C llama.cpp status --porcelain) == ' M src/models/hy-v4-flash.cpp' ]]
[[ $(git -C llama.cpp hash-object src/models/hy-v4-flash.cpp) == 4cac978a1fc3792e6fa4df5523df2cfcff8cce03 ]]
curl -fsSL --retry 3 -o ui.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b13759/llama-b13759-ui.tar.gz
echo 'd81a63e4186ca045dab36f3bf68253563ac1329cd1b6b37e5df28c8776055e96  ui.tar.gz' | sha256sum -c -
mkdir -p llama.cpp/ui/apps/chat/dist
tar xzf ui.tar.gz --strip-components=1 -C llama.cpp/ui/apps/chat/dist
test -s llama.cpp/ui/apps/chat/dist/index.html
cmake -G Ninja -S llama.cpp -B build -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
    -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.9/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=86-real \
    -DGGML_CUDA=ON -DGGML_CUDA_NO_PEER_COPY=ON -DGGML_CUDA_NCCL=OFF -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --target llama-server --parallel 5
build/bin/llama-server --version
