# Muse Glimmer 1.5 30B Uncensored — 19 December 2026

HostLLM **[27]** / stock Hive selector **[15]** · `muse-glimmer-1.5-30b-uncensored`

**Initial handoff:** `q4-p15`, superseded by [single-slot Q8_0](MUSE_GLIMMER_15_Q8_20261219.md) and then [two independent Q8_0 slots](MUSE_GLIMMER_15_DUAL_20261219.md). [Measured results](../../results/muse-glimmer-15-20261219.json) · [Comparison](#results) · [Build](#provenance-and-build)

## Using the profile

On a prepared worker use `./HostLLM.sh`, choose `27` and confirm with `y` after other clients finish and close. The lower-level selector changes only the next-start pointer. An unprepared profile is locked, not a prompt to download or stop anything. Swift stays the installation default. NemoChonk [26], its weights and its separate two-slot, no-MTP runtime remain available.

On a trusted, firewalled LAN open `http://<worker-ip>:8080/` or use the OpenAI-compatible endpoint without an API key. For example:

```bash
curl -N 'http://<worker-ip>:8080/v1/chat/completions' -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b-uncensored","messages":[{"role":"user","content":"What is 9 times 7?"}],"reasoning_effort":"xhigh","stream":true}'
```

Omitting `reasoning_effort` selects **xhigh**. The pinned template renders `low` / `medium` / `high` / `xhigh` as strengths **8 / 32 / 256 / 512**. These are effort levels, not token limits. Explicit client settings can override the default. Server defaults are temperature 1, top-p 0.95, top-k 64 and min-p 0. No server reasoning budget or fixed output cap is imposed. History, images, input, reasoning and answer **share one native 1,048,576-position window**. The 2,048 sliding window in three of every four layers does not replace the full-context layers. No RoPE extension or context shifting.

Use `/health`, `/v1/models`, `/props` and `/metrics`. No writable properties, slots interface or UI MCP proxy. Preserve the build's Origin checks and loopback Host protection; do not treat them as a LAN firewall. Tool calls are data for a validating client, not commands executed by the server.

## Results

**`q4-p15` (Q4_K_M + 15 probabilistic DFlash-2 proposals)** had the highest median at the publisher's recommended temperature 1. It improved sampled generation from **43.99 to 83.75 tokens/s (1.90×)** against the same Q4 target without drafting. Median wall time dropped from 6.016 to 3.296 seconds. This is not 100×. With temperature 0, seven proposals were faster. Across the three sampled streams taken together, seven and fifteen probabilistic proposals were effectively tied at 77.75 and 77.78 end-to-end tokens/s. The fastest setting depends on prompt and sampling.

| Target | Draft method / maximum | Greedy tok/s | Sampled tok/s | Sampled wall | Sampled accepted / drafted |
|---|---|---:|---:|---:|---:|
| Q4_K_M | None | 43.97 | 43.99 | 6.016 s | — |
| Q4_K_M | Greedy / 15 | 72.87 | 74.48 | 3.673 s | 507 / 3,763 |
| Q4_K_M | Probabilistic / 15 | 72.32 | **83.75** | **3.296 s** | 539 / 3,266 |
| Q4_K_M | Probabilistic / 7 | **84.75** | 77.49 | 3.538 s | 499 / 1,825 |
| Q4_K_M | Greedy / 7 | 83.88 | 72.85 | 3.749 s | 468 / 2,042 |
| Q8_0 | None | 28.23 | 28.22 | 9.273 s | — |
| Q8_0 | Probabilistic / 15 | 57.61 | 50.08 | 5.361 s | 515 / 3,599 |

Every recipe answered `63` in a complete stream with separately parsed reasoning, read red/blue and blue/red in the correct order, completed a validated tool call and result, and returned all four codes in a cold 5,413-token request. The embedded UI and loopback Host and Origin rejection also passed. The timing comparison includes 42 completed streams. These checks do not establish that Q4 preserves every property of BF16 or Q8.

## How speed was measured

Every comparison used the same four RTX 3090s in physical order 0/1/3/2, layer split weights `11,16,15,11`, full GPU offload, 1M context, F16 K/V, Flash Attention, 1024/512 batch/microbatch, BF16 vision on logical CUDA0 and the same `xhigh` template. The separate assistant, when enabled, ran on logical CUDA3. The trials ran one at a time on loopback through stock Hive, not through a substitute inference harness.

Each column uses three cold streams (garden, CSV programming, seasons), seed 528, identical rendered inputs of 173/173/171 tokens, no cache hits, 256 output tokens each with end-of-sequence ignored **only for timing**. Rates are median native single-stream decode including reasoning, not prefill or visible answer words. Sampled wall time includes prefill. Temperatures 0 and 1 are separate comparisons. This is a small screen, not a claim of quality equivalence, a general speed guarantee or an engine ranking.

A separate retrieval probe placed four codes at different depths. For the identical **41,207-token** cold request, Q4 without drafts took 31.49 s to first token and 40.78 s total; 15 probabilistic proposals took 37.44 s and 40.25 s; seven took 37.36 s and 40.21 s. Q8 with 15 probabilistic proposals took 36.30 s and 37.79 s, generating only 225 tokens versus 394 on the Q4 runs. All four recovered 4/4. Speculation speeds generation but adds work while reading the prompt. The short-prompt speedup does not translate to a similar speedup on long reads. **1M is the loaded capacity, not a measured million-token prompt.**

## Hive handoff and validation

The worker actually had **Qwen4 [25]** serving when this work started. The new profile was added locked, with no change to the live selection or process. Only source bindings changed for the shared selector and extracted llama.cpp supervision; the existing models, runtimes, recipes, scope and configuration were preserved. The real lower-level [15] selection refused before the new approval. The subsequent switch used a fresh idle, verified stock Qwen4 owner. Admission remained active throughout.

All seven loopback servers were verified, tested and drained through their exact Hive owners. Across 1,064 samples in those windows: minimum free **10,636 MiB on the tightest GPU**, minimum available host RAM 120,946 MiB, maximum 75°C. The selected Q4/15 probabilistic run kept ≥13,038 MiB free per card. An idle-only handoff check **exited 1** after the new normal LAN listener loaded because a LAN client was connected. It did not disconnect the client, retry startup, or run the probe over it.

After a natural idle interval, an independent check passed at **01:33:36 UTC** on the already running normal UID1000 Hive owner. Key-free UI, SSE `63` with separate reasoning, both image orders, validated tool arguments and result, foreign-Origin rejection, all effort levels and cold 5,413 input / 4 of 4 passed. A clean Chromium 156 session loaded the composer and correct model; a browser submission was intercepted *before* generation to verify that a fresh UI did not override the model's reasoning default. Actual inference was tested separately via the LAN API. No loopback listener, trial grant, lease, switch journal or stop marker remained. Cloud configuration bytes were unchanged. No renter, admission service or hardware settings were modified.

## Provenance and build

- [OpenUncensored checkpoint](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/tree/20b65fa2a6ff8dd329bb6943aae2a3ea3f84509d): all twelve safetensor shards (59,553,432,752 bytes) checked against the revision's LFS hashes. Used the publisher's tokenizer, template, configuration and vision data. No stock target or third-party GGUF substituted. See the publisher's license and usage notes.
- [llama.cpp PR #35153](https://github.com/ggml-org/llama.cpp/pull/35153), exact [merge commit b4db4eb](https://github.com/ggml-org/llama.cpp/commit/b4db4ebf88c515e9d525c4065748741e0912e829), including Glimmer conversion and multimodal support. Release build, GCC 11.4, CUDA 12.9, SM86, shared libraries, Flash Attention, `GGML_CUDA_NO_PEER_COPY=ON`, NCCL off. No driver or hardware change. [b13468 UI](https://github.com/ggml-org/llama.cpp/releases/tag/b13468) archive SHA-256 `6a1a2835fd14631d8012701202a0b2d595bd528dd14d83deed74e4e655dd2be5`, 301 assets embedded.
- [Meta DFlash-2 Q4_K assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) only for speculative proposals. Five layers, block size 16, target taps 2/14/26/38/50. The edited target verifies proposals. A probabilistic draft uses rejection sampling at positive temperature; greedy target decoding uses matching.

Conversion outline, from the private data directory as the unprivileged inference user, using the exact source tree, verified publisher files and an isolated CPU environment (Transformers 5.15.1, torch 2.11.0+cpu, tokenizers 0.22.2, NumPy 2.2.6):

```bash
umask 077
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1
mkdir -p model
python llama.cpp/convert_hf_to_gguf.py publisher --mmproj --outtype bf16 --outfile model/mmproj-glimmer-BF16.gguf
python llama.cpp/convert_hf_to_gguf.py publisher --fuse-qkv --outtype bf16 --outfile glimmer-gqa-BF16.gguf
for q in Q4_K_M Q8_0; do
  llama.cpp/build/bin/llama-quantize glimmer-gqa-BF16.gguf "model/glimmer-$q.gguf" "$q" 5
done
```

Both quantizations came directly from the same BF16 export, not from each other. The model has 52 transformer blocks, 6,656 hidden units and a 202,048-token vocabulary. The BF16 projector has 303 BF16 and 507 F32 tensors. [CPU intake](../../tests/check_glimmer_cpu.cpp) checked both target headers with the pinned loader, the DFlash-2 variant, native PEG tool template and distinct finite red/blue image embeddings (16 × 6,656). This is separate from inference.

To repeat just the CPU checks in the same private directory, use the matching build's headers and libraries. The main and assistant loaders here use `no_alloc`; the image encoder actually runs. This check does not install files, issue a permission or load a GPU.

```bash
export CUDA_VISIBLE_DEVICES=''
export LD_LIBRARY_PATH="$PWD/llama.cpp/build/bin:/usr/local/cuda-12.9/lib64"
c++ -std=c++17 -Illama.cpp/include -Illama.cpp/ggml/include -Illama.cpp/src \
  -Illama.cpp/common -Illama.cpp/vendor -Illama.cpp/tools/mtmd \
  /home/user/LocalLLM/tests/check_glimmer_cpu.cpp -Lllama.cpp/build/bin \
  -lllama-common -lmtmd -lllama -lggml -lggml-base -o intake
./intake model/glimmer-Q4_K_M.gguf model/mmproj-glimmer-BF16.gguf model/dflash-Q4_K.gguf
```

[Profile and exact asset pins](../../localllm/models/glimmer/profile.py) · [File checks](../../localllm/hive/llama_files.py) · [Hive supervisor](../../localllm/hive/llama_supervisor.py) · [Live probes](../../tests/glimmer_live_client.py)

The runtime is isolated from Nano95. The exact root permission pins the selected recipe, files, launcher sources and sealed runtime; full model hashes are checked as UID1000 on each start. Temporary loopback and normal LAN permissions are mutually exclusive. A selector, old receipt, Git checkout or saved command is not permission to launch. Normal Hive owns startup and shutdown. Renters, manual workloads and active API users take priority.
