# Hy4.1-Flash Unbound 220B · IQ2_M · 28 December 2026

**HostLLM [28] · Hive selector [16] · `hy4.1-flash-unbound-iq2_m`**

> **Retired on the reference worker, 29 December 2026.** The operator requested space for a new HY4.1 evaluation. After an idle, rental-free ownership check, the guarded Hive stop and full drain, only the exact normal grant and the two SHA-256-verified IQ2_M shards (56,230,816,384 bytes) were removed. Available disk increased from 157.93 to 210.30 GiB. The shared Engram and projector, other permissions, admission and cloud configuration were unchanged. Hive subsequently retried the locked selection, but no API or GPU engine resumed. No replacement was installed at that stage. The operator subsequently retired both shared companions for [GSQ-RCO + GCSA](HY41_GSQ_GCSA_20261229.md). The measurements below are historical.

On four RTX 3090s the replacement decoded **39.05 tokens/s solo** and **34.74 per stream** with two active clients. The smaller pack freed **109.27 GB net**. The trade-off is lower weight and cache precision: the checks below establish basic functionality, not Q8-equivalent quality. The requested 100× solo rate would be 812.6 tokens/s; the measured gain was **4.8×**.

## Historical client configuration

On the prepared worker, select [28] and wait for **API READY**. Open [Llama Chat](http://192.168.1.69:8080/) on the trusted, firewalled LAN. Choose **Reasoning → Off** for direct answers. **High** remains the model default. Clients using the old Q8_0 ID must change it. No API key is needed on this LAN; do not expose the port publicly.

```bash
curl -sS http://192.168.1.69:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4.1-flash-unbound-iq2_m","reasoning_effort":"none","messages":[{"role":"user","content":"What is 9 times 7? Give only the integer."}],"max_tokens":32}'
```

The bundled template ignored Llama Chat's `enable_thinking: false`. A [pinned prefix](../../localllm/models/hy41/template.py) maps that flag to HY4's `no_think` when the template has no explicit effort. The original template, explicit `chat_template_kwargs.reasoning_effort` values (`high` or `no_think`) and tool fallback remain intact. The server also maps top-level `reasoning_effort: "none"` or `"off"` to the same direct prompt. Chrome returned `221` for `17 × 13` with both settings: 2 output tokens and no reasoning with Off, 58 tokens with separate reasoning with High. This saves generated work on simple questions; it does not multiply decode speed.

## What changed

The publisher's [Q6_K backbone](https://huggingface.co/nokeepai/Hy4.1-flash-Unbound-v1.0-GGUF/tree/8d96ace875b6aa88e6a5e63922361092b8b846f7) alone is 120.9 GiB, larger than all 96 GiB of VRAM before caches and scratch space. The [IQ2_M backbone](https://huggingface.co/nokeepai/Hy4.1-flash-Unbound-v1.0-GGUF/tree/8d96ace875b6aa88e6a5e63922361092b8b846f7/IQ2_M) lets the [new profile](../../localllm/models/hy41/profile.py) put all 123 routed expert projections on CUDA instead of running 94 on the CPU. No experts were removed.

| Component | Bytes |
|---|---:|
| Two IQ2_M shards | 56,230,816,384 |
| Shared IQ4_NL Engram, mapped on CPU | 35,640,834,624 |
| Shared BF16 vision projector, CPU | 1,044,397,792 |
| **Total** | **92,916,048,800 (86.53 GiB)** |

The four retired HY4 Q8_0 shards accounted for 165,498,632,384 bytes. Only the two new shards were needed. All four current files passed [size and SHA-256 checks](../../localllm/models/hy41/assets.py). Disk free after replacement: 223 GiB. Intake now requires a further 128 GiB free beyond missing files and never removes another model. The Q8_0 bundle and permission were retired; its [measurements](HY41_FLASH_UNBOUND_20261228.md) are historical, not a local rollback.

- Sealed [llama.cpp build](../../scripts/build_hy41.sh) `5f73971`, CUDA 12.9 / SM86, b13759 UI, [tiled indexer](../../scripts/hy41-pool.patch). PCI order 0/1/3/2, layer split weights 10/11/11/11. Block 21's down projection moves to logical CUDA1 to balance scratch headroom. The tensor overrides preclude automatic pipeline parallelism in this build.
- Batch/microbatch 512/64, six CPU threads, mmap without repacking, no automatic fitting, no speculation, 48 GiB available RAM required at startup. Vision is limited to 4,096 image tokens. This is GPU-resident expert computation, **not** an entirely GPU-resident model.
- **Two 1,048,576-position limits** in one 2,097,152-position Q4_0 K/V pool, no unified preemption or context shift. Input, images, reasoning and output all consume positions. The [allocator test](../../tests/hy41_capacity.cpp) exercised the full MLA and indexer ranges and released one sequence independently. Largest live pair: **7,092 input tokens each**, not two full windows.

## Comparison with the retired Q8_0 service

| Measurement | Q8_0 | IQ2_M | Improvement |
|---|---:|---:|---:|
| Solo decode, tokens/s | 8.126 | 39.048 | 4.81× |
| Solo first token, seconds | 3.182 | 0.223 | 14.27× faster |
| Solo 128-token response, seconds | 18.812 | 3.479 | 5.41× faster |
| Solo 45-token prompt processing, tokens/s | 14.27 | 217.13 | 15.22× |
| Two active streams, decode tokens/s each | 5.023 | 34.74 | 6.92× |
| Both combined, output tokens/s including prompt time | 8.855 | 65.122 | 7.35× |
| Two uncached 7,092-token lookups, seconds to finish both | 470.0 | 31.1 | 15.1× faster |

The LAN comparison uses one [warm Q8_0 reference](../../results/hy41-flash-unbound-q8-20261228.json) and medians from three final IQ2_M runs (six observations for paired per-stream decode). Same prompts, no prompt reuse, temperature 0, `no_think`, `ignore_eos` and 128 output tokens per stream. Combined throughput is 256 tokens divided by elapsed client time, **not** the sum of engine rates. All pairs reached two active requests, zero deferred. The initial IQ2_M medians before the Off fix were 38.21 solo and 63.919 combined; the small difference between runs is not evidence the template sped up the kernels.

The long lookups used loopback and distinct random records. Both answers were correct without truncation. The first IQ2_M pair took 31.1 s. Requalification after the template change gave first tokens at 16.12 and 29.58 s and both answers by about 30.3 s. **Long prefills can still pause the other stream.** In a separate cached follow-up, 7,041 of 7,062 prompt tokens were reused and the first token took 0.220 s. That result is excluded from the uncached comparison.

## Verification and preparation

- Independent LAN checks confirmed the normal Hive-owned UID1000 process on all four GPUs, key-free SSE `9 × 7 → 63`, separate reasoning, both red/blue image orders and two isolated streams. Two simultaneous 448×336 images yielded the right color, shape and five digits in 5.4 s. Foreign Origin was refused; the additional Host check applies on loopback. The slot endpoint and UI MCP proxy are disabled.
- During the initial IQ2_M loopback and LAN samples the tightest GPU retained at least 4,375 MiB free and peak temperature was 69 °C. This is sampled short-run headroom, not a guarantee for filled windows. [Sanitized results](../../results/hy41-flash-unbound-iq2m-20261228.json) separate initial and final measurements.
- For a fresh installation, derive the template as UID1000 with `CUDA_VISIBLE_DEVICES='' python3 -B -m localllm.models.hy41.template` and redirect stdout to a new private staging file. The module validates the embedded source and resulting SHA-256. The administrator must verify the bytes and install the root-owned, read-only-for-others `chat-61fc7454.jinja` under `/var/lib/localllm-hy41/` before preflight. Do not edit the GGUF or reuse a grant. Model pins, runtime seal, template digest, reviewed policy hashes and separate permissions are required.
- The current-boot loopback permission was removed after qualification. Ordinary Hive supervision resumed on the LAN. OctaSpace admission stayed active; when an external miner start appeared, the launcher refused to start a duplicate. Never infer ownership from a selection or start a second runtime alongside it. See the [Hive guide](../../hive-llm-miner/README.md).

For a separately verified **idle** instance only, run `python3 -B tests/hy41_live_client.py lan --speed` from another LAN machine. The [client](../../tests/hy41_live_client.py) also supports `loopback --long --speed` on the worker during authorized commissioning. These commands send real requests; they do not start, stop or authorize a server.
