# Hy4.1-Flash Unbound 220B · Q8_0 baseline · 28 December 2026

> **Retired later the same day.** The Q8_0 shards, approval and menu bundle were removed. The configuration, commands and results below describe the earlier deployment at `b7e3875`, not the current service. See [IQ2_M with GPU experts](HY41_FLASH_UNBOUND_SPEED_20261228.md) for the replacement and new API ID.

**HostLLM [28] · Hive selector [16] · `hy4.1-flash-unbound-q8_0`**

**Verified on the worker:** normal Hive service on `192.168.1.69:8080`, two active requests, text and image input. The two 1M limits were checked in the allocator. The largest paired inference test used **7,092 input tokens per request**, not 1M. Long prompts are slow on this hardware.

## Why this pack

The [linked Hy4-Flash EXL3 3.56 bpw pack](https://huggingface.co/dealignai/Hy4-Flash-UNCENSORED-EXL3-3.56bpw/tree/edb1eaa3f2869c0d762aa093bff183d5437c2277) is about 112.5 GB. Its publisher documents a bundled vision tower but **text-only serving** in the required TandemEngine. It is not a drop-in stock ExLlama model.

The operator selected [Hy4.1-Flash Unbound v1.0 Q8_0](https://huggingface.co/nokeepai/Hy4.1-flash-Unbound-v1.0-GGUF/tree/8d96ace875b6aa88e6a5e63922361092b8b846f7/Q8_0), the largest GGUF backbone in this newer uncensored release. The model has about 220B parameters including its large n-gram lookup table, with about 11.3B active per token. The full BF16 language model is **not** needed. Only the projector is BF16.

| Component | Bytes |
|---|---:|
| Q8_0 backbone, four shards | 165,498,632,384 |
| IQ4_NL Engram (`--ple`) | 35,640,834,624 |
| BF16 SigLIP2 projector (`--mmproj`) | 1,044,397,792 |
| **Total model assets** | **202,183,864,800 (188.30 GiB)** |

[Asset pins](https://github.com/Pukerud/LocalLLM/blob/b7e3875efe6418deccb022c0dcca24a4e34c17f0/localllm/models/hy41/assets.py) include the revision, exact filenames, lengths and SHA-256 hashes. Do not combine projectors or tables from different conversions. All six files passed SHA-256 verification at intake and again from disk. Cleanup removed only the obsolete HY4 IQ2_M shards (56.23 GB), unfinished Q3_K_M downloads (58.84 GB) and their inactive menu bundles. The shared Engram and projector were reused. Free disk after intake: 143 GiB.

## Serving

On a prepared worker, close clients before selecting [28] in `./HostLLM.sh`. Wait for **API READY**. The normal launch took roughly 3½ minutes including full-file verification, with about 32 seconds in the engine loader. The first requests can take longer while the OS reads the expert weights. The model runs under ordinary Hive supervision as UID1000 and listens only at `192.168.1.69:8080`. Key-free access is for a **trusted, firewalled LAN**. Keep the Origin checks and firewall; the upstream Host-only check on loopback is not a LAN allowlist. The profile disables the UI MCP proxy, slot endpoint, automatic fitting, context shift and speculative decoding.

Use `/v1/chat/completions` with `model: "hy4.1-flash-unbound-q8_0"`. For an image, supply `image_url` with a `data:image/png;base64,...` URL in the user content array alongside a `text` item. The template defaults to high reasoning; for a direct answer, add `"chat_template_kwargs":{"reasoning_effort":"no_think"}` to the request. Example:

```bash
curl -sS http://192.168.1.69:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"hy4.1-flash-unbound-q8_0","messages":[{"role":"user","content":"What is 9 times 7?"}],"chat_template_kwargs":{"reasoning_effort":"no_think"},"max_tokens":32}'
```

## Engine and memory

- The [isolated build](../../scripts/build_hy41.sh) pins llama.cpp `5f73971935fcf0c8a5fbd422d6423b9213c26948`, CUDA 12.9 / SM86 and the b13759 UI. Peer copies and NCCL are disabled. Other profiles keep their engines. The sealed binaries use `$ORIGIN` for their runtime libraries.
- The [indexer patch](../../scripts/hy41-pool.patch) processes independent groups of 32,768 pools, then joins them in order **before** RoPE and global top-k. It does not shorten attention or change the set of eligible keys. The [CPU GGML parity check](../../tests/hy41_pool_parity.py) returned identical, finite values at 129, 32,768, 32,769 and 65,539 pools. In an initial no-allocation sizing comparison, projected CPU compute buffers fell from 4,450 to 1,090 MiB. These are estimates, not measured VRAM savings.
- The [recipe](https://github.com/Pukerud/LocalLLM/blob/b7e3875efe6418deccb022c0dcca24a4e34c17f0/localllm/models/hy41/profile.py) uses four 24 GiB RTX 3090s in PCI order 0/1/3/2, layer split 10/9/9/15. The GPUs carry 6/9/9/5 routed projection tensors, each 1,224 MiB. Blocks 2–8, 12–17, 21–26 and 28–39 use CPU routed experts, as does the down projection of block 40. Placement does not prune experts. `--no-op-offload` avoids staging the CPU tensors back over PCIe during prefill.
- This model **does not fit entirely in VRAM**. The host has about 125 GiB of system RAM and no swap. The supervisor requires 118 GiB available at startup. The host's 94 routed projection tensors alone occupy 115,056 MiB when resident. Use file-backed mappings without repacking and read Engram rows on demand from NVMe. This is a capacity-first setup; repeated disk faults or memory pressure can severely reduce throughput. Vision uses the CPU (4,096 image-token ceiling). Batch/microbatch 512/64; six CPU threads.
- HY4 uses unified KV for multiple sequences. `--ctx-size 2097152 --parallel 2 --kv-unified --kv-unified-per-slot 1048576 --no-kv-unified-preempt --no-context-shift` reserves enough positions for **two native windows**, not one split in half. K and V are Q8_0. The engine's startup warning compares the **pool** with the trained window; the server limits **each slot** to the trained window. Input, image tokens, reasoning and output count toward this limit.

## Validation and limits

The [allocator test](https://github.com/Pukerud/LocalLLM/blob/b7e3875efe6418deccb022c0dcca24a4e34c17f0/tests/hy41_capacity.cpp) uses the pinned runtime with GPUs hidden, model allocation disabled and the server's sliding-window policy. It interleaves two sequences through the actual batch and cache allocator. It checks the full-attention and indexer ranges for both sequences and releases one without changing the other. This is **not** a two-million-token inference run.

The [live client](https://github.com/Pukerud/LocalLLM/blob/b7e3875efe6418deccb022c0dcca24a4e34c17f0/tests/hy41_live_client.py) checks HTTP controls, streamed arithmetic, reversed image pairs and two independent random records. Only run it against a separately verified, idle instance. The tests below used no API key or prompt reuse. See [sanitized measurements](../../results/hy41-flash-unbound-q8-20261228.json).

| Test | Result |
|---|---|
| Loopback, two long records | Each stream returned its own eight-digit value six times. Both processed without deferral or truncation; 7,092 in + 24 out each. First tokens at 275.0 and 466.6 s; both completed by 470.1 s. |
| Normal LAN, short records | Two distinct streams, peak two active and zero deferred. First run 4.62 / 4.84 decode tok/s; warm repeat 6.70 / 6.70 tok/s. |
| Normal LAN, warm 128-token outputs | 8.13 decode tok/s solo. With two active, 5.02 tok/s each and 25.28 s of overlapping generation. Including prompt processing, 256 output tokens in 28.91 s (8.86 tok/s combined). |
| Vision | Both red/blue orders passed. Two concurrent 448×336 images yielded the correct shape, color and independently generated five-digit number in about 26 s, with no deferral. |
| UI and HTTP | Streamed `9 × 7` → `63` with separate reasoning. Chrome's Llama Chat returned `221` for `17 × 13`. Foreign Origin was refused on both endpoints, foreign Host on loopback. Server-side `/tools` was disabled (403). Chrome ignored the opener policy on non-secure HTTP; use only the trusted LAN. |

**Overlapping requests do not guarantee smooth streaming.** The two long prompts occupied both slots but the earlier response spent most of its generation interval waiting for the second prefill. Its effective decode rate was only 0.12 tok/s versus 6.60 for the other stream. The warm speed sample used [prompt 1 solo and prompts 1–2 together](../../tests/nano95_live_client.py) with `no_think`, temperature 0, `ignore_eos` and a 128-token cap. These are bounded examples, not a quality evaluation or a throughput guarantee.

During the sampled runs the tightest card retained at least 4,732 MiB free; maximum GPU temperature was 63 °C. Peak server file-backed plus anonymous RSS was about 112 GiB. Linux `MemAvailable` counts reclaimable mapped pages, **not** another 112 GiB of spare capacity. Loopback read about 100 GiB from storage after startup, mostly early in the run. Reads dropped to 196 MiB in the last sampled minute. New workloads or eviction can still cause stalls.

## Operational boundary

The fetcher and build run as UID1000, not root. The earlier unisolated GPU sizing probe caused the incumbent service to yield; Hive recovered it and independent LAN inference passed. Keep offline sizing GPU-hidden and never run a second GPU probe alongside serving.

During the handoff, simultaneous stock start requests left two empty Hive launch shells and no model. Only those verified, detached bootstrap shells were closed via pidfds. Normal supervision then created one stock miner. The ownership gate initially refused the extra startup window; after it closed, the usual Hive supervisor passed the checks and started the server. No ownership check was relaxed. OctaSpace remained active. At verification there was one UID1000 server on all four GPUs, no commissioning listener or temporary grant, and no outstanding switch journal or lease.

At 19:34:57 UTC, after the LAN checks, OctaSpace requested a miner stop. The server shut down cleanly and the incoming container took priority. The selection and normal permission remained intact. After the rental finished, **normal supervision restarted the model without a manual start**. Hive reported API READY at 19:47:09 UTC. The new UID1000 owner passed independent LAN text, both image orders and two simultaneous isolated streams again (4.58 s overlap, zero deferred). While rented, an offline endpoint is expected: leave admission and the workload alone. After release, verify the actual Hive owner and live API rather than relying on the selection or this report.

The fetcher alone cannot authorize a launch. The runtime seal, exact policy hashes, all model byte pins and an independent root-controlled permission are required. An expiring current-boot commissioning grant binds `127.0.0.1:18080`; it cannot authorize the normal LAN contract. A selected profile is not authority to launch, adopt or stop a process. Use the [HiveOS guide](../../hive-llm-miner/README.md) for switching; renters always take priority.
