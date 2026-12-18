# NemoChonk Nano 95B Heretic — model and engine intake

**Profile:** `nemochonk-nano-95b-heretic-mxfp4` · HostLLM **[26]** / Hive selector **[14]**. This is a separate `llm-hosting` custom-miner bundle, not a change to the rig's cloud flight sheet or Swift installation default. A menu entry alone is not permission or qualification.

This describes the original 128K handoff. See the [follow-up context and MTP3 comparison](NEMOCHONK_NANO95_CONTEXT_TUNING_20261218.md) and the [later applied 512K-per-slot LAN configuration](NEMOCHONK_NANO95_512K_LAN_20261218.md).

## Why this checkpoint

| Candidate | Evidence and tradeoff |
|---|---|
| [synthetic0x Heretic MXFP4_MOE GGUF](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic-GGUF/tree/94088afb2daffec819dabacb361a96c1e4bbcb08) | Selected for qualification. Native MXFP4 expert type, Q8_0 matrix trunk, built-in MTP block and BF16 Pixtral projector. The [parent checkpoint](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic/tree/10de1c683c072e9aa50965cd629faad8e1e76a1c) describes 73 tensor edits and unchanged packed experts/MTP/vision. The GGUF card's matched WikiText-2 result (**7.1037 vs 7.1005** perplexity against its BF16-MXFP4 reference) is a publisher short-context measurement, not independent reasoning/tool or long-context validation. |
| [Blackfrost/Zapdev Derisked GGUF](https://huggingface.co/Zapdev-Labs/NemoChonk-Nano-95B-A7B-Preview-Derisked-GGUF/tree/4fa3b1f6a47b6fc28325769fc6d5a8e34cf8f221) | Credible alternate: native MXFP4, Q8_0 trunk, preserved BF16/F32 indexer, BF16 Pixtral and separate MTP. Publisher reports tool and math passes and a **25,016-token** sparse-attention needle. Not a matched comparison to Heretic. |
| [OBLITERATUS GGUF](https://huggingface.co/OBLITERATUS/NemoChonk-Nano-95B-A7B-OBLITERATED-GGUF/tree/7755483550b1ccad6606e2d597912dc797be7ba2) | Native MXFP4 with a BF16 trunk and projector, but the published GGUF explicitly uses `--no-mtp`. |
| [AtomicChat Uncensored](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF) | The card's demonstrated route is text-only and caps context at **2,048** despite 1M metadata. Doesn't meet the long-context and vision requirements. |
| [OpenUncensored](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored/tree/ebe02149e9b716be26b00563031bbeed35c69ba2), other edited safetensors, Basalt and NInfer | Competing model candidates, not interchangeably loadable GGUFs. OpenUncensored reports intact vision/MTP and its own vLLM evaluation; no compatible conversion or locally matched performance was established. |

Hugging Face files/cards and GitHub code and discussions were inspected. Searches for candidate-specific r/LocalLLaMA corroboration did not yield usable independent evidence; general launch threads are not a substitute. The search was not a claim that no other derivatives exist.

### Exact local assets

Both shards and the separate projector were downloaded as UID1000, GPU hidden, using bounded, validated HTTP ranges. Full SHA-256 checked; model data lives outside Git at `/home/user/.local/share/localllm-nano95-20261218/model/`.

| Publisher file (suffix) | Bytes | SHA-256 |
|---|---:|---|
| `Heretic-MXFP4_MOE-00001-of-00002.gguf` | 44,928,325,216 | `d6c682387ebdcec7df2e7b5bc19e1949bf217282da51a8d5955a0afd87f70aa9` |
| `Heretic-MXFP4_MOE-00002-of-00002.gguf` | 10,254,215,520 | `2f6f81587b3905b2f7aae23d52ca77183eb0455f08cfe9fb1d18611bd0335160` |
| `mmproj-…-Heretic-BF16.gguf` | 3,375,479,104 | `accc77e328e4db415df8819d34ec7bba0c0699d270b085a0584d1aaf7e22c869` |

The actual split headers show **1,075 tensors: 58 MXFP4 expert tensors, 414 Q8_0, 531 F32 and 72 F16**. Routed up/down weights cover 29 blocks including `blk.40` (MTP); the 40 main blocks have 512 routed experts, top 10. The model declares 1,048,576 native positions and a 2,048-entry DSA top-k threshold, not a 2,048-position window. **This exact MXFP4_MOE rung's 27 indexer projection matrices are Q8_0**, unlike the publisher's indexer-protected lower-bit rungs. The header and short KL figures cannot prove retrieval beyond the sparse-attention transition. The Pixtral GGUF has 212 BF16 and 65 F32 tensors; native CPU encode produced finite, distinct red/blue embeddings (five 3,072D tokens each). The native vocabulary/geometry/template reader recognized the 262,144-token Tekken vocabulary, tool template and thinking capability without allocating language weights. These are not language inference results.

## Engine selection

- **llama.cpp:** [NemoChonk architecture/vision](https://github.com/ggml-org/llama.cpp/pull/35028) and [built-in MTP](https://github.com/ggml-org/llama.cpp/pull/35052) are merged. Built pinned commit [`752103e`](https://github.com/ggml-org/llama.cpp/commit/752103e9522e2b61f4b71d76f96d0487a1cadb87), CUDA 12.9, `86-real`, layer split with peer-copy disabled. Embedded official [b13435 UI assets](https://github.com/ggml-org/llama.cpp/releases/tag/b13435) (archive SHA-256 `64fdcb74425d626e71723aba288b2391ba599c0b223417235fbb1663d73886c4`). A separate tiny CPU model verified the real UI response, same-origin route, foreign Host/Origin refusals, idle metrics and exact listener. Unmerged [recurrent replay #35025](https://github.com/ggml-org/llama.cpp/pull/35025) describes checkpoint-restore overhead for rejected drafts. It was not applied.
- **vLLM:** The [4×3090 community recipe](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) reports **205.4–207.7 tok/s** solo, **189.2** aggregate for four, MTP3/vision and 100K/250K needles. This uses the Mistral fork, stock safetensors with online Marlin trunk quantization, and two NVLink pairs bridged over PCIe. The worker has no such NVLink pairs and the pinned GGUF is not that checkpoint format. Those are not local timings or a fair speed ratio.
- **Strata:** [native NemoChonk #10138](https://github.com/Niko1221/Strata/pull/10138) is an open draft. Its impressive 3090 numbers use different weights/quantizations and conditions. The worker's signed Strata 0.1.74 Qwen4 route is not a loader for these assets. The tested candidate uses **llama.cpp at the same LAN address**, not a Strata engine upgrade. No local cross-engine speed record is claimed.

The proposed recipe keeps all GPU compute on four pinned RTX 3090s in 0/1/3/2 order, BF16 CPU vision, Q8_0 trunk and MXFP4 experts unchanged, two **131,072-position** slots (262,144 total), F16 KV, no context shifting, no fitted context reduction or RoPE scaling, and no mandatory API key. Its two-slot capacity and MTP performance must be measured separately from the 1M native metadata. `/props` exposes configured context, `/v1/models` the exact model, and `/metrics` the request gauges; this engine does not supply Strata's `/v1/status`.

## Qualification and serving state

The exact Qwen4 recipe was preserved through CPU staging and publication of the locked [26]/[14] bundle. Initial isolated loopback work did not yield inference. First a local HTTP-check naming bug stopped before readiness; after the CPU HTTP control passed, stock Hive consumed the pause marker during the isolated load. The controller stopped only its own child via pidfd and did not replace the external stock start. Qwen4 returned through its existing Hive supervision. A pre-GPU boot-ID read diagnostic in the first ordinary-Hive preflight was independently reproduced and fixed; it was a procfs buffer-size issue, not CUDA OOM. Neither isolated window qualifies Nano95.

The bounded comparison then ran both arms through **actual stock Hive supervision**, each on `127.0.0.1:18080` with a boot-bound expiring grant. Same model, placement, F16 KV, two slots, BF16 vision and client caps; the only intended difference was one built-in MTP proposal or none. Each arm passed real key-free `63`, a separately parsed reasoning field, swapped red/blue Pixtral requests, a typed allowlisted tool call and tool-result follow-up, and the defensive Host/Origin checks. The initial cold 3,910/3,918-token runs each retrieved four out of four ordered codes.

| Matched short tests | No MTP | Built-in MTP1 |
|---|---:|---:|
| Median solo decode, 3 × 256 generated tokens | **80.05 tok/s** | 38.20 tok/s |
| Median solo end-to-end wall | **3.312 s** | 6.811 s |
| Median two-request end-to-end aggregate, 2 × 512 total tokens | **129.64 tok/s** | 44.70 tok/s |
| Native accepted/proposed across the seven scored streams | — | **559 / 889 (62.9%)** |

There was real drafting, including with the vision projector loaded, but **MTP1 was slower**, so the measured winner was **MTP off**. MTP3 and the unmerged replay patch were not run. These timings are for the fixed fixtures, not a broad engine ranking, and paired throughput includes prompt and HTTP time.

| Cold retrieval | No MTP | Built-in MTP1 |
|---|---|---|
| Intermediate | **19,970** input, **4/4**, 14.123 s | **19,970** input, **4/4**, 15.309 s |
| Long | **41,082** input, **4/4**, 30.886 s | **41,098** input, **4/4**, 33.432 s |

Native reused prompt tokens were **0** in all four rows. The lookups were spread across the prompt, including near the start and end. This demonstrates useful retrieval well beyond 2,048; it does not qualify a full 128K input, a 1M request, or two simultaneous full windows. The exact owned loopback child and all four GPU contexts drained before each next stock start.

### Normal Hive handoff

As of **07:53:55 UTC on December 18**, **[26]/[14] is serving** the exact no-MTP winner as a normal UID1000 Hive child on `192.168.1.69:8080`. [Chat](http://192.168.1.69:8080/) · [model/context](http://192.168.1.69:8080/props) · [metrics](http://192.168.1.69:8080/metrics) · [OpenAI API](http://192.168.1.69:8080/v1). Use model ID `nemochonk-nano-95b-heretic-mxfp4`. No key is required on the trusted LAN.

The raw coordinator deliberately kept its `promoted: false` receipt: a real LAN socket was already established after the normal start, so its idle-only smoke and rollback declined to proceed. It did not close that connection, stop the new service, or replay the switch. Independently, the same normal owner, exclusive listener, active admission, both slots, all four GPU allocations and exact normal grant were proved again. Chromium hydrated **Llama Chat** and displayed its composer against the live model. With zero native processing/deferred requests, separate bounded UID1000 key-free LAN calls passed **complete SSE `63` with parsed reasoning** and **actual `red blue` vision**. These calls did not require disconnecting or taking ownership of the other socket. The fuller swapped vision, tool-result and long-context cases are loopback evidence, not repeated LAN benchmarks.

Across the loaded loopback checks the worst observed GPU temperature was **71°C**, minimum free VRAM on any card **8,778 MiB**, and minimum available host RAM **118,014 MiB**, above the 24 GiB benchmark floor. No current-boot GPU fault was observed. Runtime binary SHA-256 `c79eab634d482deabc53c2b84be9651c8a6ad3b919175a8aadb0e7e46dbc15e1`; exact local sealed runtime manifest SHA-256 `4023702375dfef026448b13dbfd447bcea00f062d435c99657611fd97808d850`. **710 Python tests (4 skipped) and all eight shell suites** passed. [Sanitized measurements](../../results/nemochonk-nano95-heretic-20261218.json).

[25]/[13] retains the exact Qwen4 Strata 0.1.74 `quad-4-cuda74-overlap` profile and [24]/[12] retains its frozen Unsloth profile. Their recipe, weights, configuration, history and scopes were not replaced. Four existing approvals were rebound only to the reviewed common switch-source digest. No rental, OSN admission, cloud/flight-sheet settings, GPU settings, driver, reset or reboot was touched. No loopback listener, commissioning grant, lease, switch journal, stop marker, or further test remains queued. Completed private scope strings, controllers, receipts and process IDs are not replay or stop authority.
