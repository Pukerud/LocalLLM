# Nano95: context size, prefill and three-token MTP on the four-3090 worker

Follow-up on the exact [NemoChonk Heretic deployment](NEMOCHONK_NANO95_HERETIC_20261218.md). This is the historical measurement window; see the [later operator-approved 512K LAN handoff](NEMOCHONK_NANO95_512K_LAN_20261218.md) for the applied default. Scope of this window: compare capacity and timing, not permanently enlarge the serving context. The model, quantization, BF16 CPU Pixtral projector, tokenizer, sealed llama.cpp `752103e` CUDA 12.9 build, original four GPUs, no peer-copy build, `--fit off`, and no context shifting were retained. Except where explicitly stated, two separate slots, F16 KV, batch/microbatch 1024/512 and split 11/10/9/11 in physical GPU order 0/1/3/2 were used. Brief GPU-only commissioning ran inside stock Hive, with boot-bound loopback permissions and the existing rental, API, hardware and PID/UID/token/ancestry gates.

## 1M is the model limit, not a promise of production concurrency

[Mistral's pinned model card](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/README.md) specifies 1M and its [model configuration](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/734979ee6f2e51b194a223139ce58b00f7a6dde2/params.json) gives **1,048,576 positions**, matching the local GGUF metadata. The card uses **three MTP drafts** in its vLLM example and lists an H100 or H200 for the original FP8 route. That example does not guarantee a win for this llama.cpp build, GGUF, and PCIe worker.

For two fixed slots, 256K, 512K, and 1M **per slot** reserve 512K, 1M, and 2M positions **in total**, respectively. A shared 1M pool is different: two conversations share a combined budget, so one has a large window at the expense of what remains for the other. Input, media, history and generated tokens all consume context. The first deployment picked 128K per slot as a conservative qualification point, not a discovered VRAM maximum. A GPU-hidden, no-weight-allocation size estimator reported the two-slot context components below; it does **not** prove that every GPU can place the model and compute buffers.

| Configured per slot | Total fixed positions | F16 context estimate | Q8_0 context estimate |
|---|---:|---:|---:|
| 131,072 | 262,144 | 2,668 MiB | 1,471 MiB |
| 262,144 | 524,288 | 5,228 MiB | 2,831 MiB |
| 524,288 | 1,048,576 | 10,348 MiB | 5,551 MiB |
| 1,048,576 | 2,097,152 | 20,588 MiB | 10,991 MiB |

## Fixed F16 context and MTP results

Identical **41,068-token** cold retrieval input, zero cached tokens, four exact matches. Three solo 256-output runs and two pairs of two 256-output streams per completed arm. Solo rate is native decode; paired rate is aggregate **end-to-end**, including prefill. The fresh 128K reference used real LAN and the candidates used loopback; small timing differences are not wins by themselves.

| Case | Cold 41K prefill | Solo decode | Paired aggregate | Native MTP |
|---|---:|---:|---:|---:|
| 128K/slot normal reference | 1,358.61 tok/s | 80.32 tok/s | 130.07 tok/s | off |
| 256K/slot | 1,366.59 tok/s | 79.97 tok/s | 129.79 tok/s | off |
| 256K/slot MTP3 | 1,273.08 tok/s | 34.87 tok/s | 39.15 tok/s | 664/1,801 accepted |
| 512K/slot | 1,361.79 tok/s | 80.18 tok/s | 129.22 tok/s | off |

**Reserving 512K per slot did not materially slow these fixed prompts.** Three MTP proposals drafted and verified real tokens (**36.9% acceptance**) but were much slower here than no drafting. This is a result on this build, not a general verdict on MTP or a diagnosis of the cost of rejected drafts. Both larger-cap F16 tests and MTP3 passed swapped BF16 CPU vision, separated reasoning, the exact tool call/tool-result follow-up, and HTTP boundary checks.

The actual cold length mattered more than the configured cap:

| F16, no MTP | Cold input | Exact ordered lookups | TTFT | Native prefill | Decode on that retrieval |
|---|---:|---:|---:|---:|---:|
| 256K allocation | 41,068 | 4/4 | 30.154 s | 1,366.59 tok/s | 76.10 tok/s |
| 256K allocation | 147,284 | 4/4 | 152.749 s | 965.77 tok/s | 66.22 tok/s |
| 256K allocation | 245,140 | 4/4 | 324.803 s | 756.71 tok/s | 59.41 tok/s |
| 512K allocation | 308,852 | 4/4 | 464.479 s | 665.57 tok/s | 55.13 tok/s |

The 2,048 DSA top-k setting is not an input limit. The indexer still examines a growing history before sparse attention; these cold prefill times are not linear in prompt size. Do not extrapolate a full-window run from a near-idle allocation or a short prompt.

The wider 256K batch (2048/1024) lost exact stock process-family proof during loading. It yielded **no inference sample**, no observed current-boot GPU fault, and no proved cause. The unfinished controller neither adopted nor retried it and revoked its temporary grant. Q8 at that first window never started. The original root approval and policy were independently reconstructed and hash-matched to their **exact original bytes** while the existing stock retry screen was verified idle. No duplicate start or unknown process signal was used. A fresh real key-free normal LAN SSE `63` followed.

The separate 512K/MTP3 window drained both exact normal-Hive loopback processes and restored the original source and approval byte-for-byte. The actual restored LAN replied with `63`, separated reasoning, and correct red/blue vision. The raw idle-only feature suite stopped at its foreign-Host negative control: the pinned upstream Host check is loopback-specific and that control returned HTTP 200 on LAN. The legitimate LAN smoke did not change or bypass that policy; the worker remains limited to the trusted, firewalled LAN. Do not expose it more widely, or infer a LAN Host allowlist from the passing loopback test.

## Fit checks and a real shared 1M pool

The original split's GPU-aware, no-weight-allocation planner was calibrated against the actual 256K F16 load. It projected only **1,602 MiB** of free VRAM on the tightest card for two independent 1M F16 slots, **2,970 MiB** with Q8_0 KV at microbatch 512, or **4,019 MiB** with Q8_0 at microbatch 256. Those were below the **4,096 MiB actual loaded floor** and the **5,120 MiB forecast gate**; none was loaded. By contrast, two actual 512K F16 slots left at least **5,698 MiB** free on the tightest card during the checks. Native context support does not turn per-card free VRAM into a pooled memory bank.

A first redistributed split (11/9/8/13) improved the two-independent-1M Q8_0 estimate to **4,610 MiB** at microbatch 128 and **4,872 MiB** at microbatch 64, both still below the forecast gate. The fallback experiment compared equal total F16 KV positions in **two separate 512K slots** and in a **shared 1M pool** with two slots. Batch/microbatch 1024/256 and original placement were identical. Native initialization proved `kv_unified=false`/524,288 versus `kv_unified=true`/1,048,576. Both passed the same loopback text, thinking, swapped vision, tool and HTTP checks.

| F16, no MTP, batch/microbatch 1024/256 | Cold 41K prefill | Solo native decode | Paired aggregate | Tightest free GPU |
|---|---:|---:|---:|---:|
| Two fixed 512K slots | 1,174.26 tok/s | 80.04 tok/s | 129.07 tok/s | 6,510 MiB |
| Two slots, one shared 1M pool | 1,172.61 tok/s | 79.82 tok/s | 127.37 tok/s | 5,742 MiB |

This tests a **shared allocation and short two-stream work**, not simultaneous 1M windows. It also shows a practical trade-off: reducing the F16 microbatch from 512 to 256 recovered margin, but the cold 41K prefill went from about 1,362 to 1,174 tok/s. The original no-MTP LAN recipe was again restored and its key-free text, separate reasoning and CPU Pixtral passed.

## Independent 1M per slot: fit estimate passed, inference not qualified

Moving one layer from the tighter GPU to its neighbor (split **11/8/9/13**) put the two-independent-1M Q8_0 estimate at **5,174 MiB** minimum with microbatch 128, or **5,438 MiB** with microbatch 64. Only the microbatch-128 pair was selected. Its **512K-per-slot** Q8 control reached native initialization with two separate slots and briefly listened. The proved process then disappeared during startup and the controller refused to accept a replacement. No compare or feature requests went to that control; the two-independent-1M arm never started. No kernel GPU fault or OOM was found in the window, and the exit was not attributed to Q8. There was no rerun or unplanned alternate arm. Q8 changes KV storage, not the model-weight quantization. This build's sparse-indexer key cache uses the same cache-type setting; no long-context Q8 quality conclusion follows from loading the control.

**Serving state at the end of this window:** [26] / [14] was restored to the original two **131,072-position** F16 slots and **MTP off** at `192.168.1.69:8080`. Its text, SSE reasoning and CPU Pixtral response passed the idle-only key-free LAN smoke. Independent read-only proof at **09:03:39 UTC** matched the original approval and policy bytes, normal UID1000 Hive ancestry and all four GPU owners. OSN admission remained active; no loopback listener, temporary grant, stop marker, lease, switch journal or tuning controller remained. Retained [25]/[24], cloud configuration and GPU settings were not changed. The final window's raw exit is **1** because the trial did not qualify, although its original LAN restoration passed.

**Recommendation:** Leave MTP off on this build. If a larger serving window is separately requested, **512K per slot, F16, microbatch 512** is the best-supported candidate here. Its longest actual test was 308,852 input in a single slot; the test did not fill one 512K window, one 1M window, or two full windows. There is no automatic promotion or further test queued. [Sanitized measurements](../../results/nemochonk-nano95-context-tuning-20261218.json) contain counts, timing and resource margins, not private receipts or live authority. The CPU verification ran 715 Python tests (four skipped) and eight shell suites; the final smoke client also passed on the restored live LAN owner.
