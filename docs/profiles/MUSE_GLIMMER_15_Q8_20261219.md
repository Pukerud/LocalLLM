# Muse Glimmer 1.5 30B Uncensored — single-slot Q8_0 baseline

**Historical configuration.** The [two-slot qualification and LAN handoff](MUSE_GLIMMER_15_DUAL_20261219.md) supersede this one-slot setup. All timings below are for one slot.

**19 December 2026 · HostLLM [27] / Hive [15] · `q8-p7`**

The target was `glimmer-Q8_0.gguf`, made directly from the OpenUncensored BF16 export, not by converting a Q4 file back to Q8. The separate `dflash-Q4_K.gguf` assistant proposes up to **seven** tokens at a time. The Q8_0 model verifies the proposals. This replaces the [initial Q4_K_M handoff](MUSE_GLIMMER_15_20261219.md); do not switch back to a lower-precision target for speed without explicit approval.

[Measurements, including individual streams](../../results/muse-glimmer-15-q8-20261219.json) · [Client example and original build](MUSE_GLIMMER_15_20261219.md#using-the-profile) · [Profile and hashes](../../localllm/models/glimmer/profile.py) · [Test client](../../tests/glimmer_live_client.py)

## Using it

Use `http://<worker-ip>:8080/` or the OpenAI-compatible `/v1` API with model ID `muse-glimmer-1.5-30b-uncensored`. No key is required on the trusted, firewalled LAN. Do not expose it publicly. Use `./HostLLM.sh --show-menu` to see the authorized target and recipe. The details view distinguishes target and assistant. The model ID alone does **not** indicate precision; the live process arguments and `/props` model path both showed Q8_0.

- One native **1,048,576-position** slot, F16 keys and values, Flash Attention and BF16 vision on GPU. No context shift or RoPE extension. Images, history, reasoning and answer all share the slot.
- `xhigh` by default. The rendered strengths for low/medium/high/xhigh were 8/32/256/512, not token limits. No fixed server output or reasoning cap. Temperature 1, top-p 0.95, top-k 64, min-p 0. Clients may supply their own settings.
- Same pinned llama.cpp `b4db4eb`, four RTX 3090s in physical order 0/1/3/2, layer weights `11,16,15,11`, six threads, 1024/512 batch/microbatch. Full GPU offload; logical CUDA0 for vision and CUDA3 for the assistant. No hardware or driver changes.

## Why seven proposals

On the three original prompts, the fresh Q8 reference with 15 probabilistic proposals reached **50.17 tokens/s**. Seven reached **61.77** and repeated at **62.00** (+23.6% over the fresh reference). The assistant made 1,688 proposals instead of 3,599 while the target accepted 520 instead of 515. Acceptance rose from **14.3% to 30.8%**. The shorter verification batches did less work for about the same number of accepted tokens.

| Q8_0 run | Sampled decode, tok/s | Sampled total, s | Greedy decode, tok/s | Greedy total, s | Sampled accepted / proposed |
|---|---:|---:|---:|---:|---:|
| `q8-p15` probabilistic | 50.17 | 15.254 | 57.55 | 14.578 | 515 / 3,599 |
| `q8-p7` probabilistic | 61.77 | 12.795 | 61.47 | 13.325 | 520 / 1,688 |
| `q8-d7` greedy draft | 61.37 | 13.846 | 61.49 | 13.308 | 498 / 1,839 |
| **`q8-p7` independent load** | **62.00** | **12.798** | **61.49** | **13.324** | **520 / 1,688** |

Decode is the median native single-stream rate including reasoning, not just visible answer text. Each total sums three wall times including prefill. All timed streams were cold, exactly 256 output tokens, ignoring EOS only for timing. The screen used seed 528 and identical 173/173/171-token inputs (garden, Python CSV, seasons) at target temperatures 1 and 0. Median sampled completion time fell from 5.373 to 4.381 seconds. The draft method does not change the target temperature.

The selection criterion was the shortest sampled total with no more than 10% extra greedy time. The winner then had to beat the reference over six sampled streams, stay within 5% of the reference time on the three unseen prompts and recover all four records in a separate long prompt. On **cutting stock, Rust LRU and cartographers** (seed 19083, temperature 1, inputs 184/173/174), median decode rose **54.25 → 61.43 tokens/s**. Two prompts finished sooner; cutting stock took 3.69 instead of 3.34 seconds. Total holdout time fell from 14.246 to 13.717 seconds.

Across the six sampled prompts, 1,536 output tokens took **29.500 → 26.514 seconds** (10.1% less time; **52.07 → 57.93 end-to-end tokens/s**). The full comparison comprises 30 timed streams including greedy and repeat measurements. It is not a general quality, speed or stability guarantee. Seven was the fastest **completed sampled configuration**, not an exhaustive optimum.

### Long input trade-off

Both recovered 4/4 ordered codes from the same **41,207-token** cold input, cache 0, and generated 225 tokens. The longer draft was faster on this task.

| Q8_0 | Time to first token | Total time | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| `q8-p15` | 35.96 s | 37.46 s | 1,151.38 | 143.17 |
| `q8-p7` | 36.65 s | 38.55 s | 1,130.41 | 111.82 |

The 1.09-second regression matters for long reads. Retrieval decode rates are not representative of general chat. **1M is the loaded capacity, not a tested million-token prompt.**

### Why this is not 100×

Against the [earlier matched Q8 measurements](../../results/muse-glimmer-15-20261219.json), 62.00 tokens/s is **1.24×** the previous 50.08 with 15 proposals, or **2.20×** the 28.22 without drafting. It is not a speedup over the lower-precision Q4 target.

A bandwidth check illustrates the scale of the request. The Q8_0 tensors in the 52 transformer blocks alone total 26,736,459,776 bytes, excluding the output head. Even allowing 16 tokens per verification pass (all 15 proposals accepted, plus one) and only one read of those weights per pass, 5,008 tokens/s would require about **8.37 TB/s**. The four devices report 384-bit memory buses and 9,751 MHz maximum memory clocks, about **3.74 TB/s combined theoretical bandwidth** before any overhead. This is an optimistic estimate for this dense, single-stream path, not a measured bandwidth or a limit for all possible architectures.

## Update review

- [OpenUncensored `c3dfca9`](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored/commit/c3dfca9ffb812d77a89ea5976565de8da79242dc) changed an API link in the README. The verified `20b65fa` weights remain applicable. The [Meta assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa) revision was unchanged.
- Reviewed [14 newer llama.cpp commits through `b1c0806`](https://github.com/ggml-org/llama.cpp/compare/b4db4ebf88c515e9d525c4065748741e0912e829...b1c080690dc313ba9a326cb485c6cfde5f87acc4). The few-row CUDA work targets MXFP4, not Q8_0. The gated-attention change did not touch Glimmer. No matching Q8 generation improvement was identified. Kept the sealed [#35153 build](https://github.com/ggml-org/llama.cpp/pull/35153); no newer engine benchmark or upgrade is claimed.

## Verification and interruptions

1. The initial sweep stopped (exit 1) when stock Hive returned between configurations after three clean drains. The fourth permission was never issued. `q8-p3`, `q8-p11`, `q8-d15` and `q8-p5` were **not run**. No process was adopted or forcibly displaced.
2. A fresh check of the empty stock supervisor preceded a new `q8-p7` load. Feature, timing and holdout checks completed. The monitor then hit `ProcessLookupError` reading a disappearing `/proc/*/stat` entry during retrieval (exit 1). The permission closed; this request has **no result**. A CPU regression reproduced the error. The [screen check](../../localllm/qwen4/qwen4_release_compare.py) now handles ESRCH as well as ENOENT in that enumeration only. The exact direct miner must still be seen, its identity and the screen rechecked, extra windows refused and permission errors propagated. Only this reviewed source digest changed in the retained [25] and [26] approvals.
3. With fresh gates and full asset hashes, a new stock loopback load passed the long test above. After verified idle shutdown, the exact normal `q8-p7` permission was installed. Stock Hive returned before the final stopped-state check. The coordinator exited 1 **before issuing a start or LAN probe**. It did not launch a duplicate. The normal listener and new UID1000 owner were proved independently.
4. At **09:42:31 UTC**, an independent check (exit 0) verified the same normal owner before and after an idle-only, key-free LAN smoke. Complete streamed `63`, separate reasoning, both orders of red/blue images, typed tool call and result, all effort levels, UI, foreign-Origin rejection and 4/4 cold retrieval at 5,413 tokens passed. A separate Chromium 156 session loaded the composer; an intercepted request showed no effort or budget override. The browser check did not submit generation.

Across 592 loopback samples the lowest free VRAM on any GPU was 10,636 MiB, the least available host memory was 120,890 MiB, and peak temperature was 73°C. The 22 LAN samples stayed at or above 10,638 MiB per GPU. OctaSpace remained active. No renter, service, power, clock, driver, reset, reboot or cloud setting action. No trial permission, loopback listener, lease, switch journal, stop marker or queued follow-up remains. Retain NemoChonk [26] with its two fixed 512K F16 slots and MTP off, Qwen4 [25] and Unsloth [24]. Swift remains the installation default. Dated evidence never authorizes a later launch or stop.
