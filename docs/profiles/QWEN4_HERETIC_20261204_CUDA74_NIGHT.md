# Qwen4 Q8 · four-GPU decode and streaming tuning, 2026-12-04

**Serving result:** HostLLM [25] / Hive [13] is running **`quad-4-cuda74-overlap`** under normal Hive. Same signed 0.1.74 CUDA12 engine, same Heretic Q8_0/Q8 Engram and BF16 CPU vision, same four RTX 3090s (physical order 0/1/3/2, cuts 8/20/32), four slots/two decode groups, native **1,048,576 configured positions**, INT8 KV with 32,768 resident and unchanged history budget. No separate MTP in production. [Sanitized result JSON](../../results/qwen4-heretic-cuda74-night-20261204.json) · [previous plain deployment](QWEN4_HERETIC_20261204_CUDA74_RETRY.md).

**Main win: a long prompt no longer pauses every streaming agent for about three seconds.** Worst writer SSE pause during a cold 28,578-input join went from **2.9168 s to 0.1082 s (27× shorter)**. Two more tests on the serving LAN recipe measured **0.1460 / 0.1066 s**, with 529 / 535 native decoded rows while the reader ingested its prompt. Isolated four-agent throughput was essentially unchanged, not 27× or 100× faster.

## Matched tests

Ran a fresh reference on the actual plain .74 LAN server before the loopback trials. Each completed arm used cold nonces, 3,508 input tokens / 192 output per short request, a mixed burst with three shorts and one 28,588-input request, and two 512-output four-agent bursts with about 3.5K input per request (all four slots observed; no KV reuse on the speed tests). Timings include HTTP, prompt processing, and decode except where labeled native solo. Streaming pauses were measured separately with three active 384-output writers and a cold reader. SSE emissions are not token timestamps. No near-million-token request, no four-full-context capacity claim, no long-run/bit-exact-quality claim. This was a short sequential comparison, not randomized.

| Recipe (all on 0.1.74) | 4 × 192 output, combined tok/s | 4 × 512 output, combined tok/s | 4 × 512 wall | Mixed wall | Worst writer pause during read | Decision |
|---|---:|---:|---:|---:|---:|---|
| Plain two-group reference | 149.31 | 242.28 | 8.454 s | 7.454 s | 2.9168 s | Reference / fallback |
| File-backed experts | 150.43 | 243.48 | 8.412 s | 7.327 s | 2.9699 s | RAM win; speed essentially tied |
| File-backed + one-proposal MTP | 140.83 | 241.90 | 8.467 s | 7.765 s | 3.090 s | Native drafts, but short/mixed and holdout regressions |
| File-backed + four decode groups | — | — | — | — | — | Multi-turn continuity failed; no valid score |
| File-backed + cuts 9/20/31 | 146.35 | 243.99 | 8.394 s | 7.231 s | 2.824 s | No consistent decode win; lost a control answer |
| File-backed + direct/batched state copies | — | — | — | — | — | Multi-turn continuity failed; no valid score |
| **Concurrent long reads (serving)** | **147.64** | **241.56** | **8.478 s** | **7.348 s** | **0.1082 s** | **Streaming win; validated LAN** |
| File-backed + two-proposal MTP | 137.65 | 227.20 | 9.014 s | 7.901 s | 3.080 s | Slower batch, lost a control answer |

The deployed arm enables `STRATA_PIPED_CONCURRENT=1` only for reads of at least 8,192 tokens. The long reader's own TTFT moved **3.005 → 3.171 s** (+5.6%) while writers kept emitting; mixed last TTFT moved **5.341 → 5.469 s**. Worst gap over the *whole* writer stream moved **2.994 → 1.571 s**. The answer for an agent already decoding improves; this is not a general decode throughput gain (−0.3% on the 512-output burst). No model math, precision, quantization or placement needed to change.

## What worked and what did not

- **RAM:** `--mmap-experts` retained 100% GPU expert residency and read the same exact GGUF data via the file cache instead of pinning a duplicate arena. At the last matched samples, host RAM available increased from **26.59 to 58.50 GiB** (+31.91 GiB), with unchanged context, KV and vision. This made full-configuration MTP practical to measure without lowering the 24 GiB benchmark floor. File-backed experts were tested separately and are not enabled in the serving arm.
- **Speculation:** MTP1 kept **1,663/2,417 (68.8%)** proposals across the two long-output bursts. MTP2 kept **2,020/3,647 (55.4%)**. Native 28.6K-input solo decode improved from **124.15 → 153.55 / 157.00 tok/s**, but MTP1 gained no four-agent wall time and MTP2 lost throughput. Both changed which small holdout question failed. The verified solo gain is not a reason to trade away the multi-agent behavior.
- **Placement/copies:** 9/20/31 increased worst-card headroom and posted a small median change, but did not consistently beat the reference and missed a previously passing holdout. Four groups and direct/batched copies failed the cached two-turn synthetic check. The cause of those answer differences wasn't isolated. Nothing with a newly lost check can be promoted solely on a rate.
- **Setup and coordination:** the first reference fixture asked for “the number seven” and expected digits; the model returned the word. Fixed the wording before any GPU candidate. The initial mapped launch was blocked at startup because the old family contract duplicated an outdated recipe list. Made it use the exact registered names and added regressions for wrong source, executable, recipe and parent; didn't relax any identity or fault checks. Only the proven dead record was retired. A later stock start interrupted a drain; the controller closed its grant, and existing supervision restored plain .74. The last three distinct arms were run under fresh checks, without replaying an interrupted controller.
- **Code:** shared the comparison setup, LAN proof and one registered recipe table rather than cloning launch logic. No signed engine rewrite or 50% code reduction: the tested Python diff adds 337 physical lines and removes 96 (net +241, including regression tests). The new coverage matters more than dropping half the code. No unvalidated kernel, 100× claim, or forecast substituted for a result.

## Final verification and limits

Actual key-free LAN tests passed: text `63`, high reasoning, swapped BF16 images, synthetic allowlisted tool callback, JSON, Host/Origin refusals, uncapped default, 4 occupied slots, **49,149 cold tokens / 4 ordered codes**, and a 3,525-token follow-up with **3,500 native reused tokens**. The six-question holdout matched the reference's **5/6 pass pattern**. A normal LAN 4×512 burst measured **238.17 combined tok/s**; the independent repeats confirmed the streaming win on LAN. Peak observed temperature was 75 °C; no current-window GPU fault or OOM-kill was observed. 693 Python regressions (4 skipped), eight shell suites, and native frontend setup checks passed.

Normal Hive owns the .74 overlap service, [24] and other retained approvals stay intact. Renter admission stayed active; no renter, clock, power, reset, reboot, cache purge or history deletion. No temporary listener, permission, lease, selector journal or experiment queued. The 1M capacity remains configured; these experiments tested bounded inputs, not simultaneous full windows.
