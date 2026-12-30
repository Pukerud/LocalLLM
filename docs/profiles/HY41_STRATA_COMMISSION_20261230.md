# HY4.1-Flash · combined GPU trial and boundary hold · 30 December 2026

**Installed, not serving.** At 11:02:45 UTC both endpoints were empty, all four GPUs were free and OctaSpace admission was active. The combined runtime `d412d005` passed the primary loopback suite. A separate High follow-up check stopped before the 65,536-token test. Neither an installed runtime nor a successful loopback request authorizes chat.

[All numeric measurements](../../results/hy41-strata-commission-20261230.json) · [Earlier tuned measurements](../../results/hy41-strata-matched-20261230.json) · [Build and memory accounting](HY41_STRATA_COMBINED_20261230.md)

## What changed on the worker

- Stock Hive had already used the 09:30:38 RUN to serve tuned `199b3749`. Both slots and both ports were checked for clients. At 10:03:07 the exact idle normal approval was withdrawn for maintenance. Its supervisor had exited by 10:03:13. No miner command, signal to the serving pair, marker change or pause lease.
- With the worker inactive, its checkout was detached at the [primary trial controller](https://github.com/Pukerud/LocalLLM/tree/ce531b7e723b3a2da1d8cbd85c2692fd46eb7db6). At 10:04:15 the fourth runtime was installed alongside `4a784b40`, `1f1905f4` and `199b3749`. The controller checked the release and genuine stock wrapper independently. Worker `main` stayed at `50c0fee`.
- The model remains a single GSQ-RCO Q3_K_S trunk with the merged GCSA F16 projections, BF16 Engram, Q8 CPU vision and two independent 1,048,576-position Q4 caches on four RTX 3090s. The 65,536-token cutoff applies to the new checkpoint path, not to the context limit. Neither full window was filled.

## Primary loopback trial · 10:04:48–10:23:21 UTC

The full audit took 221.833 s. Loopback readiness followed the separate temporary permission by 64.276 s. Reaching READY required the checked single-token projections to match the previous GPU kernel, plus finite, byte-identical original-tail replay logits on both slots. These checks do not establish equivalence on every continuation.

All nine groups completed: controls and High/Off, reasoning, printed vision, mixed image/text, paired retrieval, competing work, cancellation/reuse, solo High and paired High. Then six timing modes ran three times each. The trial closed cleanly, and a separate check at 10:23:48 found no trial, clients, GPU work or permission. Across 1,194 guarded samples the peak was 68°C; free VRAM minima were 6,954 / 5,184 / 5,264 / 5,261 MiB and available RAM stayed at or above 108,750 MiB.

### High follow-ups with visible history only

Each row is **one** changed question and its identical forced-cold control. The check compared the answer, reasoning, emission count and prompt length privately. The two paired questions overlapped on different slots. Editing their histories caused full reads of 2,725 and 2,722 tokens with zero reuse.

| Request | Input / reused / read | Setup wall | Warm / cold first delta | Warm / cold wall | Cold ÷ warm wall |
|---|---:|---:|---:|---:|---:|
| Solo | 8,702 / 8,672 / 30 | 53.47 s | 0.179 / 46.941 s | 4.697 / 51.352 s | 10.93× |
| Paired A | 2,718 / 2,688 / 30 | 37.45 s | 0.343 / 28.751 s | 11.216 / 39.253 s | 3.50× |
| Paired B | 2,715 / 2,688 / 27 | 38.57 s | 0.172 / 28.587 s | 10.063 / 38.148 s | 3.79× |

The first delta may be reasoning, not a visible answer. The solo exchange including setup improved by 1.80×, not 10.93×. These observations demonstrate saved prompt work, not repeatability, faster generation or equivalence at the resident boundary.

### Throughput and interruptions

The earlier tuned trial used the same 32-token quantum, seed, prompt sizes and output targets. These are three-run medians against a historical control, not interleaved ABBA runs. Solo decode divides 127 intervals by native decode time for 128 emissions. Paired throughput divides all emissions by group elapsed wall time. All runs and tail measurements are retained.

| Metric | Tuned | Combined |
|---|---:|---:|
| Solo greedy decode, tok/s | 45.239 | 45.496 |
| Solo sampled decode, tok/s | 41.372 | 41.592 |
| Paired greedy wall, tok/s | 41.310 | 41.532 |
| Paired sampled wall, tok/s | 38.083 | 38.121 |
| Cold 7,092-token prefill, tok/s | 184.343 | 184.275 |
| Short reply while a lookup joins, s | 7.8996 | 7.8927 |
| Worst visible gap during the join, ms | 195.903 | 195.746 |
| Worst paired greedy visible gap, ms | 196.612 | 140.312 |
| **Worst paired sampled visible gap, ms** | **145.519** | **199.040** |

New-token rates changed by less than 1%. No isolated kernel benefit or 100× decode gain is established. **Sampled pair pauses require review:** the worst visible gap rose 36.8%, above the 10% review threshold for that mode. The combined 47-token stream had two pauses over 100 ms in each run, with maxima of 199.040, 198.978 and 198.999 ms. Native gaps were similar. The maximum across *all* modes increased only from 196.612 to 199.040 ms; that aggregate hides the mode-specific regression. Neither cause nor statistical significance is established.

## Separate boundary test · HOLD

The [supplemental trial controller](https://github.com/Pukerud/LocalLLM/tree/344f33951a80ed36aff4af44f3359589a63ac986) was checked out while inactive. It used the same runtime but a distinct full audit (221.939 s) and foreground permission (64.472 s to loopback). At 10:40:41 the first group, `carry_edges`, refused a response. The group tested prompts of 2,690 and 2,691 tokens, where the indexer ends with two or three tokens left in a group of four. No partial score. The GPU test of reuse at 65,536 and rejection at 65,561 **did not run**. Independent inspection at 10:41:23 verified empty service and no authority, not a successful trial close.

The original check combined answer, stop, timing, cache and other counters. The traceback did not identify which request or condition failed. In the sealed Python 3.10.12 fixture the third frame was the thread-pool worker, not a follow-up call site. Four different faults at each of six steps produced the same six line numbers. The pinned tokenizer encoded all 1,110 possible one-, two- and three-digit strings as one token each. Neither result establishes the GPU failure's cause.

[Offline diagnostic change](https://github.com/Pukerud/LocalLLM/tree/266440fa17850c8cf3240fd40b4ce2ae56b70037) adds the request ordinal and failed check number to refusals without sending private values. All 182 injected faults stopped without credit. The packaged CPU handler passed both groups with synthetic responses; 732 regression tests ran with six skips, five worker-specific modules excluded and eight shell suites passed. This change was not installed. No GPU retry was made.

## Handoff

Worker HEAD is detached at `344f339`, trial-only. Keep all four releases and unrelated approvals. Do not merge trial authority, reuse partial results, recreate the old approval, force a restart or alter a claim. There is no scheduled retry. A new supervised test requires separate approval and a fresh full audit. Resolve both the boundary hold and the sampled-pair pauses before normal promotion. LAN service requires a separate reviewed controller, exact permission, a genuine unclaimed RUN and independent LAN text, vision and telemetry checks. The old RUN is consumed; a restart alone cannot authorize this build.
