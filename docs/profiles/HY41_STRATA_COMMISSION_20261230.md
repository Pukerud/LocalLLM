# HY4.1-Flash · native and combined GPU trials · 30 December 2026

## Tuned restoration

**Chat back online at 17:34:11 UTC.** The operator requested restoration and a fresh Hive RUN. After idle and ownership checks, one graceful stock stop completed at 17:22:07. Hive had already created its own new RUN at 17:22:08 when the stopped-state check failed. The operator script did **not** send a second start. Independent inspection confirmed new stock ancestry, no claim on the new RUN, all eight prior claims preserved, unchanged selection, admission and five installations.

The inactive checkout moved to [tuned-only `32c68dc`](https://github.com/Pukerud/LocalLLM/tree/32c68dc79a07bbbc06f4622b6e0d8d5a42de2db7) at 17:24:36, leaving worker main unchanged. The independent readback passed, the fresh 198,353,767,200-byte audit took 217.002 s and a new boot-bound schema-2 permission was issued at 17:29:45. Stock Hive claimed the RUN, verified again and served `199b3749` on four GPUs, 262.30 s from claim to LAN confirmation. Both slots were idle at readiness. An initial client-side status check looked for slot fields outside `gsq` and stopped before inference. One key-free LAN text request then answered correctly with normal stop in 0.4304 s. No extended tests, benchmark or trial promotion. Do not replay these steps or update a serving checkout.

## Native trial

**Candidate held. Chat was offline at the time.** At 16:23:24 UTC the only approved `da6b2001` trial stopped on the paired vision check. Controls and reasoning passed. **None of the 24 benchmark runs started.** [Numerical evidence](../../results/hy41-strata-native-20261230.json).

- After verifying idle ownership, the exact tuned permission was withdrawn at 16:13:33. Stock Hive drained the service by 16:13:42. The inactive checkout moved to [trial-only `15efb47`](https://github.com/Pukerud/LocalLLM/tree/15efb47aa981f7a5efa8ec270c2712e61f7872b1); worker `main` stayed at `50c0fee`. The fifth runtime was added at 16:14:53. An initial wrapper check stopped before any audit or launch. Independent inspection during stock backoff verified all five releases.
- The full audit took 204.431 s. Loopback readiness took 41.213 s after the grant, including the pinned/pageable readback and sampler checks on primer rows. No change to the model, precision, templates, sampling defaults or either 1M context.
- One unrestricted High answer reached **42.879 tok/s** versus [tuned `199b3749`](https://github.com/Pukerud/pi-profile/blob/71a299eac29fde83c3f4a8e1bb0156a79c305b5f/reports/2026-12-30-hy41-high-reference.json) **40.036**. Both were correct, cold and stopped: 50 emissions, 48 reasoning tokens, 49 intervals in 1,142.747 vs 1,223.911 ms. First visible / complete: 1.318 / 1.340 s on loopback vs 1.485 / 1.509 s on LAN. The 7.1% decode difference is one observation, not an established gain. The three greedy reasoning checks each took longer than in the [historical tuned loopback trial](../../results/hy41-strata-matched-20261230.json): 31.4090 vs 30.5614 s in total, same counts but opposite slot assignments. These are wall times, not decode rates.
- The reported vision answer stopped normally, contained both expected words and failed the exact single five-digit number check. The [original checker](https://github.com/Pukerud/LocalLLM/blob/15efb47aa981f7a5efa8ec270c2712e61f7872b1/tests/hy41_strata_quality.py#L62-L69) evaluated that check **before** slot, sampler and cache accounting. The request asked for greedy decoding, which would bypass the new draw optimization. The random labels, reply, slot, peer outcome and cause are unknown. The earlier tuned pass was not a replay of these images.
- The [offline diagnostic](https://github.com/Pukerud/LocalLLM/tree/b938808c012b5873f475163f34ddaf7d71591bc4) distinguished 126 synthetic combinations that gave the same old failure lines and flags. It reports each slot and digit category, not text. Only the two fully correct slot permutations passed 2,048 verdict cases. Both packages produced identical resized pixels for 132 labels; serial versus paired CPU projection on one pair matched all 921,600 floats with **synthetic** tensors. This does not verify model OCR or clear the hold. The diagnostic is not installed.

At 16:24:05 an independent check confirmed cleanup, not a successful qualification. At 16:52:04 admission was active, both ports empty, no Docker or GPU jobs, tuned permission absent and the same claimed 13:46:08 RUN. No forced restart or queued action. Preserve all five releases and claims. A return to tuned needs separate approval, a genuine new unused RUN, the [five-release tuned-only controller](https://github.com/Pukerud/LocalLLM/tree/32c68dc79a07bbbc06f4622b6e0d8d5a42de2db7), fresh full checks and a new exact permission. Do not replay the four-release recovery or retry the trial.

## Earlier service and combined trials

Tuned chat was restored at 14:15:27 UTC, verified at 14:16:14 and subsequently withdrawn for the native trial. [Historical recovery and checks](#handoff).

The installed combined runtime `d412d005` passed the primary loopback suite. Both supplemental trials stopped before 65,536 tokens. The [diagnostic evidence](../../results/hy41-strata-boundary-20261230.json) identifies a finish check on a new High prompt, not a failed checkpoint restore. No combined launch permission remains.

[Primary and first supplemental measurements](../../results/hy41-strata-commission-20261230.json) · [Earlier tuned measurements](../../results/hy41-strata-matched-20261230.json) · [Build and memory accounting](HY41_STRATA_COMBINED_20261230.md)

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

### Why admission order matters

In all 12 earlier greedy and sampled pairs, the stream with the shorter time to first delta also had the longest visible pause. When that stream used slot 0, it had two gaps over 100 ms; on slot 1 it had one. The other stream had none. All three tuned sampled runs had the shorter first-delta time on slot 1; all three combined sampled runs had it on slot 0. For greedy pairs the pattern reversed. The benchmark starts clients at a barrier but does not record native admission order. Comparing by prompt size alone cannot control for this difference.

On a separate CPU, the two [scheduler](../../scripts/hy41-strata/gsq_dual.inc) variants made identical decisions with matched input order. We tested both 45/47-token slot assignments and both leading slots, admitting the second request after the first 32-token tile. Each of the eight traces covered 258 calls (two prompt calls and 127 decode calls per slot). With slot 0 ahead, two peer reads interrupted its first two decode intervals: 32 tokens, then 13 or 15. With slot 1 ahead, only the 13- or 15-token tail interrupted its first interval. This is a plausible source of variability, **not** proof of historical ordering, GPU timing or a reason to waive the 10% threshold. A future controlled comparison should record admission order and cover both leads on both builds.

## First boundary test · HOLD

The [supplemental trial controller](https://github.com/Pukerud/LocalLLM/tree/344f33951a80ed36aff4af44f3359589a63ac986) was checked out while inactive. It used the same runtime but a distinct full audit (221.939 s) and foreground permission (64.472 s to loopback). At 10:40:41 the first group, `carry_edges`, refused a response. The group tested prompts of 2,690 and 2,691 tokens, where the indexer ends with two or three tokens left in a group of four. No partial score. The GPU test of reuse at 65,536 and rejection at 65,561 **did not run**. Independent inspection at 10:41:23 verified empty service and no authority, not a successful trial close.

The original check combined answer, stop, timing, cache and other counters. The traceback did not identify which request or condition failed. In the sealed Python 3.10.12 fixture the third frame was the thread-pool worker, not a follow-up call site. Four different faults at each of six steps produced the same six line numbers. The pinned tokenizer encoded all 1,110 possible one-, two- and three-digit strings as one token each. Neither result establishes the GPU failure's cause.

The [first diagnostic change](https://github.com/Pukerud/LocalLLM/tree/266440fa17850c8cf3240fd40b4ce2ae56b70037) added a request number and failed check number without sending private values. It rejected 182 injected faults. It cannot identify the cause of the original refusal.

## Separately approved diagnostic test · 11:14–11:21 UTC · HOLD

The operator authorized one new supervised attempt. With the worker idle and Hive in control, the checkout moved to the [reviewed diagnostic controller](https://github.com/Pukerud/LocalLLM/tree/369dabae29454c5cd97b10f3d3b013826a4ddbb2). Its executable policy was identical to `266440f`. All four releases and the normal claim were preserved. A complete new audit took 220.412 s. A fresh private permission brought up loopback in 64.759 s. No change to model, runtime, sampling, deadlines or acceptance rules.

At 11:20:46, `carry_edges` stopped on **request 4, check 12**. The 2,690-token setup, follow-up and cold control had returned before this request. The failing request was the 2,691-token **setup**, with caching enabled but zero reuse. The [client](https://github.com/Pukerud/LocalLLM/blob/369dabae29454c5cd97b10f3d3b013826a4ddbb2/tests/hy41_combined_turns.py#L40-L67) had already checked all 2,691 input tokens were read, no overlap, matching emission counts in the range 2–768, greedy seed 921 and EOS enabled. The API and native results did not both report `stop`. The refusal contained neither finish value nor the exact emission count. It preceded checks of reasoning, answer and durations. It does not establish truncation, an incorrect answer or a GPU fault.

No partial credit or successful close. The second follow-up and both resident-boundary cases were never reached. An independent check at 11:21:19 confirmed no permission, clients, listeners, competing work or GPU processes. This test consumed the approval. It was not repeated.

### What reproduced offline

Using the packaged HTTP handler, tokenizer, sealed client and synthetic forward on a separate CPU, we changed only the **last token** between two 768-emission streams. The service recognized both the normal EOS (120025) and the alternate end-of-turn marker (120008); the pinned GGUF and [parallel drain](https://github.com/Pukerud/LocalLLM/blob/369dabae29454c5cd97b10f3d3b013826a4ddbb2/scripts/hy41-strata/trial_frontend.py#L27-L36) recognized only 120025. A third stream used a different sequence without a stop token. No finish fields were edited in these three controls.

| Scripted ending at 768 | API / native | Tested check | [Offline revision](https://github.com/Pukerud/LocalLLM/tree/ed07224ce5911ea30648ea68af0eeff707c99278) |
|---|---|---:|---:|
| Normal EOS | stop / stop | pass | pass |
| Alternate end of turn | stop / length | 12 | 25 |
| No stop | length / length | 12 | 23 |

A separate injected `length / length` below the cap maps to 24. The new code still requires both stops, retains the same seven-byte refusal packet and does not reveal text or raw finish values. It rejected all 212 injected faults and ten malformed refusals. Both synthetic groups passed; 732 regression tests ran with six skips and five worker-specific modules excluded, and eight shell suites passed. **The changed diagnostics are not installed.** The controls show why the live failure is ambiguous, not which token was generated. No cap, EOS policy or runtime was changed.

## Separate CPU experiments

[Sanitized results, including all 16 admission cases](../../results/hy41-strata-offline-20261230.json). The two experiments and the recovery controller below each start from `a32d9b6`. Only the tuned recovery controller subsequently went to the worker. Neither experiment is installed.

**End markers.** The [stop-policy experiment](https://github.com/Pukerud/LocalLLM/tree/c94ea9893c7e525cdb6118749f703e8f88ad617b/scripts/hy41-stops) used the packaged handler, native option parser and host sampler with synthetic logits. In a disposable copy, both the scheduler and parallel result reader recognized the same two endings as the API. With an alternate ending at emission 768 the result changed from `stop / length` to `stop / stop`. Ordinary EOS still passed at 768. Both endings also passed at 55 in the modified copy. Without an ending, both versions still reported `length / length` at 768. No finish fields were rewritten.

The fixture checked ignored endings, two ways to interrupt a consumer, a separate socket disconnect, peer completion, cache accounting and all seven scripted quality groups and 18 timing cases. This corrects the synthetic disagreement, **not** genuine output exhaustion. It does not identify the live failure. The argument check only accepts fixture paths. A production change would need a separately reviewed release and qualification.

**Short prompts.** The [order experiment](https://github.com/Pukerud/LocalLLM/tree/48e345425c508ab9424f5d814283df89ebad0f63/scripts/hy41-order) compared both controls and a modified combined scheduler. The controls agreed in all 16 cases. Only two changed: slot 0 was exactly one pass ahead when slot 1 joined, with either prompt assignment. Running slot 1 first through paired decode moved its 32-token read ahead of slot 0’s first emission. The 13- or 15-token tail still interrupted the stream.

| Forward call, counted from first request work | Controls | Modified |
|---|---:|---:|
| First emission, slot 0 | 2 | 3 |
| First emission, slot 1 | 5 | 4 |
| Total, 128 emissions per slot | 258 | 258 |

Slot 0 therefore waits for one extra full read before it emits. Later arrivals did not benefit. The test verified each slot’s turns and overlap, eight additional size cases, cancellation, replacement and cached-prefix behavior. A separate asynchronous queue test covered long reads and checkpoint faults. No GPU time was measured. The **199.040 ms** sampled pause still exceeds the **160.071 ms** review limit (rounded). A future comparison must match actual admission phases and measure both clients’ first delta, first visible content, pauses, wall time and new-token rates.

In the JSON, `worst_visible_ms` is ordered tuned then combined. Each `observations` row is `[prompt lengths, first admitted slot, delay in passes, control first calls, control peer reads, modified first calls, modified peer reads]`. Pairs are in slot order. Peer reads are token counts strictly between that slot’s first and last emissions. These are work positions, not timings.

## Handoff

**Historical four-release tuned service, superseded by the [native trial](#native-trial).** The worker moved from trial-only `369daba` to detached `e92b087`; its `main` remained `50c0fee`. The [tuned recovery controller](https://github.com/Pukerud/LocalLLM/tree/e92b0876d985b4b3020a2212f83602f8e9fcd134) targets only `199b3749`. It rejects commissioning, fallback, conflicting permissions and the retired grant format. CPU checks used copies of all four inventories and required 12 distinct installation directories. The new schema binds the other three installations as well as the serving release. The reviewed controller is not on this repository’s main branch.

- At 13:00:11 one Docker workload blocked recovery; GPU jobs were not queried. At 13:57:48 Docker and GPU process counts were zero. Independent stock checks confirmed a **new unclaimed 13:46:08 RUN**, idle endpoints, active admission, current hardware and all four installations. The old 09:30:38 claim was not reset.
- An initial operational review held the observer for a naming collision and other concerns. The revised transaction received conditional clearance. A local stdin failure occurred before SSH; no worker action or grant was sent on that invocation. The authenticated source transition completed in inactive stock backoff under both locks at 14:06:09. Independent readback passed at 14:06:29.
- The complete GPU-hidden UID1000 audit of 198,353,767,200 serving bytes and release inputs took **225.961 s**. The same proof and unused RUN were required before, after and under both locks. A fresh schema-2 boot-bound permission was issued at 14:10:50 and checked against the exact sorted JSON bytes. The controller itself compares parsed JSON, so do not rely on it to reject duplicate keys; no experimental reader change was deployed.
- The genuine stock child claimed the RUN and verified again. LAN readiness was observed **273.67 s after the claim**. Host and Origin filtering, Off (0.3991 s), High (2.0694 s), simultaneous vision/text (1.6767/6.4437 s, distinct slots, no queue), dashboard and filtered four-GPU telemetry passed. Both slots were idle at final readback. These are functional checks, not a decode benchmark.
- The [separate sampler experiment](https://github.com/Pukerud/LocalLLM/tree/5f1b46780205fc1f3be0556dab7180aa54f2dc2d/scripts/hy41-draw) measured synthetic CPU rows only. Neither the 100× generation goal nor a one-minute start was achieved.

Each final offline tree ran 732 Python tests (six skips; five worker-specific modules excluded) and passed eight shell suites. An earlier recovery development run failed an unrelated Orca process-identity fixture; the unchanged test passed on the final tree. Those original reviews covered offline publication only. The subsequent live recovery had a separate operational review.

No experimental retry is scheduled. Preserve genuine stock operation, one claim and a fresh full verification per RUN, every release and unrelated approval. Do not merge trial authority, reuse partial checks, recreate the withdrawn grant, change a marker or claim, pause admission or force a restart. A restart alone cannot authorize chat. **Combined promotion remains blocked** by the unfinished boundary tests and paired sampled regression. A further GPU test requires its own explicit approval and fresh full audit.
