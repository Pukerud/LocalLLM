# Qwen4 Heretic Q8_0: tuning Strata 0.1.89 on four RTX 3090s

**Follow-up:** [The remaining five settings completed against a new reference](QWEN4_HERETIC_20261221_FINISH89.md). This report preserves the first window only.

**Keep HostLLM [25] / Hive [13] on 0.1.74 `quad-4-cuda74-overlap`.** The best measured 0.1.89 configuration won five of five paired rounds, with a median speedup of **3.66%**. It read long prompts **8.93% faster** but generated tokens slightly more slowly. Both tuned configurations lost the same four short-answer passes. Neither met the quality requirement. This was a **partial sweep**, not a measurement of the engine's upper limit.

[Machine-readable measurements](../../results/qwen4-heretic-tuning89-20261221.json) · [Earlier direct replacement tests](QWEN4_HERETIC_20261221_CUDA89.md) · [Upstream v0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37)

## What changed

This comparison used a **fresh isolated 0.1.74 reference** and two freshly loaded 0.1.89 engines, all on the same worker and loopback endpoint under ordinary UID1000 Hive supervision. The [earlier comparison](QWEN4_HERETIC_20261221_CUDA89.md) used a different reference and different request nonces. Its numbers are not part of this ranking.

- **Reference:** 0.1.74, physical order 0/1/3/2, layer boundaries 8/20/32. Four serving slots, two decode groups, 2,048-token prefill cap and concurrent reads from 8,192 tokens.
- **Fused:** signed 0.1.89 engine, RTX30 exact mode, same split. Enabled `STRATA_QFUSE`, `STRATA_PLE_COMPACT` and `STRATA_PLE_COPY_STREAM`. These settings fuse activation packing and change how Engram rows are transferred; they do not change the stored target weights. Fast KQP, W8A8 prefill, route-tail skipping, elastic KV and the approximate attention switch stayed off.
- **Balanced:** same 0.1.89 settings, changing only the layer boundaries to **9/20/31** (9/11/11/9 layers). This was the fastest completed case.

All three retained Control 0.1.74, CUDA 12.9 libraries, the 32,640 MiB host expert arena and 10,240/10,240 resident experts. No `--mmap-experts`: that option blocked concurrent reads in the earlier test. Same Heretic **Q8_0** target and Q8 Engram, tokenizer, chat template, BF16 CPU vision, native 1,048,576 configured positions, INT8 KV with 32,768 resident positions, 16 GiB/eight histories, token fitting and uncapped API default. `q4_lite` describes model geometry, not Q4 weights. No MTP or DFlash2 model. All three used the same built-in target-verified suffix lookup (`lookup=3`).

## Matched performance

Medians except where noted. Last column compares the balanced and reference columns, not paired ratios. Combined rates include the whole group wall time, including prefill, and are not per-user generation rates.

| Metric | .74 reference | .89 fused | .89 balanced | Balanced vs .74 |
|---|---:|---:|---:|---:|
| 3,508 input: prefill tok/s | 4,668.0 | 4,880.4 | 5,025.8 | +7.67% |
| 3,508 input: generation tok/s | 131.8 | 129.9 | 130.9 | −0.68% |
| 3,508 input: first token | 0.772 s | 0.732 s | 0.710 s | −8.09% |
| 28,588 input: prefill tok/s | 10,135.8 | 10,584.6 | 11,040.8 | +8.93% |
| 28,588 input: generation tok/s | 123.9 | 120.6 | 123.1 | −0.65% |
| 28,588 input: first token | 2.853 s | 2.725 s | 2.615 s | −8.35% |
| Four clients, 512 output each, combined tok/s | 243.67 | 244.51 | 245.40 | +0.71% |
| Mixed, three short and one long, combined tok/s | 106.38 | 110.09 | 112.90 | +6.14% |
| Sum of 20 scored workload durations | 111.470 s | 109.841 s | 107.632 s | −3.44% |

Each arm completed 106 requests. A complete warm-up round was recorded and excluded, then **50 matching timed streams per arm**, 426,340 prompt tokens and 16,000 generated, zero KV reuse. The two solo and the four mixed streams generated 192 tokens each per round. The uniform burst used four 3,515-token inputs with 512 output each. The caps were fixture-only. Native occupancy reached four with zero observed queue in every scored burst. Request digests and token counts matched across timed arms, including warm-up.

The [decision code](../../localllm/qwen4/release89_comparison.py) takes the geometric mean of the four reference/candidate wall-time ratios in each round, then the median of those five scores. This weights workloads equally, unlike adding their durations. The fused changes were −0.72%, +0.99%, +1.90%, +2.54%, +3.00%. Balanced: **+3.38%, +3.63%, +3.66%, +4.13%, +3.99%**. Sequential loads on one worker are not a confidence interval.

A candidate needs a median gain over 1%, at least four wins, lower total wall time, no workload more than 5% slower and no loss over 2% in solo decode or paired four-client throughput. Fused also failed the long-prompt decode limit (−2.66%). Balanced cleared the speed checks. A speed win cannot compensate for a lost answer. Neither qualified for the two additional LAN confirmation rounds.

## Quality and responsiveness

| Independent check | .74 | .89 fused | .89 balanced |
|---|---:|---:|---:|
| Short exact matches, thinking off | 16/20 | 12/20 | 12/20 |
| High effort: bare integer / single number allowing wrappers | 3/8 · 5/8 | 3/8 · 5/8 | 3/8 · 5/8 |
| Exact repeated-list copies | 3/3 | 3/3 | 3/3 |
| Cold ordered retrieval at 49,146 input | 4/4 | 4/4 | 4/4 |
| Worst active-writer SSE gap during joining read | 0.105 s | 0.103 s | 0.103 s |
| Joining reader first token | 3.171 s | 3.117 s | 2.950 s |
| Native rows decoded during the join | 538 | 568 | 519 |
| Minimum free VRAM on tightest card | 6,587 MiB | 8,009 MiB | 8,910 MiB |
| Minimum available host RAM | 26,944 MiB | 28,414 MiB | 28,592 MiB |

Both candidates lost [short questions](../../tests/qwen4_cuda89_client.py) **6, 8, 9 and 18**: letter order, least common multiple, square sequence and train distance. Short grading required the expected answer after trimming and case folding, a normal stop and a 48-token limit. Only pass flags were saved for those answers, so the misses cannot be attributed to content versus formatting or truncation. The shared fixture used a single seed. Subsequent test code records request digests, counts and finish reasons; those fields were not reconstructed for this run. This small set does not measure general intelligence.

The eight [high-effort requests](../../tests/qwen4_cuda89_reasoning.py) matched by digest and prompt count (793 total). Each candidate preserved all prior passes under both grading rules. Six of eight trimmed final-answer hashes matched .74. All arms passed streamed `63`, parsed reasoning, ordered images in both directions, allowlisted synthetic tool/result, JSON, UI, foreign Host/Origin rejection and cached arithmetic (3,500 of 3,525 positions reused). Copy controls accepted 501 of 657 lookup offers on each arm. The copy test was not part of the speed vote.

Three active writers each produced 384 tokens while a cold 28,578-token request joined. All three emitted during prefill on every arm. Peak observed temperature was 75 °C throughout the completed comparisons. No million-token load, simultaneous full windows, soak or general agent-quality claim.

## Interruption, remaining settings and restoration

Two incomplete production-reference attempts were discarded. A read-only menu probe could reproduce an extra process seen by the ownership check, and an outside connection interrupted the other attempt. Only fresh isolated data were scored. No client or ownership check was relaxed.

At 20:53:21 UTC OctaSpace issued `miner stop` during the **1,024-token** prefill profile's startup. The experiment stopped on the Hive marker change (exit 1). OctaSpace issued `miner start` at 20:53:39. The cause is unknown. No new GPU fault was observed. The independent check found a fresh stock owner on the loopback permission with **zero requests**. It was not adopted for benchmarking. After fresh ownership, launch-token, ancestry, API idle, hardware, rental, selector and package checks, only its exact supervisor received pidfd TERM. A new normal .74 contract replaced the temporary permission after complete drain. Stock Hive reloaded .74 at **21:05:44 UTC**.

An independent 12-request key-free LAN check passed at 21:06:18: text, reasoning, ordered BF16 vision, validated tools, JSON, UI, Host/Origin rejection, four occupied slots and 4/4 cold retrieval at **49,150** input tokens. A further post-source check at 21:13:45 returned SSE `63` in 0.298 s. The selector and .74 serving configuration were preserved.

[Four other settings](../../localllm/qwen4/qwen4_cuda89.py) were prepared but **not benchmarked**: batch kernels, 3,072-token pipelined prefill with 10/20/30 cuts, suffix lookup up to six tokens, and a balanced compatibility control disabling eight new [SM86 defaults](https://github.com/Niko1221/Strata/blob/v0.2.37/engine/src/core/nv_defaults.cpp#L118-L158). The compatibility control tests a hypothesis, not a diagnosed cause. The initial pipeline forecast was below the 5,120 MiB per-card margin; additional measurements would be required before loading it. A separate preflight stopped on API activity before opening another comparison. No second switch or retry was queued.

GPU-hidden UID1000 validation passed: full asset checks, signed engine metadata, real tokenizer, scripted Control and CPU vision, 768 Python tests run (four skipped) and eight shell suites. The initial code update refreshed only the reviewed source digests in the Qwen4, NemoChonk and Glimmer permissions. The compatibility control changed only the Qwen4 source digest. No admission, renter, GPU settings, cloud, other-model configuration or history changes. Normal .74 is selected; no temporary permission, loopback server, lease, journal, stop marker or experiment remains. Never reuse old grants, controllers or saved identities.

[Measurement client](../../tests/qwen4_tune89_client.py) · [Tests](../../tests/test_qwen4_tune89.py) · [Machine-readable measurements](../../results/qwen4-heretic-tuning89-20261221.json)
