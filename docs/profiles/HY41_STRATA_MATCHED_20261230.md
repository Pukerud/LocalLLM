# HY4.1 Strata · matched four-GPU comparison · 30 December 2026

**The tuned build improved sampled generation and responsiveness under competing prefill.** Greedy throughput and cold lookup time were effectively unchanged. Both arms passed all seven quality groups and all 18 timed runs on the same four RTX 3090s. [Every observation, including slow runs](../../results/hy41-strata-matched-20261230.json) is retained. These are loopback measurements, not LAN measurements.

**Later handoff:** [Normal LAN serving, Monitor/About and recovery](HY41_STRATA_RECOVERY_20261230.md) were verified after a new full audit and separate permission. The later controller adds a normal-only exception for one reviewed audio container. The timing results here are for the original Docker-empty loopback trials.

**Historical hold, 01:11:48 UTC:** Chat remained offline. A new genuine RUN began at 00:56:19. Independent checks confirmed an unused launch and the installed normal route at 01:00:56. The full input audit began at 01:01:17 and stopped at 01:02:04 when a Docker workload appeared. No grant was issued and no launch was attempted. The workload remained active at this observation; both listeners were closed. No automatic action or partial audit reuse. A later normal decision needs a fresh unclaimed RUN and all checks again. The [offline follow-up experiment](../../scripts/hy41-followup/README.md) is separate from these GPU results and was not installed.

**Historical deployment at 00:30:11 UTC:** the worker had the [separately reviewed normal controller](https://github.com/Pukerud/LocalLLM/commit/d5cb11ced3a855253ec339b58d0dbad5f793a455), dashboard and tuned runtime installed, but neither listener was up. The genuine Hive RUN had already launched the previous normal service. No new grant, queued action, automatic fallback or second attempt. A fresh, unclaimed stock RUN, independent preflight and a new exact permission are required before LAN verification. A selected menu entry alone does not mean the service is running.

## Results

| Measurement | Async control `1f1905f4` | Tuned `199b3749` |
|---|---:|---:|
| Sampled solo decode, tok/s | 32.873 | **41.372** |
| Sampled solo including prompt, tok/s | 30.764 | **38.097** |
| Sampled pair, combined wall tok/s | 30.741 | **38.083** |
| Sampled pair, decode tok/s by request | 16.225 / 16.254 | 20.375 / 20.691 |
| Greedy solo decode, tok/s | 45.278 | 45.239 |
| Greedy solo including prompt, tok/s | 41.381 | 41.356 |
| Greedy pair, combined wall tok/s | 41.207 | 41.310 |
| Greedy pair, decode tok/s by request | 21.604 / 21.895 | 22.697 / 21.689 |
| Cold 7,092-token lookup, prefill tok/s | 184.286 | 184.343 |
| Cold lookup, time to first token | 38.4931 s | 38.4814 s |
| Cold lookup, wall time | 39.0276 s | 39.0117 s |

Three observations per cell, reported as medians. **+25.85% sampled solo decode and +23.88% sampled pair wall throughput.** Every tuned sampled observation beat every corresponding control observation. The greedy solo difference was −0.09%; paired wall throughput changed by +0.25%. This is not 100× the retired Q8 baseline or a matched engine comparison.

First-token latency depends on admission order. The first listed greedy request in a pair rose from 0.2894 to 0.6011 s, while the other fell from 0.6019 to 0.2944 s. Grouping by arrival of the first token instead, the median earlier/later times were 0.2894 / 0.6019 → 0.2943 / 0.6011 s. For sampled pairs they were 0.4779 / 0.5961 → 0.4637 / 0.5843 s. Worst visible gap across both streams was 196.969 → 196.612 ms greedy and 157.836 → 145.519 ms sampled.

### What happens when a long prompt arrives during an answer?

After eight visible events of a 128-token answer, another client submitted a cold 7,092-token lookup. The short reply took **66.2% less time** while the long request still took about 41.6 s. The clients occupied both slots without a sampled queue; the long request was reading while the short one decoded. This is not simultaneous decode.

| Measurement | Control | Tuned |
|---|---:|---:|
| Short reply wall times, seconds | 23.2883 / 23.4195 / 23.3920 | 7.8951 / 7.9052 / 7.8996 |
| Median short reply | 23.3920 s | **7.8996 s** |
| Visible gaps over 100 ms from arrival, each run | 113 / 113 / 113 | **29 / 29 / 29** |
| Median of per-run visible p95 gaps from arrival | 200.759 ms | 191.932 ms |
| Worst visible gap from arrival | 398.007 ms | **195.903 ms** |
| Worst native gap on short reply | 201.147 ms | 195.773 ms |
| Joining lookup, time to first token | 41.0910 s | 41.0807 s |
| Joining lookup, wall time | 41.6115 s | 41.6002 s |

The [scheduler](../../scripts/hy41-tuning/turns.patch) spaces out intervening long reads. The main benefit was **fewer** interruptions, not substantially faster individual prompt chunks. Visible SSE content events can contain several tokens; their spacing is not the native token interval. The measurement includes the gap straddling arrival. All six real delayed-arrival runs placed the writer in slot 0. Both slot orders were checked separately in [synthetic traces](HY41_STRATA_TUNING_20261229.md).

## Quality and resources

One pass per arm, not repeated medians. Off and default High arithmetic, Host/Origin controls, three High reasoning tasks (transfer, Python aliasing, SQL nulls), both random printed labels with exact digits, shape and color, ordered image colors, independent paired lookups, competing prompts, cancellation and reuse passed. Both OCR replies and both paired retrieval replies overlapped in decode. These checks do not establish general intelligence, adapter behavior versus a stock model or full-window ingestion.

| Quality check, wall seconds | Control | Tuned |
|---|---:|---:|
| Concurrent OCR | 11.4484 / 11.4732 | 7.4283 / 7.4534 |
| Concurrent text / image | 3.8869 / 2.4438 | 3.7551 / 1.6818 |
| Two 7,092-token lookups | 81.6686 / 81.6455 | 80.3473 / 80.3707 |
| Simultaneous short answer / long lookup | 25.0915 / 42.0354 | 8.4206 / 42.0503 |
| Surviving answer / later slot reuse | 3.6359 / 0.2346 | 3.6210 / 0.2325 |

Both arms recorded the same minimum free VRAM by physical card: **6,970 / 5,184 / 5,264 / 5,261 MiB**, and peaked at **68°C**. Minimum available RAM was 108,913 / 108,801 MiB. All 844 / 832 guard samples stayed within the resource limits. The 128 GiB free-disk reserve remained intact.

## Method and handoff

- Stock-owned, private loopback only, control first then tuned. [Control source](https://github.com/Pukerud/LocalLLM/tree/494bb95bc03760656281241f61aede93fcec51a1) and [loopback-only source](https://github.com/Pukerud/LocalLLM/tree/0befb8b4d3212c4bee7b85eef067cd08b78f471a) had identical [quality](../../tests/hy41_strata_quality.py) and [timing](../../tests/hy41_strata_bench.py) clients. There was no replay or dropped observation. Fixed order, small sample count and different randomized quality challenges limit causal conclusions.
- One [GSQ-RCO Q3_K_S + GCSA trunk](HY41_GSQ_GCSA_20261229.md), 96 F16 targets, BF16 Engram, Q8 CPU vision, 20,992 resident expert slots, device order 0/1/3/2, two independent native 1,048,576-position limits, Q4_0 KV, 65,536 resident positions per slot, chunk 32, six Engram threads, draft off. No fitting or GPU split change. The tuned build combines scheduler, sampler and CPU vision changes. [Nine CUDA text sections differed across clean builds](HY41_STRATA_TUNING_20261229.md) despite unchanged CUDA sources. Each build passed its own real primer; no exhaustive numerical-equivalence claim.
- Cold 45/47-token prompts, 128 emissions, 127 native intervals, thinking off, seed 921. Sampled runs used temperature 0.9, top-p 1, min-p 0 and HTTP top-k −1 for unrestricted HY4 sampling. Only short capped runs ignored EOS. Lookup answers required six exact copies and a normal stop after 24 emissions. Combined wall throughput is total emissions divided by elapsed time from earliest start through final completion, not summed stream rates.
- Full audits took 203.208 / 202.167 s. Permission to loopback took another 37.818 / 40.247 s. These are distinct phases; normal startup in under a minute is not demonstrated. Both trials closed cleanly and returned to the same stock runner. The control's local shell reported a logging error **after** the remote success and end markers. The complete captured records matched the inner log byte-for-byte through that point; independent empty-state checks confirmed the drain. No retest.
- OctaSpace stopped and started Hive at 23:25:43 / 23:25:52 UTC on 29 December. The [previous release](HY41_STRATA_LAN_20261229.md) was verified live and idle at 23:54:23. Only its exact permission was withdrawn at 23:54:26. It drained by 23:54:32. The tuned release was installed beside both predecessors and verified at 00:11:07. The normal controller was fast-forwarded only after clean trial closure. No miner command, marker change, admission pause or lease.
- The normal controller and loopback controller each seal 125 files but have **different** hashes. Neither is the 124-file development branch. The normal seal is `53076e7a8e4840e763183a9c2e9ff1aa015418031a3cb739239168ca4c5ed40b`. Two isolated rehearsals each passed 719 Python tests with six skips, plus eight shell suites. Chrome checked the final normal handler's captured responses with four simulated cards, both idle and active slot badges, six rows, About without sensors and disabled management. No failed requests or page errors. That fixture does not verify real LAN telemetry.
