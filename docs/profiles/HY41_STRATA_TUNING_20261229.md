# HY4.1 Strata tuning · offline comparison kit · 29 December 2026

**Historical preparation.** The [subsequent four-GPU trials](HY41_STRATA_MATCHED_20261230.md) tested both builds. [Normal deployment, live dashboard and OctaSpace recovery](HY41_STRATA_RECOVERY_20261230.md) supersede the status below.

**No production change during this offline comparison.** The [previously measured service](HY41_STRATA_LAN_20261229.md) still ran the `1f1905f4` async release on worker source `1cd9eb7` at 22:57:26 and 23:24:07 UTC. Both slots were idle, the real Hive chain was intact, Docker was empty and OctaSpace admission was active. No benchmark was sent to that listener. The Monitor/About fix remains undeployed. Do not pull either development controller over a live checkout.

## What was built and verified

The [host candidate](https://github.com/Pukerud/LocalLLM/tree/9ec79fc296a693fbb3ef6c3ded6664cfc83f77cc) is deliberately separate from [the control](https://github.com/Pukerud/LocalLLM/tree/14c5a6aa69b8eb1d7132ad33600bacabea03862e). Both use the same timing and quality clients. The candidate adds three changes to Strata: fewer long reads while the other slot generates, a full-vocabulary sort and greedy scan preserving the sampler rules, and reuse of CPU vision weights across four input rows. No precision, context, draft, memory split or CUDA source change. See [private artifact pins and numeric evidence](../../results/hy41-strata-tuning-20261229.json). No model payloads or binaries are published.

- Recreated 5,200 source files from 5,197 pinned upstream blobs and local changes. Relative to the async baseline, three files changed and two were added. All 207 build steps finished. GCC 11.2.0, NVCC 12.9.86, 61 SM86 images, no PTX, GLIBC floor 2.34. Only the inventory and native executable changed among 499 runtime files. The 192 private Python files matched after unpacking.
- An initial package check did not observe simultaneous vision activity. Both scripted six-token replies could finish before the 120 ms occupancy poll. The corrected fixture enables the existing 600 ms mock projector. No production sleep or change to the two-slot check. Revalidated the same clean compile and verified the private package round trip. The original failed packaging check did not produce a release.
- The two independent builds match in **5,171 of 5,180** CUDA text sections after matching symbols without temporary build identifiers. Seven interleaved Q4_K/Q5_K matrix-vector variants and two prompt GEMM variants (type 20/22) differ. Neither 20 nor 22 appears in the trunk header. No direct `native_mmvq` import appeared in the HY4 archives. That is not execution tracing or proof of equivalence. Keep separate inventories, primer checks and fresh GPU qualification.
- Both controllers passed the GPU-hidden rehearsal. The candidate rejects both normal and commissioning records from both older releases. Both prior inventories were validated with their own bytes on the development host; swapped or duplicated releases failed. The negative tests also cover modified tuning inputs, lost ownership, rentals and same-RUN replay. No worker lifecycle change was performed.

One parallel broad regression refused to signal a disposable child after a process identity mismatch. A separate 100-pair process snapshot check did not reproduce the discrepancy; its cause is unknown. No identity or safety check was relaxed. Both standalone broad runs passed, each with 719 Python tests (six skips, five worker-specific modules excluded) and eight shell suites.

## Measured CPU work, not GPU inference

[The paired comparison](../../tests/hy41_strata_objects.py) links the pinned host objects directly from both clean builds with the same 660 verified headers. It never starts either CUDA engine. Two passes ran on a Ryzen 7 5800H under WSL. Other development work overlapped the first pass. The second ran without another development suite. The test used synthetic logits, generated pixels and a sparse synthetic projector. It did not read serving tensors or perform OCR.

| Component | Pass 1: reference → candidate | Pass 2: reference → candidate |
|---|---:|---:|
| Full vocabulary, median ms/pick | 8.919 → 2.423 | 12.008 → 3.242 |
| Greedy, median ms/pick | 0.090 → 0.055 | 0.114 → 0.055 |
| Unchanged top-20 path, median ms/pick | 0.348 → 0.312 | 0.510 → 0.368 |
| Pair of 448×320 images, median seconds/process | 15.159 → 9.354 | 19.210 → 7.521 |

The full-vocabulary path was **3.68× and 3.70×** faster in these tests. Greedy saved less than 0.06 ms per pick, too little to explain a large increase in greedy decode. Timing differences on the unchanged top-20 path illustrate host variability. All 444 test selections matched in each sampler process. Timings cover 128 post-warmup selections per condition per arm per pass, using ABBA order.

Image size matches the post-resize printed-label test. All 921,600 output floats matched byte for byte. Process times include two independent projections, a cancellation check, process overhead and output. Pooling all six observations per arm gives **15.274 → 8.746 seconds (1.75×)**. The candidate ranged from 7.359 to 16.886 seconds; the slower observation is included. This is not the smaller [earlier synthetic workload](HY41_STRATA_LAN_20261229.md), nor a prediction of end-to-end image latency.

## Which Qwen results transfer?

- [Flash Next GSQ](../../archive/reports/early_strata/GSQ_TUNING_RESULTS.md) improved short decode by about 10% on two cards. That layout does not fit this model. Its **58,581 MiB of routed weights alone** exceed two cards' combined 49,152 MiB. Even three cards with a 5 GiB primary expert tier and 4 GiB free on each peer would provide only 46,080 MiB. Do not trade away either native 1M slot, the 96 F16 targets, BF16 Engram or Q8 CPU vision.
- [SC117](../../archive/reports/early_strata/HOWTOTUNE.md) benefited from a specific pipeline and draft combination. HY4's GGUF engine does not support those Flash Next knobs. HY4 already chooses mapped Engram on this host. Leave the four-device order, residency, draft-off setting and chunk 32 unchanged for the first comparison.
- [Qwen4 streaming](QWEN4_HERETIC_20261204_CUDA74_NIGHT.md) improved worst pauses with little change in aggregate throughput. Measure **what the client sees** as well as engine time. The earlier HY4 result was 3.10 seconds alone versus 25.37 seconds with a simultaneous long read. The new delayed-arrival test is a different workload, not another measurement of that original case.

## Workloads for each independently authorized arm

[Shared benchmark code](https://github.com/Pukerud/LocalLLM/tree/f321e53f21ed3e5819ffed7bada42a41a0bba17f) runs through the foreground stock-owned loopback trial, not the LAN. No launch CLI or unattended experiment. Keep the separate warm-up and all seven original quality groups: controls, High reasoning, paired printed OCR, mixed text and vision, paired retrieval, simultaneous competing prompts and cancellation with slot reuse. Require every one in the same session before scoring.

| Timed mode | Input and output | Compare |
|---|---|---|
| Greedy solo / pair | 45 or 45+47 input; 128 emissions per stream | N−1 decode rate, TTFT, combined wall throughput |
| Sampled solo / pair | Same prompts and budget; temperature 0.9, top-p 1, top-k −1, min-p 0 | Full-vocabulary cost, independent from greedy |
| Cold lookup | 7,092 in, 24 out, normal stop | Correct six-copy lookup, prefill and first-token latency |
| Joining lookup | Same lookup after eight visible events in an ongoing 128-token answer | Short-answer wall time, pauses over 100 ms, p95 and worst gaps, long-request TTFT |

Three observations per mode, 18 total per arm. Seed 921, thinking off, no cached input. Ignore EOS only on capped short streams. The exact serializer and native parser in the fixture check the sampler: HTTP `top_k=0` would select 64; `-1` leaves native selection unrestricted. The production timing protocol returns a greedy/seed flag, not an independent dump of every sampling setting.

Keep individual samples and medians by request, not by physical slot. Combined throughput uses total emissions divided by the entire client wall interval, never a sum of individual rates. Nonempty content deltas can bundle tokens; keep SSE pauses separate from native decode intervals. Short pairs require positive native and visible overlap. Joined reads require a real in-progress stream, two occupied slots and no measured queue, not simultaneous decode. A failure ends the arm; do not retry or discard an outlier.

### Check on the mid-reply workload

In [the scheduler trace](../../tests/hy41_strata_tune.py) a second request arrived after eight synthetic emissions. The native scheduler acknowledged it after the ninth in each run. A 7,092-token read interrupted the remainder of the short answer **118 → 29** times with the writer in slot 0 and **119 → 29** times in slot 1. Every interruption fell on the expected turn, and all 222 read passes completed in each arm. Fewer interleaved passes could make the short answer finish sooner while delaying the lookup. This test counts calls, not elapsed GPU time or worst visible pause.

The largest synthetic client and supervisor reports in a separate wide-number check used 3,243 and 3,075 bytes respectively (limit 16,384). Leave 280 seconds per group, the 110-second individual timing deadline, the 1,800-second trial maximum and the final drain margin in place. At the old 42 s lookup time three sequential runs would take about 126 s before guard overhead. The group limit remains binding even if individual requests would fit. A timeout invalidates the comparison; no partial score.

## GPU split screen — estimates only

[Header-only screen](../../tests/hy41_strata_layout.py) checked all 123 routed stacks and held non-expert usage at the earlier per-card high-water marks. Logical-to-physical order 0/1/3/2. The present primary holds 3,987 MiB. Even adding the lightest remote block would need **5,121 MiB** against the 5,120 MiB limit. Five lightest blocks would require 5,670 MiB. The bounded search therefore examined four local blocks, not automatic fitting.

| Case | Assignments evaluated | Routed payload MiB, logical order | Tightest free MiB |
|---|---:|---|---:|
| Current, measured minimum | — | 3987 / 18252 / 18171 / 18171 | 5184 |
| Four contiguous ranges, all orders with four primary blocks | 15,120 | 4536 / 18522 / 17514 / 18009 | 4914 estimated |
| One primary block out, two in | 6,327 | 4887 / 17352 / 18171 / 18171 | 5261 estimated |
| Same plus one peer transfer | 67,608 | 5040 / 17703 / 17667 / 18171 | 5264 estimated |
| Same plus two peer transfers | 2,366,280 | 5040 / 18018 / 17901 / 17622 | 5418 estimated |

For the last two rows only budget-fitting three-move prefixes were expanded. The best screened five-move case sends block 41 to logical GPU 3, blocks 7 and 20 to GPU 0, block 14 to GPU 1 and block 22 to GPU 2. It leaves only 80 MiB below the primary tier cap. Allocator, scratch, transfer and kernel costs may change. **No layout was applied.** A new placement would need its own native proof, ownership thresholds, build and qualification.

## Operational limits

The live seal covers 118 files, versus 119 on the control and 124 on the host branch. Never change the running checkout, delete a consumed launch marker, issue miner commands or borrow a lease for a comparison. Wait for explicit maintenance authority, a genuinely available Hive boundary, no client or rental, and fresh ownership and release proofs. The dashboard can be reviewed separately from the native experiment. Neither an installation nor a loopback qualification grants LAN permission.

The earlier 258.13 s normal startup included a full input audit. With a 39.313 s trial load as a rough reference, a sequential 60 s transition would leave under 21 s to read and authenticate 198.35 GB (over 9.5 GB/s before overhead). These are different startup paths, not a prediction. No shortcut, cached authorization or one-minute claim.

## Decision boundary

Compare the current native engine and the combined host changes on the same 32-token quantum first. These changes are a combined arm, not a causal breakdown. Compare greedy and sampled generation, both streams, real OCR, retrieval, cancellation and resource minima before considering a separately reviewed 64/128 or layout experiment. Keep 4,096 MiB free on every card, 24,576 MiB available RAM, temperatures strictly between 0 and 79°C, and the 128 GiB free-disk reserve. Reject quality regressions or worse stalls hidden by aggregate rates. Repeat promising results against a fresh reference where authorized. Synthetic speedups are not inference results.
