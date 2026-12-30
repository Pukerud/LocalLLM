# HY4.1-Flash GSQ + GCSA on Strata · 29 December 2026

Historical release. See [tuned LAN service, live Monitor/About and OctaSpace recovery](HY41_STRATA_RECOVERY_20261230.md), the [matched GPU comparison](HY41_STRATA_MATCHED_20261230.md) and [offline preparation](HY41_STRATA_TUNING_20261229.md).

**Normal Hive LAN service was verified at 21:36:19 and again at 22:06:50 UTC.** The Monitor/About change and performance experiments below were not deployed. See [measurements and pins](../../results/hy41-strata-lan-20261229.json). A dated observation is not a live status check or a launch approval.

## What served

HostLLM [28], Hive [16], `hy4.1-flash-gsq-rco-q3_k_s-gcsa`. The [merged Q3_K_S trunk](HY41_GSQ_GCSA_20261229.md) retains 96 F16 adapter targets, BF16 Engram and CPU Q8_0 vision. Custom Strata 0.2.45 / engine 0.1.97 shares one trunk and 20,992 expert slots across four RTX 3090s. Two sequences have independent Q4_0 KV and indexer state, 65,536 resident positions each and native 1,048,576-position limits. The scheduler alternates work on one shared forward workspace, not two replicas or two-row decoding. Prompt chunk 32; drafting disabled. Neither full window was filled.

After the [earlier vision hold](HY41_STRATA_HIVE_20261229.md), the async release `1f1905f4` was installed beside the original at 20:59:46. A further refusal at 21:05:24 was not conclusively diagnosed. The [revised client](https://github.com/Pukerud/LocalLLM/commit/c19b4ed3533542ce6c84130bc36c3595b72dc5e0) used printed random five-digit labels rather than enlarged 5×7 glyphs. It still required exact digits, shape and color. The engine did not change between those runs.

The full trial audit took 196.848 s. Loopback was ready 39.313 s **after** permission. Controls, High reasoning (transfer, Python aliasing, SQL NULL), paired printed OCR, mixed text/vision, retrieval, competing prompts and cancellation with slot reuse all passed before timing. The trial closed cleanly at 21:20:07 with the same Hive runner. The minimum observed free VRAM per physical card was 6,970 / 5,184 / 5,264 / 5,261 MiB, minimum available RAM 109,025 MiB, peak 68 °C.

## GPU measurements before tuning

[One guarded sample per case](https://github.com/Pukerud/LocalLLM/blob/1cd9eb75751536264c6b80937ce19e00b0c263c1/tests/hy41_strata_bench.py), not medians. Uncached, thinking off, greedy seed 921, EOS ignored, 128 emissions per stream. Decode uses the 127 intervals after the first token. Wall throughput includes prefill, from the earliest client start to the last completion.

| Case | Input | First token (s) | Wall (s) | Decode tok/s | Prefill tok/s | Max gap (ms) |
|---|---:|---:|---:|---:|---:|---:|
| Solo | 45 | 0.2885 | 3.0971 | 45.224 | 157.013 | 23.072 |
| Pair, slot 1 | 45 | 0.4619 | 6.3719 | 21.490 | 97.997 | 140.645 |
| Pair, slot 0 | 47 | 0.5811 | 6.3964 | 21.840 | 116.857 | 52.372 |

Solo wall rate was 41.328 tok/s. **Paired wall rate was 40.022 tok/s**, not the sum of the decode rates. The streams overlapped for 5.7911 s. Peak occupancy two, zero pending sampled. Relative to the [retired Q8 and IQ2_M measurements](HY41_FLASH_UNBOUND_SPEED_20261228.md), solo decode was 5.57× Q8 and 1.16× IQ2_M, but paired wall throughput was only 61.5% of IQ2_M. Different weights and engines; not an isolated engine comparison. The 100× target of 812.6 solo tok/s was not achieved. The [same-model llama.cpp run](HY41_GSQ_ENGINE_20261229.md) lacked safe benchmark headroom.

- Two 7,092-token lookups returned the correct numbers with overlapping generation. First tokens arrived at 80.86 and 80.51 s.
- With one 7,092-token read, the short 128-token reply took **25.37 s vs 3.10 s alone**. Its largest gap was 200.526 ms. Both slots were occupied but the short answer finished before the long prompt began decoding.
- Paired printed OCR: 201 input tokens and six output tokens each, 12.13 and 12.10 s wall time. Both slots decoded concurrently.

## Why Hive looped and why Monitor still failed

The loopback trial was one-shot. On completion Hive reached the former llama.cpp entry and looked for the intentionally absent llama.cpp permission. [Worker revision `1cd9eb7`](https://github.com/Pukerud/LocalLLM/tree/1cd9eb75751536264c6b80937ce19e00b0c263c1) added a distinct normal Strata route. After a separate 206.729 s input audit, only this route was authorized at 21:31:58. Normal readiness was confirmed **258.13 s from the launch claim**, not a one-minute restart. No miner command, marker change, pause lease or interruption to OctaSpace admission. A subsequent natural stop/start has not been demonstrated.

From the trusted LAN, the UI, model ID, foreign Host/Origin rejection, Off and default High streamed answers passed. An ordered color image and an ordered text sequence ran in different slots, both with positive decode overlap and no sampled pending work. These were smoke checks, not another benchmark.

Chrome's Monitor and About both depend on `GET /metrics`. The restricted LAN handler returned **404** there, independent of chat, `/health`, `/v1/status` and `/slots`. This produced both “Reconnecting” and “Server not reachable.” The [LAN adapter](../../scripts/hy41-strata/lan_monitor.py) exposes only filtered measurements and bounded timing history, no prompt, reply, reasoning or client identifiers. It uses one optional hardware sampler, keeps Host/Origin and configured authentication checks, and leaves load, unload, config and MCP controls disabled. The loopback route stays closed to telemetry. The dashboard shows both slots, distinguishes reading from decoding, and uses the last measured decode rate instead of dividing total emissions by overlapping intervals.

Chrome replayed captured HTTP fixture responses over four polls: four simulated GPUs, six rows, idle and mixed decoding/reading slots, About with sensors missing, no failed responses or page errors. **This fix is in source, not on the reference worker.** Its 119-file controller differs from the approved 118-file controller. Never pull over the running checkout: the supervisor continuously checks that seal. Wait for an authorized maintenance window and fresh proofs. A later genuine Hive RUN still requires the correct grant. Do not force a retry or restore the old permission.

## Separate development host — no GPU performance claims

[Experiments and reproduction](../../scripts/hy41-tuning/) at [revision `dfbe7ca`](https://github.com/Pukerud/LocalLLM/tree/dfbe7ca310fbb000f5e41465efdc9b2bda188bd6). WSL, Ryzen 7 5800H, GCC 11.2.0, GPUs hidden. All inputs synthetic.

| Component | Baseline | Candidate | Evidence |
|---|---:|---:|---|
| Intervening prompt reads, chunk 32 | 127 | 31–32 | Native scheduler with mock forward; counts, not time |
| Paired CPU projector process median | 2.7322 s | 1.2211 s | Three runs each, including cancellation check; 135,168 identical output values |
| Full-vocabulary CPU pick median | 8.79143 ms | 2.08651 ms | 128 timed picks per variant; same seeded selections |
| Greedy CPU pick median | 0.09045 ms | 0.05480 ms | Same control as the GPU speed test, synthetic logits only |

The first scheduling experiment lost retrieval overlap with staggered admissions. An eight-chunk skew reproduced this. Keeping the last 12 prompt passes at normal priority restored overlap in both slot orders at 32, 64 and 128. Two equal long prompts still required 222, 111 or 56 passes each, respectively. Fewer interruptions need not reduce the longest gap and can delay a long prompt. The CPU sampler preserved all 444 test picks and ten complete orderings; the explicit top-20 path was an unchanged control. The tiled vision kernels also matched 1,229,360 synthetic matrix results. No learned weights in those tests.

The three host compilation units linked against the existing CUDA objects in isolation. ELF and CLI checks passed (61 SM86 cubins, no PTX); not a fresh sealed build. The combined mock handler passed all seven scripted groups three times after the fix. Local regression subset: 719 Python tests including six skips, five worker-only modules excluded; eight shell suites passed. No launch is scheduled. Real throughput, latency, OCR quality and a safe winning quantum require separate controlled qualification.
