# HY4.1-Flash: first four-GPU Strata trial · 29 December 2026

**Historical first trial.** The original grant and lease were retired at 19:11:05 UTC. See [subsequent Hive supervision, vision hold and offline fix](HY41_STRATA_HIVE_20261229.md). Do not repeat the standalone procedure.

**Both APIs were offline at 19:00:59 UTC.** Strata ran real inference on loopback, not on the LAN. OctaSpace requested a stock miner start during qualification. The standalone supervisor lost its required stop marker and ended the trial. Hive still selected [28]/[16]; that pointer did not authorize llama.cpp to start. No fallback, retry, benchmark or promotion was scheduled.

[Numeric evidence](../../results/hy41-strata-gpu-20261229.json) · [Pinned build](HY41_STRATA_PREP_20261229.md) · [Earlier llama.cpp LAN qualification](HY41_GSQ_GCSA_20261229.md) · [Worker source](https://github.com/Pukerud/LocalLLM/commit/1d6a1ab40cf626bfd51cb9df9ed51c02c4694534)

## What ran

The worker fast-forward changed no stock policy or installed Hive bundle. The only permissions adjustment outside the new installation was removing the group-write bit on the lifecycle directory's parent after verifying the private group. The administrator published the exact sealed candidate and its isolated dependencies. UID1000 verified the package, CUDA libraries and Python imports. A known request to the original service passed after installation. Preparation and rechecks, including hashing all 198,353,767,200 serving bytes with the GPUs hidden, took 189.896 seconds **before** the stop.

| From the guarded cut at 18:58:21 UTC | Observation |
|---:|---|
| 6.149 s | Stock drain and exclusive trial authorization confirmed. All four cards free. |
| 44.746 s | Loopback ready on four RTX 3090s. One merged trunk, two independent 1,048,576-position slots, Q4 KV, 32-token chunks, no draft. |
| 51.000 s | UI, Host/Origin restrictions, direct and default High streamed arithmetic checks passed. |

Startup passed the native pool checks, sampled prefill and decode checks on the 96 F16 projections, two-cache reversed-slot primer, four-card owner and memory checks. At readiness, free VRAM in physical order was **6,974 / 5,184 / 5,264 / 5,261 MiB**; available RAM was 109,394 MiB and peak card temperature in that snapshot was 61 °C. These are not minima or maxima for sustained workloads.

| Sequential request | Slot | Input / output | First token | Wall |
|---|---:|---:|---:|---:|
| Reasoning Off | 0 | 37 / 2 | 0.307 s | 0.330 s |
| Default High | 1 | 34 / 80 | 0.213 s | 2.081 s |

Both answers were correct. These requests did **not** overlap. The dedicated reasoning/coding group was interrupted, not scored. Simultaneous generation, actual vision, retrieval, cancellation and the matched 128-token benchmarks are still unverified. Sub-minute loopback is not sub-minute LAN service. No engine speed comparison follows from these samples.

## Why the trial stopped

At 18:59:15 UTC the OSN journal recorded `miner start`, matching the new `MINER_RUN` timestamp and the birth of the stock Hive screen. By 18:59:17 the [foreground guard](../../scripts/hy41-strata/commission.py) could no longer prove `MINER_STOP`. The supervisor aborted, not a successful drain for promotion. Independent checks found no API listeners, clients, LLMs or GPU jobs, no running containers, an intact current-boot four-card health check and active rental admission. The genuine stock `miner-run custom 1` was in backoff. Neither a rental nor a CUDA failure was established. The [CPU regression](../../tests/hy41_strata_control.py) covers loss of the marker after a good heartbeat, targeted abort and no restoration.

**Hold at that inspection (superseded).** The stock normal permission was closed. The interrupted trial's boot-bound, expiring grant file and matching exclusive lease remained at inspection. Expiry does not release the lease. Do not borrow it, run generic recovery, replay the controller, issue another miner start or rewrite markers. A separately authorized recovery must independently prove the current host, faults, rentals, package, selection, locks, owner, both ports, complete absence of trial work and exact obsolete records before retiring them. Preserve admission and unrelated permissions.

For Strata, review a **new Hive-owned** loopback qualification path like the [previous stock commissioning approach](../../archive/reports/qwen4/QWEN4_HERETIC_20261204_LIVE.md), not a waiver of the standalone lease checks. Require a fresh one-shot authority, verified real wrapper ancestry, full asset checks, process proofs and the same seven qualification groups before benchmarking or a separate LAN promotion. Restoring llama.cpp instead requires its own explicit approval and fresh verification of the exact contract and serving readiness.
