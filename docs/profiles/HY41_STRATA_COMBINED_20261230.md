# HY4.1-Flash · memory accounting and combined candidate · 30 December 2026

**Later update:** [Fourth release installed, primary GPU trial completed, boundary check on hold](HY41_STRATA_COMMISSION_20261230.md). The staging observations below predate maintenance.

**At staging, chat stayed on `199b3749`.** Both optimizations are compiled together in `d412d005`. Only a private, non-executable archive was transferred. It was independently read back on the worker; the fourth installation was absent. There has been **no candidate GPU run, normal grant or measured speedup**. [Numeric observations and identities](../../results/hy41-strata-combined-20261230.json) · [existing LAN service and document measurements](HY41_STRATA_RECOVERY_20261230.md).

## Why the dashboard showed about 73.9 GiB VRAM and 20.1 GiB RAM

The gauges answer different questions. **All 20,992 routed experts fit in VRAM. They do not occupy all of it, and not everything else runs from system RAM.** The CPU side also uses a large reclaimable Linux file cache. At 08:40:53–08:41:00 UTC, one client was generating. The observation did not send a test prompt, fault the weights into memory or disturb that request.

| Four RTX 3090s, one shared model | GiB | Basis |
|---|---:|---|
| Total VRAM | 96.00 | Four 24 GiB cards |
| In use | 73.85 | Sum of all four device readings |
| Of that, compressed routed experts | 57.21 | 41 MoE blocks × 512 experts; 58,581 MiB in the checked layout |
| Other GPU allocations | 16.64 | Difference, not a per-tensor measurement |
| Unused across all four | 22.15 | Not a contiguous pool available to GPU 0 |

The [native placement and complete-pool checks](../../scripts/hy41-strata/strata.patch) and [two-slot admission checks](../../scripts/hy41-strata/gsq_dual.inc) require the reviewed geometry. The [monitor](../../scripts/hy41-strata/lan_monitor.py) checks the slot count and takes routed MiB from the authenticated recipe. One verified native process owned all four cards. NVML totals alone cannot prove expert residency or divide the remainder by tensor. That remainder also covers dense and shared weights, GPU-hot KV, sparse indexers, workspaces and runtime allocations. The merged F16 targets alone contain 3,422,552,064 bytes. The logical expert allocation is 3,987 / 18,252 / 18,171 / 18,171 MiB; the primary device also handles dense work.

| Host observation | GiB | Meaning |
|---|---:|---|
| Physical memory | 125.60 | Linux `MemTotal`, no swap |
| Dashboard used | 20.18 | Total minus **available**, not total minus **free** |
| Available | 105.42 | Includes pages Linux estimates it can reclaim |
| Completely free | 0.75 | `MemFree`; the rest is not all locked or under pressure |
| Native process RSS | 78.68 | Includes mapped files and shared pages |
| Engram file | 118.02 | BF16, file-backed, not permanently pinned |
| Engram pages in RAM | 81.11 | 21,261,941 of 30,937,801 pages resident in the file cache |
| Engram mapping RSS | 59.17 | Pages resident through the process mapping, not a separate copy |

**Do not add these rows.** The mapping, process and file-cache measurements overlap. A cached file page need not have a present page-table entry in this process. The service can use cached pages or read missing pages from storage. `mincore()` on bounded private mappings of verified, read-only file descriptors also found 23.61 GiB of trunk pages and 0.24 GiB of vision pages cached. No active vision mapping was seen in this snapshot. The dashboard and kernel samples were close in time, not atomic. These amounts vary with use.

The sparse host backing alone is `2 × 12 × 1,048,576 × 416` bytes = **9.75 GiB**. The hot GPU mirrors for 65,536 positions per slot are **0.609 GiB**. Keeping the full Engram plus the host backing resident would require **127.77 GiB**, about **2.17 GiB more than the entire host** before the OS and other allocations. No pinning, cache drop, context reduction or precision change was attempted. Both native million-position limits remain configured, not two demonstrated full windows.

## What is built

[Build source `0b7146c`](https://github.com/Pukerud/LocalLLM/tree/0b7146cc0bf1410625a4a169a10e6a83355da8af/scripts/hy41-combined) combines the [slot-local checkpoint](../../scripts/hy41-followup/README.md) with the [T=1 F16 projection](../../scripts/hy41-decode/README.md). [Reconstruction and constraints](../../scripts/hy41-combined/README.md). It does not change the serving controller, the model, the 96 baked GCSA projections, the Q4_0 KV format, Q8 CPU vision, sampling or reasoning policy.

- Separate GPU-hidden clean build: 207/207 actions, 5,202 reconstructed source files, identical normalized compile commands against tuned, 61 SM86 cubins, no PTX. Only the native executable, router and inventory metadata differ in the payload. The 499 runtime files and 192 dependencies survived the private round trip. Tokenizer, native arguments, libraries and ABI checked.
- The three width specializations report **26 registers/thread** versus 40 in the original single-token kernel; the four-column path remains 40. This is static information, not a measured speed advantage. Neither `mat.cu` nor `serve.cpp` uses fast-math. Fourteen other compilation database entries have the same fast-math flags in both trees; the whole project is not flag-free.
- Mandatory before READY: original projection checks plus full checked T=1 output comparisons against the old kernel, finite full-vocabulary replay comparisons for 2,049- and 2,080-token inputs, both private caches, complete experts and headroom. The comparisons are compiled but have **not** passed on real hardware. The replay checks return to position 2,048 and replay original tails, not an extended answer.

## Offline rehearsal, not GPU inference

The [separate 137-file trial controller `ce531b7`](https://github.com/Pukerud/LocalLLM/tree/ce531b7e723b3a2da1d8cbd85c2692fd46eb7db6) permits only the foreground stock-Hive loopback route. It protects all three predecessor inventories and six conflicting permission paths. It cannot authorize normal LAN, paused or standalone use. Do not merge its trial policy into a serving checkout.

The [continuation tests](https://github.com/Pukerud/LocalLLM/blob/ce531b7e723b3a2da1d8cbd85c2692fd46eb7db6/tests/hy41_combined_turns.py) exercise the real template, BPE, HTTP streaming handler, scheduler and guard channel against **scripted CPU replies and synthetic device storage**. They omit previous hidden reasoning, ask a different question, require the same slot, then compare emitted text, reasoning, length and accounting in memory against the identical forced full read. The paired case also changes a late code in both records and requires two independent full reads. No replies or reasoning are reported.

| Synthetic High follow-up | Total tokens | Cached | Read | Forced full read |
|---|---:|---:|---:|---:|
| One client | 8,702 | 8,672 | 30 | 8,702 |
| Concurrent A | 2,718 | 2,688 | 30 | 2,718 |
| Concurrent B | 2,715 | 2,688 | 27 | 2,715 |
| Edited A / B | 2,725 / 2,722 | 0 / 0 | 2,725 / 2,722 | — |

All nine scripted quality groups and six timing protocols × three completed. The supervisor checks [mode-specific fields, counts, denominators and statistics](https://github.com/Pukerud/LocalLLM/blob/ce531b7e723b3a2da1d8cbd85c2692fd46eb7db6/scripts/hy41-strata/trial_results.py) before crediting a mode. The synthetic protocol also covered all 32 tails, wrong-slot reuse, wraparound, cancellation, images, cold controls, resident-boundary rejection and injected copy, rewind and logit faults. On each tested tree 732 Python tests ran with six skips; all eight shell suites passed. Five worker-specific modules were excluded from the offline suite.

Development failures were not counted as successful runs. An early negative fixture exposed the missing independent tuned executable binding in offline inventory; the final controller checks that digest and the actual predecessor in comparison. One intermediate shell run failed after its helper changed during execution. The final complete run used a fixed helper copy and a byte-verified source archive. No failed GPU trial or partial worker audit was reused.

## What is live and what blocks deployment

At 09:21:15–09:21:55 UTC, the same [126-file normal controller](https://github.com/Pukerud/LocalLLM/commit/50c0fee8b770cd7c77bd13744567444de7763912), grant, claimed Hive RUN, stock ancestry and model owner were independently verified across the private transfer. Both slots were idle, no connected clients, Docker empty and OctaSpace admission active at the boundaries. Readback confirmed 81,740,027 bytes, the exact carrier digest and mode `0400`. Filtered dashboard, health, Host/Origin and disabled management checks passed. No checkout, permission, selector, miner, driver or marker changed. No action is queued.

Idle is not unclaimed. The 06:10:27 UTC RUN had already used its one normal attempt. Another restart with the current grant would still select the tuned build. Keep the existing service running. A supervised maintenance window must provide a verified inactive stock state, released conflicting authority and empty endpoints, with fresh ownership, fault, renter, resource and full-file checks. Only then can the trial-only code publish an add-only fourth release and perform its separate loopback verification.

Before considering normal service require real projection and replay parity, extended High continuations including active sparse indexing, resident-boundary checks, cancellation, simultaneous vision and text, headroom, all nine quality groups, matched timings and clean drain. Compare repeated follow-ups and first-turn overhead separately from the [earlier tuned results](HY41_STRATA_MATCHED_20261230.md). A separate reviewed normal controller, matching fresh permission and a genuine unclaimed RUN are mandatory. Never force a restart or replay a claim. **No claim of 100× new-token generation.**
