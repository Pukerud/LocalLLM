# Qwen4 Heretic Q8: 0.1.74 comparison stopped; 0.1.73 restored

**First attempt; see the [completed retry](QWEN4_HERETIC_20261204_CUDA74_RETRY.md) for actual 0.1.74 measurements.** Normal Hive [25]/[13] was restored to the unchanged `quad-4-pipe` recipe. Strata 0.1.73, exact Q8_0 and Q8 Engram, BF16 CPU vision, four slots/two groups and 1,048,576 configured positions on the same four RTX 3090s. **No 0.1.74 speed or quality result.** See [preparation](QWEN4_HERETIC_20261204_CUDA74_PREP.md) and [sanitized measurements](../../results/qwen4-heretic-cuda74-20261204.json).

## Matched reference and interrupted candidate

The existing `.73` process was idle, with about 20 GiB host RAM available, below the prepared 24 GiB test floor. After an exact owned drain, the same `.73` recipe started on loopback with over 26 GiB at the measured workload. No cache clearing, history deletion or guard reduction.

| Cold workload | 0.1.73, four GPUs / four slots |
|---|---:|
| Four simultaneous 3,508-input / 192-output requests | 140.37 / 142.85 combined output tok/s; median **141.61** |
| Same two bursts, wall | 5.471 / 5.376 s; four occupied slots both times |
| Mixed burst, one 28,588-input request and three short | **7.755 s** wall, 5.387 s last TTFT, 99.03 combined output tok/s |
| One ~28.6K cold reader joining three already-streaming writers | 3.063 s reader TTFT and 3.063 s worst in-read writer SSE gap |
| 28,588-input solo | 9,526.7 prefill tok/s, 118.7 decode tok/s (medians) |

`.73` reference startup/test samples: max 73 °C, min 6,599 MiB free VRAM per card and 27,454 MiB available host RAM. The four-agent rate is total completed output divided by burst wall time, not a sum of per-request decode rates.

The official signed `.74` engine entered startup on the same layout with the same model and no draft. At about **21:16:41 UTC** the controller observed the Hive STOP marker and aborted without inference or retry. The original supervisor/launcher disappeared; its exact frontend later finished loading **loopback only**. Why supervision ended was not established. The current boot's inventory, GPU fault and Docker checks passed throughout; this is not a demonstrated CUDA crash, OOM, or performance regression. The overlap and MTP arms did not start.

## Same-boot recovery and proof

The comparison's expiring permit closed and the exact `.73` fallback remained authorized. Fresh current state/config and executable hashes, UID, birth, argv, session, vanished initial parent, live launch-token hash, log/socket inodes, native placements and idle metrics tied the private orphan to this exact run. With the lifecycle/selector and candidate-state locks held, **one pidfd SIGTERM** to that frontend drained its own engine, CPU vision helper and CUDA contexts. No other process was signalled. The existing verified stock Hive retry supervisor started `.73`; no duplicate launch, no renter or admission stop, no reboot/reset or hardware/cloud setting change. No candidate state/approval, lease, switch journal or controller remains. Dated evidence is not authority to replay.

Ordinary UID1000 Hive parent, launch token, listener and all four GPU allocations were verified after recovery. Key-free LAN SSE `63`, reasoning, swapped BF16 vision, synthetic tool callback, JSON, Host/Origin, API output default `-1` and **four actually occupied slots** passed. Short 49,149-token cold retrieval returned **4/4** ordered codes in **5.398 s** (30 output tokens). No million-token rerun or multi-slot full-window claim.
