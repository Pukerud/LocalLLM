# Qwen4 [25] four-slot Hive LAN service — no reboot

**`quad-4-pipe` is selected and serving on the original boot.** HostLLM [25]/Hive [13], `http://192.168.1.69:8080/`, key-free LAN API at `/v1`, model `qwen4-35b-a3b-heretic-q8`. Strata 0.1.73, four slots/two groups; physical GPU order 0 → 1 → 3 → 2, layer cuts 8/20/32. Native 1,048,576 positions configured, exact Q8_0 and Q8 Engram, BF16 CPU vision. [24] is unchanged. The [short sweep](QWEN4_HERETIC_20261204_QUICK_SLOTS.md) measured 141.5 combined output tok/s with four agents, against 84.9 on the prior one-slot reference. That comparison was not repeated here.

## Same-boot recovery

All four original GPUs, current-boot kernel checks and Docker/resource gates passed. The stock miner log showed that the wide experiment's launcher refused an unidentified session process during startup and its frontend outlived it. The transient process's purpose remains unknown. The orphan was idle and loopback-only. Fresh kernel UID/birth/session/argv/current ancestry, shared live token hash, exact executable/config and socket/log-inode proofs identified the original frontend and its two directly owned helpers. The original launcher was gone; no replacement or saved PID was adopted. The ordinary stop gate was not changed.

With both host/selector locks and the isolated state lock held, a single pidfd SIGTERM went to that exact frontend. Its own graceful shutdown cleared both helpers, all GPU contexts and the loopback listener. Archived only the retired state; no histories, settings or data were reset. Before making the exact winner's normal grant available, hardware, rental, port and idle gates passed again. The **already-running stock Hive screen** started the new frontend through its normal path. No duplicate start, service restart, reboot, GPU setting change or renter interruption. No trial permission, lease, journal, scheduled retry or controller remains. The one-off recovery source and raw receipts are private completed audit artifacts, not live authority or a reusable menu action.

## Real key-free LAN proof

- Same physical GPU order and native flags, actual UID1000 Hive token/parent/listener, four serving slots and default API `n_predict=-1`.
- Complete SSE text `63`, high-reasoning arithmetic, BF16 swapped vision `red blue` / `blue red`, synthetic tool/callback, structured JSON, web UI HTTP and Host/Origin rejection.
- All four slots observed occupied by actual simultaneous streams. Cold retrieval **49,150 input tokens**, **4/4** ordered codes, **31** output tokens, 5.391 s. No new near-1M or soak run; four simultaneous full windows are not proven.
- Nine brief verification samples: max 71 °C, minimum available RAM 28,480 MiB and at least 6,599 MiB free VRAM on each card. OSN remained active. At handoff only the normal LAN endpoint was listening and the exact winning approval was retained.

[Sanitized recovery result](../../results/qwen4-heretic-q8-four-slot-lan-20261204.json)
