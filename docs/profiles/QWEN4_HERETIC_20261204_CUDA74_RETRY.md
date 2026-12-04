# Qwen4 Heretic Q8: Strata 0.1.74 measured and deployed

**Historical plain `.74` handoff; see the [deployed streaming tune](QWEN4_HERETIC_20261204_CUDA74_NIGHT.md) for the current tested recipe.** At this handoff normal Hive [25]/[13] served plain `quad-4-cuda74` on 0.1.74. The matched four-GPU/four-slot trial improved the weighted latency score **4.76%**. The initial 5% rule restored 0.1.73; the operator then chose to use the measured improvement. Actual LAN features, four occupied slots, and 49,150-input retrieval passed before leaving 0.1.74 running. [Sanitized result](../../results/qwen4-heretic-cuda74-retry-20261204.json) · [First attempt](QWEN4_HERETIC_20261204_CUDA74_LIVE.md).

## Repair without changing the ownership rules

The official `.74` binary's `BUILD.json` activates an extra `nvidia-smi` architecture check in the retained frontend. A UID1000 GPU-hidden reproduction using the actual pinned frontend and a synthetic read-only probe reproduced the strict same-session refusal. An isolated frontend copy moves just the three startup hardware-discovery call sites to independent POSIX sessions. The managed engine and vision helper still require the same token, parent, UID, birth, argv, session and executable checks. The `.74` launcher links only its own direct frontend to its lifetime using Linux parent-death SIGTERM, reproduced with CPU fixtures. It retains the first refusal privately even when cleanup also fails. This demonstrates the race, not the identity of the transient process in the first production attempt. The `.73` original runtime tree and signed `.74` payload were not edited. 687 Python tests (4 skipped), eight shell suites, GPU-hidden process fixtures, exact-scripted tokenizer/API and CPU vision checks passed.

OctaSpace independently stopped/started the original `.73` during a precheck. No `.74` GPU launch occurred in that precheck-only attempt. After the naturally restored `.73` was live, fresh identity, Docker/rental, hardware, idle and authority checks preceded one `.74` launch. No old process, grant or controller was replayed.

| Same inputs, exact Heretic Q8_0/Q8 Engram/INT8 KV/BF16 CPU vision | 0.1.73 reference | 0.1.74 trial |
|---|---:|---:|
| Median four-agent aggregate output, 3,508 input / 192 output each | 141.61 tok/s | **148.37 tok/s (+4.77%)** |
| Four-agent median burst wall | 5.424 s | **5.178 s** |
| Mixed-burst wall (one 28,588-input request) | 7.755 s | **7.356 s** |
| 28,588-input solo decode | 118.7 tok/s | **124.25 tok/s** |
| 28,588-input solo prefill | 9,526.7 tok/s | 9,464.1 tok/s |
| Weighted four/mixed latency (70/30), promotion floor 5% | 6.123 s | **5.831 s (−4.76%)** |

Two cold four-agent bursts per arm, four occupied slots each. The recent same-worker `.73` scores were reused strictly as measurement data. This was short, not randomized, and does not establish a long-run speed guarantee. `.74` passed synthetic text, reasoning, vision, tool callback, JSON, Host/Origin, uncapped default, and **49,151 input / 4 of 4 retrieval / 32 output**. In 140 `.74` resource samples: max 74 °C, min 6,587 MiB free per card and 26,821 MiB RAM available. No new current-boot GPU fault seen. No overlap/MTP inference or near-1M request in the matched comparison.

## MTP: the first launch was disabled by self-commit

A [separate corrected trial](QWEN4_HERETIC_20261204_CUDA74_MTP.md) enabled both groups; the 24 GiB loaded RAM guard blocked the workload. No MTP speed result yet.

The later one-proposal MTP startup loaded the exact Heretic Q8_0 draft. The engine logged `STRATA_PIPED_MTP is off: it does not combine with STRATA_BATCH_SELF_COMMIT`. Normal self-commit advances one token's state immediately; speculative verification must wait to see how many rows to keep. The controller required two active drafting groups and declined to benchmark when they were absent. There is **no MTP acceptance or speed result** for this worker. The clean owned rollback to `.73` completed before the separate plain `.74` deployment.

The corrected trial sets `STRATA_BATCH_SELF_COMMIT=0` only for the MTP recipe, alongside `STRATA_PIPED_MTP=1`, `--batch-mtp`, `--spec 2` and the same Q8 draft. The pending measurement would require native acceptance and compare four-agent/mixed wall time and streaming gaps against plain `.74`. Accepted proposals can accelerate decode, but drafting, verification and loss of self-commit have costs, and do not speed prompt ingestion by themselves. No further test is queued.

## Final service

The original comparison's first `.73` fallback startup hit a same-session refusal. The controller held; existing OctaSpace supervision subsequently started `.73`, and the actual LAN features passed. In the later authorized handoff the measured plain `.74` started normally under Hive. At 22:05 UTC its real key-free LAN text `63`, reasoning, swapped BF16 vision, tool callback, JSON, Host/Origin, uncapped API default, four occupied slots and 4/4 ordered retrieval at 49,150 input passed. Same weights, placement, four slots and 1,048,576 configured positions. No trial approval, lease, journal or restart pending. Admission stayed active; no renter, power/clock, reset or reboot action.
