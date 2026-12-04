# Qwen4 Heretic Q8 — post-reboot qualification and selected recipe

**HostLLM [25] / Hive [13] is selectable.** The approved recipe is `recover-2gpu`: **one serving slot**, native 1,048,576 context, the same verified Q8_0 trunk and Q8 Engram, BF16 CPU vision, INT8 KV with 32,768 resident positions, and no separate speculative MTP head. The test used the existing Strata 0.1.73 `q4_lite` build from PR #7774. The [24] selection, settings, and normal service were restored after testing; [25] is not the default. [21]–[23] remain retired from selection with their files preserved.

## What changed after the reboot

The operator's reboot yielded a different boot with the same four required cards, healthy current-boot checks, and no renter work when starting each test. We tested a different topology instead of replaying the [four-GPU fault path](QWEN4_HERETIC_20261204_LIVE.md): physical GPU indices **0 and 2** in the original PCI order (01:00 and 07:00), 20/20 layers, 1,024-token prefill chunks, and no optional hand-off/prefill overlap. GPU inventory, hardware and rental gates did not change. This reduces the number of inter-GPU stage boundaries; it does not diagnose the cause of the prior Xid 79.

## Live results and limits

Three matched cold repetitions at each prompt size, each with 128 output tokens and reported KV reuse 0 (historical four-GPU row ran on the previous boot):

| Recipe | Input | Median prefill tok/s | Median decode tok/s | Median wall |
|---|---:|---:|---:|---:|
| Prior four-card, one slot | 3,508 | 5,048.9 | 125.5 | 1.724 s |
| Prior four-card, one slot | 28,588 | 10,662.0 | 117.2 | 3.798 s |
| **Qualified two-card, one slot** | 3,508 | **4,576.6** | **127.0** | **1.786 s** |
| **Qualified two-card, one slot** | 28,588 | **5,896.6** | **120.0** | **5.939 s** |
| Two-card, two slots, 4 GiB reserve | 3,508 | 719.4 | 100.1 | 6.167 s |
| Two-card, two slots, 4 GiB reserve | 28,588 | 850.1 | 97.1 | 34.973 s |

The priority is working long context, not a cold-prefill speed win. The first two-card run passed cold retrieval at **65,523 / 98,299 / 131,058 / 196,592 / 262,138 / 393,202 / 524,277 / 786,426** actual input tokens. The following 1,020,999-token request was still making progress when the aggregate stage budget elapsed (892,928 read at the last saved poll). The coordinator's generic rollback message masked that deadline; the private closure recorded it. No bus fault occurred. The follow-on run gave the near-1M case its own deadline rather than repeating the entire ladder.

- **Cold:** 1,020,982 prompt tokens, no reuse, correct four ordered codes, 31 output tokens and `stop`. Native prefill **994.1 tok/s**; wall **1,027.925 s** (17:08), TTFT 1,027.540 s.
- **Cached follow-up:** 1,021,030 input, **1,021,012 reused** (18 new), correct requested code, eight output tokens and `stop`. Wall **0.421 s**. This is same-conversation cache reuse, not cold 1M speed.
- **Ordinary-load soak:** 89/89 complete correct SSE text responses in **1,800.013 s**, in the same isolated session after the long request. Across 1,418 sampled startup/test observations, max 66 °C, minimum used-card free VRAM 2,642 / 2,126 MiB, and minimum available RAM 61,973 MiB. No new current-boot GPU fault. This is not 30 minutes of continuous 1M prompts or indefinite stability.
- **Two slots were not promoted.** With the initial 1,536 MiB engine reserve, native startup reached 501 / 899 MiB free and the existing headroom guard ended the run before feature requests. The 4,096 MiB reserve left 3,020 / 3,420 MiB minimum observed free. Both slots were observed occupied; the two equal-input pairs delivered 54.53 and 54.02 aggregate output tok/s and the mixed-size pair 16.13. Retrieval passed through 131,062 input tokens. The later 1,021,000-token request did not complete (at least 854,016 read; SSE error and frontend termination logged). Hardware continued to pass on the new boot; cause of this termination is not established. No second slot, full-window concurrency, or second-slot soak is approved. Optional MTP arm remains unqualified.

## Serving and handoff

The separately qualified one-slot recipe passed a real **key-free LAN** check at `http://192.168.1.69:8080` under ordinary Hive ownership: loaded native 1M, UI HTTP route, SSE `63`, high-reasoning arithmetic, ordered/swapped BF16 vision, synthetic tool/callback, JSON, Host/Origin refusal, and default `n_predict=-1`. The approval is for this exact recipe and source/manifest, not for the abandoned tuning arms. Ordinary Hive stop and [24] restoration followed; Qwen4 test grants are gone. No cache/histories were copied between profiles or test and normal state. OSN stayed active; no renter stop, GPU reset, additional reboot, clock/power/driver change, or test worker queued.

[Sanitized evidence](../../../results/qwen4-heretic-q8-postboot-20261204.json). 669 Python tests (4 skipped) and 8 shell suites. The private logs and observations attest to completed work; never use their old PIDs, tokens or receipts to act on a live process.
