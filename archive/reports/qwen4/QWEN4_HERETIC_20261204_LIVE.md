# Qwen4 Heretic Q8 — live baseline ended by GPU bus fault (2026-12-04)

**Status: [25]/low [13] is locked. No inference is serving after the fault.** This supersedes the earlier [staging checkpoint](QWEN4_HERETIC_20261204.md). [21]–[23] are retired from selection; their files and histories were retained.

## Prepared and verified

The entire **59,402,710,752-byte** publisher Q8_0 file passed SHA-256. CPU preparation verified **37,631,218,176** byte-identical retained trunk tensor bytes, including all 120 routed expert tensors and 140 split fused tensors. The 21,760,487,424-byte Q8_0 Engram stays in the original file. The pack's compatibility conversions were 80 exact and 2 rounded; expert and Engram data were unchanged. The pinned Qwen4 tokenizer/template, 40×256 generic routing seed, BF16 CPU vision, and separate Q8 draft assets were prepared. The live baseline did not configure the separate Q8 MTP head.

The first handoff stopped before Qwen4 GPU launch because a stripped stock-Hive command environment left a RUN marker. After the normal environment was validated, a separate isolated startup lost its pause coordination when Hive recreated RUN. The partial load was stopped using the exact owned identity; that lease and grant were closed. The test path now checks coordination again after full hashing, immediately before spawn and during the run. The subsequent ordinary-Hive commissioning path kept the unqualified model on **127.0.0.1:18080** under a boot-bound, expiring test grant. The initial ordinary-Hive attempt exposed a pre-GPU `cur_miner` publication race. The corrected launcher waits briefly for that missing stock file and then applies the original UID1000 authorization check without relaxing it.

## Live results from the corrected run

The exact UID1000 Hive-owned Strata **0.1.73** process loaded [25], advertised **1,048,576** positions and served **one slot**. Key-free text/SSE returned `63`; high-reasoning arithmetic, swapped BF16 vision (`red blue` / `blue red`), synthetic callback, structured JSON, and Host/Origin refusal checks passed on loopback. This is not normal LAN serving qualification. The publisher GGUF advertises 1,048,576 and the engine used no RoPE extension. The build's generic RoPE warning falls back to 262,144 when the optional `rope.scaling.original_context_length` is absent; that warning is not independent training evidence in either direction.

Three matched cold repetitions per row, 128 output tokens per request, observed KV reuse 0:

| Actual input | Prefill tok/s | Decode tok/s | Median TTFT | Median wall |
|---:|---:|---:|---:|---:|
| 3,508 | 5,048.9 | 125.5 | 0.715 s | 1.724 s |
| 28,588 | 10,662.0 | 117.2 | 2.713 s | 3.798 s |

One cold **65,527-token** request returned all four archive codes in order with `stop`, 29 output tokens, 10,420.6 prefill tok/s, and 6.549 s wall. The next retrieval, targeting **262,144** input tokens, did not finish. No 512K/near-1M test, tuning A/B, concurrent-slot test, or stability soak ran. No speedup or production promotion is claimed.

## Fault and final state

At **11:06:45 UTC**, during the ~262K prefill, the native engine reported `the layer split's hand-off: unspecified launch failure`. The kernel recorded **Xid 79** (bus loss) on **PCI 04:00 and 08:00**, AMD-Vi `IO_PAGE_FAULT`, and **Xid 154 / Node Reboot Required** across the four-card inventory. Over 88 resource samples, maximum temperature was 72 °C, minimum available RAM was 70,662 MiB, and per-GPU minimum free VRAM was 11,712/11,556/11,712/11,037 MiB. The root cause is unknown; this is not an established OOM or proof that the model caused the hardware fault.

Exact owned Qwen4 work ended; the commissioning grant was revoked. Both endpoints were down, no recognized LLM or owned test wrapper remained, and no experiment lease, journal, controller, CPU job, reboot, or retry was queued. OSN remained active; no renter or admission was stopped, and no GPU reset/reboot or manual hardware setting change was performed. The rollback gate refused because the original GPU inventory was unavailable, so **the pointer still selects [25] but it cannot start**. [24] and its configuration/history are retained unchanged. Do not treat the stock RUN marker as proof of serving or manually override the fault gate. After an operator-chosen recovery to a fresh healthy boot and fresh renter/ownership checks, restore [24] first; do not automatically retry the long-context request.

664 Python tests (4 skipped), 8 shell suites and 21 targeted upstream CPU tests passed. [Sanitized evidence](../../../results/qwen4-heretic-q8-live-fault-20261204.json). Private process/lease receipts are audit history, not stop or replay authority.
