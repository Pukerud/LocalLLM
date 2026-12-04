# Qwen4 Heretic Q8 — short four-GPU serving comparison

**Best completed layout: `quad-4-pipe`, four occupied slots and 141.5 combined output tok/s on a matched four-client burst.** It was not deployed during the sweep; [same-boot recovery and LAN deployment](QWEN4_HERETIC_20261204_FOUR_SLOT_LAN.md) later succeeded. The last experimental arm lost its Hive supervisor during startup. The sweep stopped without a retry or an unsafe takeover. See the handoff below.

## Same model, three four-GPU layouts attempted

The ordinary two-GPU service was the same-day reference. Every candidate kept the publisher Q8_0 weights, Q8 Engram, BF16 CPU vision assets, pinned Strata 0.1.73 frontend/runtime, 1,048,576 maximum positions with no RoPE scaling, INT8 KV with 32,768 resident positions, and no separate MTP head. Four-GPU configurations used 2,048-token prefill chunks, a 4 GiB engine reserve and no experimental hand-off/prefill overlap or prefill borrowing. Exact engine argv, CUDA device order and real GPU allocations were verified for both completed arms. Power limits were observed at 265 W per card, not set or used as approval criteria.

| Layout | Physical GPU order | Layer boundaries | Slots / decode groups | 2 requests, combined tok/s | 4 requests, combined tok/s | Mixed burst, wall |
|---|---|---|---:|---:|---:|---:|
| `recover-2gpu` reference | 0 → 2 | 20 | 1 / 1 | 82.6 | 84.9 | 13.25 s |
| `quad-2-pipe` | 0 → 1 → 2 → 3 | 10 / 20 / 30 | 2 / 2 | 118.4 | 120.2 | 8.44 s |
| **`quad-4-pipe`** | **0 → 1 → 3 → 2** | **8 / 20 / 32** | **4 / 2** | **117.2** | **141.5** | **7.63 s** |
| `quad-4-wide` | 0 → 1 → 3 → 2 | 8 / 20 / 32 | 4 / 1 | — | — | — |

The four-slot layout gives the input and output stages eight layers each, with GPU 2 holding the output head. The two middle stages hold twelve layers each. The wide arm holds placement fixed and batches all four sequences in one group rather than pipelining two groups; it did not reach the benchmark. This was a short comparison of viable scheduling and placement choices, not an exhaustive GPU-permutation, MTP or kernel sweep.

Two repetitions of four simultaneous 3,508-token inputs, exactly 192 output tokens each, cold cache, complete SSE; combined throughput is total output divided by wall time. The mixed burst substitutes one 28,588-token prompt. All four slots were observed occupied in both equal-input bursts and the mixed burst. Against the one-slot reference, the four-slot arm raised completed four-client throughput **67%** and cut the burst from **9.05 to 5.43 s** (mean of the two wall times). The last response started by a median **3.19 s**, down from **7.56 s**. Cold prefill at 28,588 input improved from **5,823 to 9,582 tok/s**; solo decode was slightly slower (**121.5 to 117.9 tok/s**). This is a concurrency and input-processing win, not faster solo generation. The four-slot run observed max 73 °C, at least 6,599 MiB free VRAM per card and 27,835 MiB available host RAM. No new kernel GPU fault was observed.

No million-token prompt or lengthy soak was sent. The prior one-slot cold near-1M result still stands; these runs do not establish multi-slot long-context retrieval or four full windows. The four-slot recipe keeps the same vision configuration but its final LAN image, abbreviated retrieval and normal-service checks did not run.

## Historical sweep handoff

This describes the state when the sweep ended, not the current service. [Same-boot recovery](QWEN4_HERETIC_20261204_FOUR_SLOT_LAN.md) later cleared the ownership hold and deployed the winner without a reboot.

At about 14:50 UTC, a Hive STOP marker appeared during the wide layout's startup. The coordinator stopped the sweep. The frontend continued and eventually bound loopback only, but its Hive parent had vanished and it was reparented to PID 1. It was not adopted, signaled, or sent an inference request. Healthy GPU inventory and kernel checks do not explain the lost supervisor; this is not evidence of a PCIe crash, an OOM, or a wide-layout engine failure. The temporary commissioning permit was replaced by the exact previously qualified one-slot normal grant, with only the reviewed policy hash refreshed. No lease, journal, automatic benchmark or hardware retry remains. OSN stayed active; no renter, power, clock or driver settings were changed. [24] remains intact.

**LAN port 8080 is down at the handoff.** With no renters active, let the operator choose when to reboot to clear the orphan. After fresh hardware, ownership, rental and idle checks, start the best completed four-slot `quad-4-pipe` recipe through ordinary Hive and verify real key-free text and BF16 vision, four occupied slots and one short retrieval. Skip the unfinished wide arm, the speed sweep and every near-1M rerun unless separately requested. No saved PID, grant or controller may be replayed.

[Sanitized measurements](../../results/qwen4-heretic-q8-quick-slots-20261204.json). 674 Python tests (4 skipped), eight shell suites as UID1000. An initial shell fixture invoked as root refused the unprivileged HostLLM entry point; the correct UID1000 runs passed.
