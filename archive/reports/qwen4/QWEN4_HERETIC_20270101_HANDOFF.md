# Qwen4 Heretic Q8_0: stock .74 restored after the transfer test

**1 January 2027 · HostLLM [25] / Hive [13].** Keep `quad-4-cuda74-overlap`. The eight-piece transfer run took 2.699 s less over the timed workloads, but **both runs failed the same tool-result check** and four requests reported different suffix work. No matched score, promotion or retry. The 100× target was not met. [Sanitized measurements](../../../results/qwen4-heretic-handoff8-20270101.json).

## What the test can establish

The only inference setting changed was `STRATA_HANDOFF_PIPE`, from stock `0` to experimental `8`. The [pinned prefill implementation](https://github.com/Niko1221/Strata/blob/119f81f2eff98c9a4516fe563c90cb51ff9fd9f3/engine/src/prefill/prefill.cpp#L8114) can upload earlier rows to the next GPU before all later rows finish downloading. Both runs used the **same signed executable**. We checked the running binary, arguments, native environment, placement and resident experts independently. This proves the selected settings, not actual DMA overlap or kernel parity.

Both used the [stock .74 configuration](../../../localllm/qwen4/qwen4_cuda74.py) for Q8_0 trunk, Q8 Engram, BF16 CPU vision, 1,048,576 configured positions, INT8 KV with 32,768 resident positions, four slots in two groups, prefill 2,048 and concurrent reads from 8,192 tokens. Physical GPU order `0,1,3,2` maps to logical `0,1,2,3`, split at layers `8,20,32`. Four slots do not imply four full contexts. No learned drafting, P2P, hardware or reasoning changes. The experiment ran first on loopback; the reference was measured via loopback on the restored LAN service. Neither the earlier SM86 nor .99 comparison supplied data.

Both runs used the same fresh `sampled74` fixture with temperature 1.0, top-p 0.95, top-k 20 and deterministic positive seeds per request. Each returned 67 of the required 106 streams. After an initial control, one warm-up round and five timed rounds, both passed plain text, High answer and swapped-image checks. Both requested the expected synthetic function with valid arguments. On request 67, each [tool follow-up](../../../tests/qwen4_heretic_client.py#L134) finished with `stop` but the stripped text was not the required number alone. This does not establish that the two answers were identical, what else they contained, or that transfer scheduling caused the failure. The rest of the controls and the separate writer-join test never ran.

## Timing evidence only

Five-round medians except the wall sum. Each run had 50 timed streams, 426,340 input and 16,000 output tokens with zero reported KV reuse. The sum is over workload wall times, **not** the sum of overlapping streams. Excludes warm-up, quality checks, loading and downtime.

| Workload | Input → output per request | Stock wall (s) | Eight-piece wall (s) | Stock output tok/s | Eight-piece output tok/s |
|---|---|---:|---:|---:|---:|
| Short | 3,508 → 192 | 2.242252 | 2.182674 | 130.3 | 131.0 |
| Long | 28,588 → 192 | 4.407871 | 4.357026 | 123.1 | 122.9 |
| Four short | 4 × (3,515 → 512) | 8.475314 | 8.262412 | 241.643 | 247.870 |
| Mixed | Three short and one long, each → 192 | 7.236271 | 7.036229 | 106.132 | 109.149 |
| **Sum over all five rounds** | | **111.941563** | **109.242851** | | |

Solo output rates are reported decode rates. Burst rates are total output divided by burst wall. Solo prefill was 4,669.2 vs 4,996.4 tok/s short and 10,114.3 vs 10,338.1 long. The median largest gap between emissions was 1.531 vs 1.416 s for four short and 1.513 vs 1.403 s mixed. These gaps do **not** substitute for the missing writer-join test.

- **Overlap:** All 12 bursts per arm, including warm-up, had a complete poll showing four distinct occupied slots, four running and zero queued **together**. Each qualifying poll began after all four requests started and ended before any last nonempty emission. Stock had 1,100 such polls out of 1,835; the experiment had 1,096 out of 1,785. No invalid or failed polls. Per-burst counts are in the JSON. Reading is occupancy, not necessarily simultaneous decoding. Peaks outside slots, waiting and admitting are diagnostics, not extra slots.
- **Work:** All 60 warm and timed request hashes, token counts and visible output hashes matched, as did the initial control. Only 57 of 61 per-request suffix reports matched. The 50 timed requests reported 6 offers / 0 acceptances on stock versus 27 / 5 on the experiment. Differences occurred in round 1 long, round 2 short and mixed, and round 3 mixed. Visible equality does not establish identical token IDs, hidden reasoning, logits or internal execution.
- **Interpretation:** The largest relative change was in short prefill, about +7%. Long decode was slightly lower. Fixed run order, unequal suffix work and incomplete quality evidence preclude attributing the 2.41% lower wall time to hand-off scheduling. No complete-pair scorer was run. No requests were retried or selectively omitted.

## Return to normal Hive (UTC)

1. Full rollback verification passed at 03:12:03. After idle shutdown and GPU drainage, Hive started one isolated trial. Ready at 03:15:45; all 67 requests accounted for by 03:18:32.
2. Hive markers changed during shutdown. The guard halted before changing the checkout or withdrawing the trial permission. Independent checks found a new Hive session, no GPU work or listeners and intermittent CPU readiness checks. An initial recovery review refused to continue. Admission remained active. No marker edits, forced restarts or competing commands.
3. After actual expiry, 44 samples across the same empty Hive session showed no readiness processes or serving work. A fresh full rollback audit passed at 03:43:51. A separate guarded return verified drainage, withdrew only the expired permission, preserved all claims and restored detached `32c68dc`. A new Hive run was observed at 03:44:23 and ready at 03:47:03.
4. The stock reference finished at 03:49:38. Each arm had 55 monitoring samples; minimum free VRAM 6,587 MiB, peak 75°C, no warnings. Minimum available RAM was 26,733 MiB stock and 26,858 MiB experimental.
5. Separate key-free LAN UI, status and streamed text passed at 03:50:13; two-image order passed at 03:50:26. At **03:50:36** stock had its original approval, hand-off `0`, four verified GPUs, four idle slots, two groups, no trial permission or listener, active OSN and empty Docker. These checks do not qualify tool use or establish long-term uptime.

This is a historical result, not an operating procedure. Preserve the consumed claims, original approval, clients, renters and admission. No replay, grant replacement, controller merge or pull into serving code.
