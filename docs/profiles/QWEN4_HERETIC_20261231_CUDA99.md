# Qwen4 Heretic Q8_0: 0.1.74 restored after the 0.1.99 GPU trial

**HostLLM [25] / Hive [13] is back on 0.1.74.** Strata 0.1.99 generated on four GPUs, but the second round did not confirm four simultaneous slots. The client stopped before the answer tests. There is no valid speedup or quality comparison, no promotion and no pending retry.

## 31 December: GPU trial

[Results for this window](../../results/qwen4-heretic-cuda99-trial-20261231.json) · [Isolated source](https://github.com/Pukerud/LocalLLM/tree/2ab8b7ab0968aad9cb9e1409f8bb7dfa01063092) · [Pinned measurement client](https://github.com/Pukerud/LocalLLM/blob/32c68dc79a07bbbc06f4622b6e0d8d5a42de2db7/tests/qwen4_tune89_client.py#L34-L62)

The operator confirmed the comparison and return to 0.1.74. A fresh audit of the actual owner, approval, rollback assets, signed release and CPU controls finished at 01:09:28 UTC. Both clients used the same new request seed and [corrected sampling policy](#benchmark-correction). No earlier runs were pooled. At 01:09:47 one GPU reached 79 °C. The client logged a warning and completed all five reference rounds. This does **not** identify the cause of the earlier 00:40 interruption.

### Fresh 0.1.74 reference

Five-round medians after warm-up, reasoning off. Both solo workloads generated 192 tokens. Group throughput includes prompt processing. First emission is not a completed answer.

| Workload | Native prefill (tok/s) | Native decode (tok/s) | First emission (s) | Wall time (s) | Aggregate output (tok/s) |
|---|---:|---:|---:|---:|---:|
| Solo, 3,508 in | 4,669.2 | 132.5 | 0.7700 | 2.2208 | — |
| Solo, 28,588 in | 10,114.6 | 124.8 | 2.8577 | 4.3898 | — |
| Four short, 512 out each | — | — | — | 8.4329 | 242.86 |
| Three short + one long, 192 out each | — | — | — | 7.2174 | 106.41 |

All 50 timed streams completed with 426,340 input tokens, 16,000 output tokens and zero reuse. The 20 workload durations summed to 111.3537 s. Every burst reached four active slots without observed queuing. In the separate joining test a cold 28,578-token reader took 3.1573 s to first emission. All three writers kept emitting; the largest gap during the read was 0.1067 s.

Short answers scored 12/20, High strict 2/8, High numeric 6/8, copies 3/3 and ordered retrieval 4/4 at 49,149 cold inputs. Ordered vision, tools, JSON, UI and Host/Origin checks passed. The separate cache check reused 3,500 of 3,525 tokens; it was not a speed sample.

### What stopped the 0.1.99 client

At 01:13:11 the operator-approved stop of idle 0.1.74 began. Once the previous processes were gone and the GPUs were free, Hive started the isolated trial under `2ab8b7a`. At 01:16:11 the loopback service passed the [placement checks](https://github.com/Pukerud/LocalLLM/blob/2ab8b7ab0968aad9cb9e1409f8bb7dfa01063092/localllm/qwen4/qwen4_release_compare.py#L104-L152): the original Q8_0/Q8 model, BF16 CPU vision, four physical GPUs in order 0/1/3/2, cuts 8/20/32, full expert arena and 10,240 resident experts. It reported four slots, two groups, INT8 KV with 32,768 resident positions, 1,048,576 configured positions and drafting off. Configured capacity is not simultaneous occupancy.

Measurement began at 01:23:00. The warm-up and one full round completed. At 01:24:14, after all four streams in a second-round burst returned, the [occupancy check](https://github.com/Pukerud/LocalLLM/blob/32c68dc79a07bbbc06f4622b6e0d8d5a42de2db7/tests/qwen4_quick_client.py#L39-L68) did not observe four distinct reading/decoding slots together with four running requests. **This was not a temperature, RAM or VRAM refusal.** The engine remained loaded and was independently verified idle.

The client waits 75 ms between `/metrics` polls and can stop polling on a metrics error. Both [burst calls](https://github.com/Pukerud/LocalLLM/blob/32c68dc79a07bbbc06f4622b6e0d8d5a42de2db7/tests/qwen4_cuda89_client.py#L75-L78) share one source line. The retained traceback does not identify the burst, peak, queue or polling outcome. The trial logs did not retain those measurements either. Lower actual overlap and incomplete observation cannot be distinguished. No timed or final file was written, and no candidate quality suite ran. The progress line is not a score.

A local diagnostic passed six offline cases with the pinned client logic: four slots, three slots, lost poll, malformed sample, no poll and a failed diagnostic sink. It records workload, samples, peak, queue and polling errors on refusal without retrying or changing the rule. It was not used in this trial and cannot recover the missing sample.

### Return to normal service

After the benchmark stopped, independent checks verified the same idle trial and its original claim. Hive stopped that trial. All its processes exited, its permission was removed and clean detached `32c68dc` was restored at 01:27:58. The attempt record and ordinary 0.1.74 approval were preserved. Hive acknowledged the normal start at 01:28:02. During loading, the OctaSpace journal recorded a separate stop at 01:28:50 and start at 01:29:12. The observer stopped on the change. No further miner command was sent.

The replacement normal stock session was independently verified at 01:31:46. A key-free LAN stream returned the exact expected answer with `stop` and `[DONE]` in 0.1942 s at 01:31:51. At 01:32:03, independent UI and `/v1/status` GETs returned HTTP 200 with 0.1.74 loaded, four slots and native 1M configured. Admission was active, Docker empty and the trial listener absent. The following sections describe **earlier windows**, not the current service.

## 31 December: fresh window

At 00:40:14 UTC, fresh checks passed for the stock owner, idle API, four GPUs, admission, original approval, rollback files, signed release, trial bundle and offline CPU controls. The 0.1.74 benchmark started at 00:40:19 with a new request set. About 11 seconds later the [benchmark resource check](https://github.com/Pukerud/LocalLLM/blob/32c68dc79a07bbbc06f4622b6e0d8d5a42de2db7/localllm/hive/llama_supervisor.py#L93-L102) stopped the client. **No scored round was recorded.** Neither arm produced a timing or final result file. The five rounds below belong to the previous window only.

The failed check required at least 24,576 MiB of available RAM, at least 4,096 MiB free on each GPU and a peak GPU temperature **below** 79 °C. The traceback identifies the combined check, not which limit failed. The worker journal had no matching readings and the monitor retained only 60 one-second samples. At 00:42:40 the worker had 27,564 MiB available RAM, at least 6,587 MiB free per GPU and a peak of 43 °C. These later readings cannot identify the trigger.

No miner command, service signal, controller change, trial permission or candidate launch followed. At 00:50:34 the LAN UI and `/v1/status` returned HTTP 200, with 0.1.74 loaded, four slots and 1,048,576 configured positions. At 00:51:17 the same idle four-GPU owner, approval and detached `32c68dc` were verified, with active admission and empty Docker. No further generation test or retry was run.

A local, offline diagnostic was checked with eight synthetic cases against the pinned guard. It was not deployed and cannot recover the lost sample.

## Benchmark correction

At 00:56:45–00:56:48 UTC the LAN status and stock GPU owner both confirmed **0.1.74**, not 0.1.99. No service or worker files were changed. The operator requested a fix to the benchmark restrictions, not a deployment.

The revised paired client uses the [Qwen4 sampler](https://github.com/Pukerud/LocalLLM/blob/2ab8b7ab0968aad9cb9e1409f8bb7dfa01063092/localllm/qwen4/cuda99_telemetry.py) on **both** measured arms instead of HY4.1 commissioning checks. The [isolated trial launcher](https://github.com/Pukerud/LocalLLM/blob/2ab8b7ab0968aad9cb9e1409f8bb7dfa01063092/localllm/qwen4/qwen4_heretic_strata_launcher.py#L44-L59) uses the same policy during inference. The sample that triggers a warning or refusal is logged with the affected metrics.

| During measurement | Warning only | Existing service stop |
|---|---:|---:|
| Available RAM | 12,288–24,575 MiB | below 12,288 MiB |
| Free VRAM on any card | 768–4,095 MiB | below 768 MiB |
| GPU temperature | 79 °C | 80 °C or higher |

Startup requirements, four-card telemetry validation, disk reserve, hardware fault, owner, client and rental checks remain separate. The historical result and shared HY4.1 policy are unchanged. A previous trial grant does not authorize another launch.

Offline: 742 Python tests ran (six skipped, no failures) and eight shell suites passed. Synthetic client checks on both controllers continued through all three warnings together and stopped on the service limit or a simulated rental. The fix itself did not launch a GPU trial. The later [GPU trial](#31-december-gpu-trial) used the corrected policy.

## What 0.1.74 measured on 30 December

[All five rounds](../../results/qwen4-heretic-cuda99-20261231.json) · [Measurement client](../../tests/qwen4_tune89_client.py) · [Comparison rules](../../localllm/qwen4/release89_comparison.py)

On 30 December 2026, a client on the worker used the normal LAN endpoint. After warm-up, the five scored rounds included 50 streams, 426,340 input and 16,000 output tokens with **zero prompt reuse**. No scored rounds were dropped. Each concurrent burst reached four occupied slots with no queue observed. All 20 workload durations summed to 110.973 s.

| Workload | Native prefill (tok/s) | Native decode (tok/s) | First emission (s) | Wall time (s) | Aggregate output (tok/s) |
|---|---:|---:|---:|---:|---:|
| Solo, 3,508 in / 192 out | 4,741.2 | 131.4 | 0.7603 | 2.2248 | — |
| Solo, 28,588 in / 192 out | 10,117.9 | 123.9 | 2.8584 | 4.3987 | — |
| Four short, 512 out each | — | — | — | 8.3741 | 244.56 |
| Three short + one long, 192 out each | — | — | — | 7.2035 | 106.62 |

Each column is a median. Native rates come from engine timings. First emission is time to the first nonempty stream delta, not time to a complete answer. Concurrent rates divide group output by elapsed wall time including prefill. The timing fixtures use fixed output lengths and reasoning off; they are not estimates of High reasoning speed.

In a separate joining-stream test, a 28,578-token cold reader took 3.1712 s to first emission. All three writers continued emitting, with a maximum observed gap of 0.1019 s during the read. Short answers scored 13/20. On the same eight High questions, 2/8 matched the strict format and 4/8 matched numerically. Copies scored 3/3 and ordered retrieval scored 4/4 at 49,147 cold input tokens. Ordered vision, tool round trip, JSON and UI/Host/Origin checks passed. These are fixture results, not a general accuracy score or proof of simultaneous full-context use.

## Initial offline checks for 0.1.99

The [isolated trial source](https://github.com/Pukerud/LocalLLM/tree/97595e39a84f06d91a3005e83f570216c734f1e8) pairs [Strata v0.2.47](https://github.com/Niko1221/Strata/releases/tag/v0.2.47) engine and Control 0.1.99. Feed and component signatures, payloads, the external-lifecycle Control changes and the original 0.1.74 files were verified. With GPUs hidden, the tokenizer matched both solo lengths, the BF16 CPU image reader ran, and mock streaming and access-control checks passed. The trial tree ran 737 CPU tests (six skipped) and eight shell suites without failures. None of this measures GPU inference.

The intended comparison kept Q8_0 weights, Q8 Engram, BF16 CPU vision, four RTX 3090s in order 0/1/3/2, cuts 8/20/32, four slots in two groups, 1,048,576 configured positions, INT8 KV with 32,768 resident positions, 2,048-token prefill, overlap threshold 8,192 and drafting off. Only the reference placement was verified live in that first window.

## Interruptions and service check (UTC)

- **30 Dec, 23:57:09:** The stock stop did not return a confirmed result. The administrative session closed at 23:57:19, consistent with the ten-second command deadline but not proof of the exit cause. The OctaSpace service journal recorded a `miner start` command at 23:57:24. Hive started a new normal 0.1.74 session, verified by 00:00:25.
- **31 Dec, 00:03:01:** A second stop targeted the replacement Qwen4 supervisor without fresh operator clearance. The subsequent check of the Hive marker and API connections failed. It did not record which condition failed; a connected user cannot be inferred. The original miner loop remained active and reloaded 0.1.74. Neither handoff reached a checkout change or trial permission.
- **31 Dec, 00:06:17:** Normal stock ownership, effective placement, four GPUs and four idle slots verified. At 00:11:38, independent LAN GETs of `/` and `/v1/status` returned HTTP 200 with the expected loaded model, engine and capacity. These were readiness checks, not new inference measurements. At 00:13:24, the same owner and original approval were verified again. Admission was active, Docker empty, with no trial permission, claim or listener.

The worker remained detached at `32c68dc`. Do not replay either transaction, merge trial authority, race the miner restart loop or change admission. A new comparison requires explicit clearance, fresh ownership and safety checks, a verified inactive interval, and new matched measurements. No automatic retry or promotion.
