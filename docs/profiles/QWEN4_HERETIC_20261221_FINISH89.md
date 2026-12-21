# Qwen4 Heretic Q8_0: the five remaining Strata 0.1.89 tests

**All seven planned configurations have now run. Keep HostLLM [25] / Hive [13] on 0.1.74 `quad-4-cuda74-overlap`.** None passed both the performance and answer checks. The fastest configuration in this follow-up, `lookup6`, won all five rounds at **+3.90%**. It read a long prompt 9.08% faster, but generated tokens 2.13% more slowly after a short prompt and lost a previously passing high-effort numeric check.

[Measurements](../../results/qwen4-heretic-finish89-20261221.json) · [First two configurations](QWEN4_HERETIC_20261221_TUNING89.md) · [Direct replacement tests](QWEN4_HERETIC_20261221_CUDA89.md) · [Strata v0.2.37](https://github.com/Niko1221/Strata/releases/tag/v0.2.37)

## Fresh comparison

After the interruption, the operator requested completion. This was a new window with a new isolated .74 reference and five fresh .89 loads, including the previously interrupted 1,024-token case. No partial timings, old processes or approvals were reused. The first two settings (fused, +1.90%; balanced, +3.66%) lost four short-answer passes **in their own comparison**. The reference and request nonces differ here. Do not pool the two sets of scores.

| Setting | Paired gain | Wins | Short decode | Long decode | Four clients | Mixed | Timed total |
|---|---:|---:|---:|---:|---:|---:|---:|
| .74 overlap | — | — | 131.5 | 123.6 | 242.74 | 106.32 | 111.551 s |
| .89 compatibility | +1.37% | 4/5 | 126.5 | 119.7 | 238.04 | 110.04 | 110.729 s |
| .89 batch | +2.71% | 4/5 | 127.6 | 119.9 | 243.87 | 111.85 | 109.371 s |
| .89 prefill 1,024 | −0.85% | 0/5 | 129.0 | 121.2 | 243.57 | 106.15 | 113.204 s |
| **.89 lookup6** | **+3.90%** | **5/5** | 128.7 | 122.1 | **249.81** | **112.74** | **107.258 s** |
| .89 pipeline 3,072 | +3.16% | 5/5 | 128.0 | 119.5 | 246.18 | 111.89 | 108.208 s |

Rates are medians in tokens/s. Solo decode is the engine's generation rate; the two concurrent rates count all output over group wall time, including prefill. Timed total sums all 20 workload durations. The [paired score](../../localllm/qwen4/release89_comparison.py) instead gives equal weight to each workload: geometric mean of the four .74/.89 duration ratios per round, then median across rounds. The `lookup6` round gains were +1.92%, +3.19%, +3.90%, +4.36% and +4.98%. Total timed work took 3.85% less time. Sequential loads on one worker do not isolate a single kernel's effect.

| Setting | Short prefill tok/s | Short first token | Long prefill tok/s | Long first token | Joining reader first token | Worst writer gap during read |
|---|---:|---:|---:|---:|---:|---:|
| .74 overlap | 4,672.3 | 0.774 s | 10,113.6 | 2.859 s | 3.165 s | 0.104 s |
| .89 compatibility | 4,966.0 | 0.718 s | 10,880.7 | 2.651 s | 2.993 s | 0.116 s |
| .89 batch | 4,928.4 | 0.723 s | 11,050.6 | 2.611 s | 2.961 s | 0.103 s |
| .89 prefill 1,024 | 5,167.2 | 0.690 s | 9,243.4 | 3.117 s | 3.470 s | 0.105 s |
| .89 lookup6 | 4,966.7 | 0.718 s | 11,032.3 | 2.615 s | 2.958 s | 0.105 s |
| .89 pipeline 3,072 | 5,115.2 | 0.698 s | 10,966.7 | 2.630 s | 3.004 s | 0.103 s |

Each load completed 106 requests (636 total). A full matched warm-up round was excluded. Each scored set comprised 50 streams, 426,340 prompt tokens, 16,000 output tokens and zero KV reuse. Solo: 3,508 or 28,588 inputs to 192 output. Uniform: four 3,515-token prompts to 512 each. Mixed: three short and one long to 192 each. Every scored burst reached four occupied slots without an observed queue. Timed request digests and counts matched. Separate streaming checks saw all three 384-token writers emit while a cold 28,578-token reader joined. The engine reported 529, 501, 526, 559, 534 and 525 concurrent decode rows respectively.

## Why none qualified

- **High effort:** every load scored 3/8 strict and 5/8 allowing one number with simple formatting. Those totals hide a swap: all .89 settings **lost #5** (66 handshakes) and **gained #8** (parallel machines) under the numeric check. All eight [requests](../../tests/qwen4_cuda89_reasoning.py) matched by digest and input count, 793 input tokens total, with parsed reasoning and normal stops. Four final-answer digests matched .74 per candidate. A failed format-sensitive check is not proof of a mathematical error or lower general intelligence. The deployment rule protects individual previously passing answers.
- **Short answers:** .74 and four candidates scored 11/20. Compatibility scored 13/20, adding #7 and #16 without losing a pass. This time [the client](../../tests/qwen4_cuda89_client.py) also recorded hashes, counts and finish reasons. Only #11 and #20 hit the 48-token ceiling, on all six loads. That does not explain the different misses in the earlier comparison, where finish reasons were not captured.
- **Speed:** require over 1% paired gain, at least four wins, lower total time, no workload more than 5% slower and no loss over 2% in either solo decode rate or paired four-client throughput. Short/long decode changed −3.80/−3.16% for compatibility, −2.97/−2.99% for batch, −2.13/−1.21% for lookup6 and −2.66/−3.32% for pipeline. Prefill 1,024 kept both decode losses below 2% but lost all rounds and failed the long workload limit. No candidate qualified for the additional two-round LAN confirmation.
- **Controls:** all loads passed streamed `63`, ordered red/blue images in both directions, validated synthetic tool and follow-up, JSON, UI, foreign Host/Origin rejection, cached arithmetic (3,500/3,525 reused), 3/3 exact copies and 4/4 ordered retrieval with 49,151 cold inputs. The tests did not fill a million-token window, exercise simultaneous full windows or establish long-term stability.

## What changed on the worker

The [five recipes](../../localllm/qwen4/qwen4_cuda89.py) retained .74 Control, the signed .89 engine, CUDA 12.9, the 32,640 MiB host expert arena, all 10,240 experts resident, exact Heretic Q8_0 weights and Q8 Engram, tokenizer/template, BF16 CPU vision and four RTX 3090s in order 0/1/3/2. Four slots/two groups, 1,048,576 configured positions, INT8 KV with 32,768 resident positions, 16 GiB/eight histories, token fitting and an uncapped API default stayed intact. No MTP, DFlash2, mapped experts or target precision change.

The reference used 8/20/32 cuts and 2,048 prefill. All candidates enabled fused activation packing and compact Engram transfers. The first four used 9/20/31 cuts. Compatibility disabled eight additional Ampere defaults; batch enabled three batched kernels. Prefill 1,024 used the smaller cap without those batch switches. Lookup6 used batch plus `--lookup-max-t 6`. Pipeline used batch, 10/20/30 cuts, cap 3,072 and `STRATA_PREFILL_PIPE=1024` (cost ratio, not chunk size).

**Do not attribute the gain to wider lookup alone.** The live verify window grew from four to six while `lookup=3` stayed fixed. All 50 timed lookup6 streams reported zero offers. The separate repetition-heavy copies accepted 502/656 versus batch's 501/657; median durations were 1.035 versus 1.034 seconds. This measures a configuration, not a demonstrated acceleration from additional accepted tokens.

For pipeline, fresh load and test minima from compatibility and batch were 11,484/8,910/10,172/9,707 MiB free in physical order. The forecast charged each GPU 1,536 MiB contingency and 1,280 MiB for the larger cap, plus 2,048 MiB on GPU0 and GPU2 for extra endpoint layers. No credit for the shorter middle stages. Forecast 6,620/6,094/5,308/6,891 MiB cleared the 5,120 MiB floor; 26,086 MiB host cleared 24,576. During pipeline measurements the tightest GPU had 9,130 MiB free and host RAM reached a minimum 28,330 MiB. Across all six measurements minimum GPU/host headroom was 6,587/27,209 MiB, zero swap and peak 76 °C.

## Normal service restored

The comparison opened at 21:31:07 UTC after new hardware, current-boot fault, admission, rental, source, approval, ownership and idle checks. Each transition was serialized and used pidfd TERM only on the proved idle Hive supervisor. Stock Hive started each process. Normal .74 was ready at **22:09:40 UTC**. Twelve key-free LAN requests passed, including `63`, high effort `2021`, ordered vision, tools/JSON, UI, Host/Origin, four occupied slots and 4/4 retrieval at 49,151 inputs in 5.158 seconds. The controller closed successfully at 22:10:04. An independent GET-only check at 22:10:18 verified the normal owner, LAN UI, engine, capacity and uncapped default.

OctaSpace stayed active. No renter, cloud, hardware or other profile settings changed. No temporary permission, test listener, lease, journal, stop marker or retry remains. This follow-up required no production code change. GPU-hidden UID1000 full readiness and CPU controls passed. The [measurement client](../../tests/qwen4_tune89_client.py) and [decision tests](../../tests/test_qwen4_tune89.py) are available alongside the [sanitized measurements](../../results/qwen4-heretic-finish89-20261221.json). Do not replay private controllers or identity records.
