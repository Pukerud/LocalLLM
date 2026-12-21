# Qwen4 Heretic Q8_0: Strata 0.1.74 vs 0.1.89 on four RTX 3090s

**Keep [25] / Hive [13] on `quad-4-cuda74-overlap`.** The newer engine improved prompt processing and mixed throughput, but not single-user generation or four-agent decode throughput. Its paired speed score improved 1.36% and won only 3/5 rounds. One previously passing high-effort answer no longer met the grading rule. The separate new-Control/mapped-expert run also interrupted active streams.

[Measurements](../../results/qwen4-heretic-cuda89-20261221.json) · [Previous streaming tune](QWEN4_HERETIC_20261204_CUDA74_NIGHT.md) · [Upstream release](https://github.com/Niko1221/Strata/releases/tag/v0.2.37)

## What was tested

- Same physical worker, four RTX 3090s (SM86, PCIe, no NVLink). Order 0/1/3/2, cuts 8/20/32, 2,048-token prefill chunks, four serving slots in two groups. Piped concurrent reads from 8,192 tokens. No driver, power, firmware or clock changes.
- Same Heretic revision `b5c965ca66e7d3dc12d1278b30ccd7639b48b82f`, Q8_0 trunk and Q8 Engram, tokenizer/template, 1,024-token BF16 CPU vision reader, INT8 KV with 32,768 resident positions. Native **1,048,576 configured positions**, 16 GiB/eight conversation histories, fitting enabled, API default `n_predict=-1`. No RoPE extension or model substitution. `q4_lite` is Strata's Qwen4 geometry name, **not** a switch to 4-bit weights.
- Baseline: live signed v0.2.26 engine 0.1.74, `quad-4-cuda74-overlap`. The primary `quad-4-cuda89-engine` comparison changed to the signed v0.2.37 engine 0.1.89 with RTX 30 exact mode, no route skipping, no W8A8 prefill or fast KQP, no elastic KV. Same original frontend, host expert arena, CUDA 12.9 library paths, effective arguments and serving policy. Both reported **10,240/10,240 expert slots**. Upstream improvements to spilling or single-GPU drafting do not describe this worker.
- Both had `drafting=off`, no MTP or DFlash2 assistant in the native command line, and the standard suffix lookup (`lookup=3`). Strata's offered/accepted counters include prompt lookup, **not** evidence of a loaded draft model. The optional DFlash2 source files matched their pins, but local 405,419,008-byte packs in two Python environments hashed to `b7db0283…` rather than the published `0396fbc9…`. No override or use of that pack. The two-group split also does not support per-slot DFlash2 on this release.

## Method and decision

The primary comparison recorded and excluded one full warm-up round on each engine before five scored rounds of four workloads. The client used the same request bodies, seed and greedy parameters for all 50 timed streams per engine. A different fixed-width nonce per request put the unique prefix ahead of the shared text. Both usage and native timings must report **zero KV reuse**. Each solo and mixed request generated exactly 192 tokens, each uniform four-client request 512. These are measurement limits only. Combined throughput counts all output tokens over elapsed group wall time, including input processing, not the rate of one stream. The production endpoint uses the worker's LAN address, the isolated trial uses loopback; both clients run on the worker.

Per round, take the geometric mean of the four baseline/candidate elapsed-time ratios. Use the median of five paired ratios. A win must exceed 1%, win at least four rounds, and not slow any median workload by more than 5%. Previously correct answers, image order, tools, cache reuse, retrieval and uninterrupted streaming during a long join are independent gates. A provisional win also needs normal LAN confirmation. This rule accepts a consistent 2% improvement, not a single fast request. It is not a statistical confidence interval.

### Engine-only results

Medians unless marked otherwise. Percent changes here compare column medians, not the median of paired ratios used in the decision.

| Measure | .74 | .89 | Change |
|---|---:|---:|---:|
| 3,508 input: prompt tok/s | 4,694.2 | 4,868.2 | +3.71% |
| 3,508 input: generation tok/s | 131.7 | 126.3 | −4.10% |
| 3,508 input: time to first token | 0.767 s | 0.732 s | −4.64% |
| 28,588 input: prompt tok/s | 10,150.9 | 10,546.0 | +3.89% |
| 28,588 input: generation tok/s | 123.3 | 120.0 | −2.68% |
| 28,588 input: time to first token | 2.849 s | 2.735 s | −4.01% |
| Four × 3,515 input / 512 output: combined tok/s | 243.04 | 233.93 | −3.75% |
| Mixed: 3 short + 1 long, combined tok/s | 106.29 | 109.14 | +2.69% |
| Sum of all 20 scored workload durations | 112.431 s | 112.004 s | −0.38% |

Each arm processed exactly **426,340 input / 16,000 output** in scored streams, no reused positions. Native occupancy peaked at four with no queue observed in all scored bursts. Paired changes were −2.74%, +1.41%, −0.12%, +2.77%, +1.36%. Four-client .89 throughput rose from 219.30 to 243.71 tok/s across those rounds, so this does not establish a universal slowdown. The equal-workload paired score and the sum of durations weight work differently. Neither demonstrated a reliable overall win.

Worst active-writer SSE gap during a cold 28,578-token joining read was 0.103 vs 0.103 s. The native logs show 529 vs 531 decoded rows during the joining read, not a simulated overlap. The reader's first token arrived in 3.160 vs 3.093 s. During the main fixtures, minimum free VRAM by physical index was [10,954, 6,590, 10,438, 6,587] vs [12,380, 8,016, 11,864, 8,013] MiB. Minimum available host RAM was 26,603 vs 28,478 MiB. Both peaked at 76 °C.

## Quality and service checks

Both engines completed key-free streamed `63`, parsed high reasoning, ordered red/blue images in both directions, a typed synthetic tool call and result, JSON, UI HTTP and foreign Host/Origin rejection. Each reused 3,500 of 3,525 prompt positions on the follow-up. Cold retrieval returned all four codes in order with 49,151 (.74) and 49,152 (.89) inputs. No near-million GPU request, four full windows, real tool execution, or soak was attempted.

Twenty short answers with thinking disabled and a 48-token limit scored 13/20 vs 14/20 by exact match, with no prior pass lost. A separate eight-question high-effort set had identical request hashes and 793 input tokens on each engine. Seven final-answer hashes matched. Bare integer matches fell 3 → 2; allowing a single number with simple formatting gave 5 → 4. Question 6, a Python sum, lost a pass under both rules. A failed match can reflect formatting or extra text; this small test does **not** establish a general intelligence difference or equivalence. The quality requirement was conservative: no lost passes.

## Why isolate the engine?

The first screen paired the same signed .89 engine with new Control .89 and `--mmap-experts` (`quad-4-cuda89-exact`). Five rounds per engine, without the extra full warm-up round. Median combined four-client throughput rose 241.79 → 246.54 tok/s (+1.96%); median solo decode fell 130.7 → 130.4. The median paired speed change was +1.04%, with only 3/5 rounds faster. This was **not** a usable upgrade:

- Mapping improved the observed host RAM floor from 25,813 to 59,954 MiB. But the native log explicitly disabled `STRATA_PIPED_CONCURRENT` for the staged GGUF source, despite the requested flag. See [the upstream exclusion](https://github.com/Niko1221/Strata/blob/v0.2.37/engine/src/program/generate.cpp#L30646-L30683). While a cold 28,578-token read joined three active writers, their worst SSE pause went **0.100 → 2.839 s**, with [174, 175, 174] → [1, 1, 1] emissions during the read. The first .74 restoration measured 0.133 s.
- Short exact matches rose 12/20 → 13/20 but lost a previously correct answer (#9). Identical high-effort request hashes gave one fewer reported prompt token per candidate request (793 → 785 total). The comparison stopped at this mismatch and reverted. The above speed and short-answer results were independently recomputed from completed records; the high-effort sets were not scored as a matched pair.
- The first .74 monitor initially expected zero speculative offers. It flagged **after** the complete data were written. The 85-request counter delta, identical native arguments, no assistant, suffix lookup 3 and 42 offers/18 accepted were independently confirmed before proceeding. Subsequent monitors required the exact native command line, model-drafting mode and lookup setting instead of assuming that all offers come from a separate model.

## Runtime and ownership

The isolated [release module](../../localllm/qwen4/qwen4_cuda89.py) checks feed and component signatures, archive and payload hashes, Control preimages and the resulting tree. It uses the existing private Python environment and CPU vision reader. The version-pinned Control edits separate read-only discovery helpers from the monitored family, disable internal engine restarts/reload endpoints under external ownership, and fail rather than dropping required vision. Host and Origin checks remain intact. The key-free endpoint is for a trusted, firewalled LAN only.

Only the exact owned Qwen4 supervisor was asked to drain via pidfd after fresh identity, token/parent, idle API, package, hardware, renter, admission and selector checks. The existing stock Hive session ran each UID1000 server. Both trial endpoints were loopback-only, with expiring permissions and distinct state. Each change back to normal service used a newly generated .74 contract. No other model, client, renter, admission service or hardware setting was stopped or changed. Retained approvals were rebound only to reviewed source hashes.

The last .74 owner was verified at 20:05:36 UTC. An outside TCP connection during the optional post-rollback benchmark ended the **test client** (window exit 1), not production or the outside connection. Both timed arms and the rejection decision were already complete; no partial post-rollback timings were used. Independent UID1000 checks verified the normal LAN UI, key-free SSE `63` (0.341 s), version and capacity. After a further busy precheck deferred, fresh idle checks and 12 LAN requests passed at 20:07:54 UTC: ordered vision, reasoning, tools, JSON, Host/Origin protection, four occupied slots and 4/4 cold retrieval at 49,135 inputs. OctaSpace active, no loopback server, temporary permission, stop marker, lease, switch journal or pending work. GPU-hidden regressions: 759 Python tests run (four skipped), eight shell suites passed, both actual Control/CPU-reader scripted checks and full pinned readiness passed.

[Speed client](../../tests/qwen4_cuda89_client.py) · [High-effort fixture](../../tests/qwen4_cuda89_reasoning.py) · [Decision code](../../localllm/qwen4/release89_comparison.py) · [Offline checks](../../tests/check_qwen4_cuda89_cpu.py). Results are data, never permission to start or stop a model. Do not replay dated controllers, grants or identities.
