# HY4.1-Flash · Hive recovery and document latency · 30 December 2026

**Chat was serving under stock Hive.** At 03:20:11 UTC both slots were idle, all four RTX 3090s belonged to the verified service, OctaSpace admission was active and Docker was empty. The worker had already recovered from a real OctaSpace stop/start without operator intervention. This is a dated observation, not a launch permission or uptime guarantee.

- [Every document observation and both LAN checks](../../results/hy41-strata-documents-20261230.json) · [matched GPU tuning](HY41_STRATA_MATCHED_20261230.md) · [installed controller](https://github.com/Pukerud/LocalLLM/commit/50c0fee8b770cd7c77bd13744567444de7763912)
- HostLLM [28] / Hive [16], `hy4.1-flash-gsq-rco-q3_k_s-gcsa`, custom Strata 0.2.45 / engine 0.1.97. One [GSQ-RCO Q3_K_S trunk with 96 merged GCSA F16 projections](HY41_GSQ_GCSA_20261229.md), BF16 Engram, Q8 CPU vision, 20,992 GPU-resident experts. Two independently generating slots share weights and forward scratch. Each has a native 1,048,576-position limit, Q4_0 KV and 65,536 resident positions. Chunk 32, six Engram threads, draft off. No replicas, smaller context or precision change. Two filled million-token windows were **not** tested.

## What got faster

The matched control → tuned medians on the same GPUs were **32.873 → 41.372 tok/s** sampled solo (+25.85%) and **30.741 → 38.083 tok/s** combined sampled pair wall throughput (+23.88%). A short reply sharing the engine with a newly arriving 7,092-token prompt took **23.3920 → 7.8996 s**. Pauses over 100 ms fell from 113 to 29; the worst visible gap fell from 398.007 to 195.903 ms. In the paired OCR check both answers finished within 7.46 s, previously 11.48 s. OCR was a single check per build, not a median.

**100× new-token generation was not achieved.** Greedy solo stayed effectively flat at 45.278 → 45.239 tok/s. The [historical Q8](HY41_FLASH_UNBOUND_SPEED_20261228.md) result of 8.126 tok/s implies a target of 812.6 tok/s, another 17.96× over tuned greedy. That baseline used different weights and execution, not a matched control. At the target, one read of just the dense F16 targets per token would require about 2,781 GB/s on the primary card versus 936 GB/s nominal. See the [conditional bandwidth calculation and fixed-width kernel experiment](../../scripts/hy41-decode/README.md). The experiment passed CPU row comparisons and compiled, but has no GPU speed result.

## A new question about an existing document

**27/27 correct** on nine independent synthetic ledgers. Each dialogue asked for a random eight-digit value near the start, then a different value at the end. We measured the new follow-up with reuse allowed, then sent that same follow-up with only `cache_prompt=false` changed. The service generated each answer. “Eligible” includes every miss. This tests simple retrieval with tiny visible answers, not general reasoning quality.

| Mode | Hits | Setup wall | Forced full read → eligible wall | Median paired speedup | Both turns |
|---|---:|---:|---:|---:|---:|
| Reasoning Off | 3/3 | 80.9292 s | 80.9443 → 0.2334 s | **346.96×** | **1.995×** |
| High, request server preservation | 0/3 | 86.1031 s | 85.3740 → 85.5355 s | 0.9983× | 0.9992× |
| High, also resend streamed history | 1/3 | 85.6160 s | 84.8372 → 83.8823 s | 0.9992× | 0.9996× |

Times are medians. Speedup is the median of each document's `cold / eligible`, **not** the ratio of column medians. Both turns use `(setup + cold) / (setup + eligible)` with the same initial ingestion in each arm. Three observations per mode, eligible first every time. `cold` forces a prompt read, not a cold boot or a model reload.

- **Off:** each follow-up reused 14,367 of 14,389 tokens and processed 22, then emitted four tokens. First model delta and first visible text coincided: 80.8759 → 0.1570 s (515.26× median paired). This is prompt reuse, not faster decode. The first document still cost 89.7576 s; no slow run was dropped.
- **High, server preservation:** all three reread the document. First model delta 81.8123 → 81.8403 s; visible answer 85.3049 → 85.4637 s.
- **High, streamed history:** two misses and one hit. In the hit, 14,559 of 14,580 tokens were reused. First model delta 81.6859 → 0.1528 s, first visible text 84.7687 → 3.1288 s, completion 84.8372 → 3.2076 s. Both visible answers were correct, but the eligible request emitted 132 tokens versus 138 cold. No token-for-token parity or reliable High acceleration claim.

### Method and verification

The [client](../../scripts/hy41_chat.py) used a fresh conversation scope per document, preserved visible spacing, and checked model, normal stop, complete SSE, native counts and usage. The [scorer](../../tests/hy41_document.py) used 1,100 generated rows, temperature 0, seed 921, limit 768, normal EOS, no concurrent request and no retries. Each hit had to be in the original slot and equal the prior input plus emissions minus the final token not yet fed. Timings start before the HTTP request and end at the complete stream. The first model delta may be reasoning. Native decode rates use `1000 × (output − 1) / interval_ms`.

The first six dialogues (Off, High, High, Off, Off, High) ran with the reviewed audio instance present. The three explicit-history dialogues were a separate follow-up study after the Hive restart with Docker empty. A preflight connection refusal during restart preceded any request in this second series. No imputation or comparison of these environments as randomized treatment arms. The [tested second client and scorer](https://github.com/Pukerud/LocalLLM/tree/91df343b4f8f80adaf78713e3355d3f2eb6321d5) added opt-in streamed history; the first version sent only visible messages. The JSON records both tested source hash pairs. The subsequent offline fixture shares validation code; the real benchmark still requires a full committed prefix or a miss.

All 18 pre/post dialogue checks independently verified stock ownership and idle clients. Across 1,142 resource samples: peak 71°C, minimum free VRAM 5,183 MiB on the tightest card and minimum available RAM 107,444 MiB. The 128 GiB disk reserve held. No prompt, answer, reasoning text or client identity is included. Recalculate without network access from the repository root:

```sh
PYTHONPATH=tests python3 -B - <<'PY'
import json, pathlib, hy41_document
record = json.loads(pathlib.Path('results/hy41-strata-documents-20261230.json').read_bytes())
assert hy41_document.summary(record['observations']) == record['summary']
print(record['summary'])
PY
```

### Trying the client

On a separate client machine on the trusted, firewalled LAN, with a non-sensitive UTF-8 text file:

```sh
python3 scripts/hy41_chat.py --effort off --document notes.txt
```

Ask a first question, then a different question in the same session. Look at **cached / read** and visible latency. Use `/quit` to end. There is no server installation or browser change. Ordinary interactive use does not force the benchmark's sampling parameters. The destination is fixed at `http://192.168.1.69:8080/v1`; the full document and conversation traverse plaintext HTTP on every turn. No proxy, redirects, tools, transcript file or automatic retry.

High is the default; Off is an explicit choice, not a fallback. The client normally retains visible messages only. `--preserve-thinking` requests server-side reasoning preservation. `--exact-history` also keeps streamed model reasoning in memory and resends it to this same endpoint without printing it. These High options are mutually exclusive, change subsequent inputs and can use more context. Neither reliably improved latency. A restart, an occupied or overwritten slot, a changed prefix or an image can defeat reuse.

The native scheduler needs an exact token prefix, not just equal text. [Offline tests](../../scripts/hy41-followup/README.md) reproduced misses from whitespace handling and from two token sequences decoding to identical text. They do not identify the cause of each real miss. A separate, undeployed per-slot checkpoint reduced those examples from 450 to 2 synthetic prefill calls. It still needs real cache, indexer, logit, quality, memory and latency validation.

## How hosting recovered

| UTC | Observation |
|---|---|
| 01:02:04 | The earlier [audit stopped](HY41_STRATA_MATCHED_20261230.md) on Docker work before permission or launch. No partial verification was reused. |
| 01:45:42 | Inactive worker fast-forwarded to `50c0fee` after a new unclaimed stock RUN was verified. The normal controller now seals 126 files. All three runtime versions stayed installed. |
| 01:47:01–01:50:26 | Fresh full verification took 202.447 s. A separate boot-bound normal approval was verified at 01:50:26, not treated as readiness. |
| 01:55:08 | Stock Hive-owned LAN service confirmed on `199b3749`, 279.11 s after claim, with the reviewed runner present. |
| 02:44:51 / 02:45:02 | OctaSpace independently stopped and started Hive. The audio instance was gone at the next inspection. The existing approval remained. |
| 02:49:21 | New genuine Hive RUN, own claim and full verification, new service confirmed after 257.33 s. No second permission, manual restart, marker edit or pause lease. |

The [audio exception](../../localllm/models/hy41/audio.py) applies only to normal HY4 Strata and its pre-grant checks. It requires the single reviewed `octaspace/octa-ai-runner-audiocpp` instance, immutable image, exact ID/start-time binding, matching typed state/configuration and stable inventory. A replacement, restart, second container or failed inspection is **not** exempt. It could see the GPUs; metadata never proves GPU idleness. Independent device ownership, fault, resource, client, admission and genuine RUN checks remain mandatory. Switching, commissioning, publication and other profiles still require empty Docker. OctaSpace can always stop Hive; renters take priority.

Both launches passed real LAN Off and default High arithmetic, simultaneous ordered vision and text in two slots (peak 2, pending 0), foreign Host/Origin rejection and filtered telemetry. Chrome on the first RUN showed all four cards, idle and active slots, a healthy Monitor and About, disabled management, 16 polls and zero failures. The second RUN repeated API and telemetry checks, **not** Chrome. The normal route performs a full audit after each claim. Verifying 198,353,767,200 bytes in 60 s alone would require 3.31 GB/s before loading. **One-minute startup was not achieved.**

Offline regression on the final code: 730 Python tests run, six skipped, five worker-specific modules excluded, eight shell suites passed. Separate CPU rehearsals covered ownership, rental denial, the 126-file seal, seven scripted quality groups and 18 simulated timings. Neither the client nor the experiments changed the running checkout. Never pull into a sealed worker, remove an attempt marker or replay a historical authorization.
