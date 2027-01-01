# Qwen4 Heretic Q8_0: keep signed Strata 0.1.74

**HostLLM [25] / Hive [13], 31 December 2026.** The private SM86 build took **0.5332 s longer** over the scored workloads and led in only one of five rounds. Two requests did different suffix work. There is **no valid matched speed score**, no upgrade and no scheduled retry. None of the follow-up experiments below is installed. The 100× objective was not met.

## What ran and what was restored

- The first attempt used an unmodified **source build** as reference. Its seventh stream failed the tool-result follow-up before timing. After verified shutdown an external Hive command interrupted the return. No competing command was sent. This attempt is closed and contributes no results below.
- After independent checks and separate authorization, `stock74-direct-v1` ran the private experiment first, then the **signed release**, not another source build. A directory error after the experimental requests required independent verification of that completed evidence. No requests were repeated. The temporary permission was removed and the normal controller restored before measuring stock.
- Key-free LAN generation passed at 13:02:41 UTC. Independent readback at 13:16:54 confirmed signed stock. The last worker check at 15:50:55 after the bounded CPU study found the same approved idle Hive owner, detached `32c68dc`, four slots, two groups, active OSN, empty Docker and no trial permission. This is historical evidence, not a live status probe.
- Preserve the original approval, both spent SM86 claims, earlier claims, releases, clients and admission. Do not replay the GPU or CPU attempts, merge commissioning authority, pull into serving code or interfere with Hive. Any further live work needs fresh clearance, independent eligibility and rollback checks, and a new bounded authorization. The [0.1.99 trial](QWEN4_HERETIC_20261231_CUDA99.md) is separate and has no paired result.

The [overlap recipe](../../localllm/qwen4/qwen4_cuda74.py) kept Q8_0 weights, Q8 Engram, BF16 CPU vision, 1,048,576 configured positions, INT8 KV with 32,768 resident positions, the full resident expert arena, prefill 2,048 and concurrent reads from 8,192 tokens. Physical RTX 3090 order `0,1,3,2` under PCI bus ordering becomes logical devices `0,1,2,3`, split at layers `8,20,32`. Four slots in two groups do not prove four full contexts. `q4_lite` names geometry, not lower weight precision.

## Inference results

Normal sampling (temperature 1.0, top-p 0.95, top-k 20), fixed positive per-request seeds, unchanged reasoning options and hardware settings. Each arm completed 46 controls and 60 warm-up/timed streams, including 50 scored streams (426,340 input and 16,000 output tokens). All 12 bursts per arm had a valid observation of four distinct occupied slots together with four running requests and zero queue within the simultaneous streaming interval. No polling errors. Raw medians over five rounds except the wall sum:

| Measurement | Signed stock | Direct SM86 |
|---|---:|---:|
| Short / long decode, tok/s | 131.4 / 123.4 | 131.5 / 123.5 |
| Short / long prefill, tok/s | 4,722.0 / 10,168.6 | 4,658.7 / 10,105.7 |
| Four short, aggregate output tok/s | 242.802 | 241.440 |
| Three short + one long, aggregate output tok/s | 106.930 | 106.424 |
| Short / long wall, s | 2.21324 / 4.38594 | 2.22326 / 4.40792 |
| Four / mixed wall, s | 8.43484 / 7.18229 | 8.48244 / 7.21641 |
| **Total scored wall, s** | **111.2686** | **111.8018** |
| Separate join: worst writer pause / reader first emission, s | 0.102285 / 3.148188 | 0.105021 / 3.156917 |

All 60 visible stream results and 46 normalized controls matched. Both scored 9/20 on short answers, 2/8 strict and 4/8 numeric on High, 3/3 copies and 4/4 ordered retrieval. Cache control: 3,500 reused. This is not proof of identical hidden reasoning, token IDs, logits or arithmetic.

Each arm reported 957 suffix proposals and 621 acceptances overall; scored requests had three proposals and none accepted. Only **104/106** requests matched on work. Independent native summaries place the three proposals in stock's round 5 solo long read versus the experiment's round 3 mixed continuation. Equal totals cannot repair this. Neither arm used learned drafting. The adaptive cost policy is timing-sensitive in synthetic tests; why it diverged here is not established.

## Where to look next

The sum of elapsed times until every request in each workload had first emitted was 60.48069 s stock vs 60.91627 s experimental. That difference accounts for about 82% of the observed wall gap. It includes queueing and scheduling, not just prefill. The native logs independently show that the largest time worth investigating is **before decoding**, not slot copying alone.

The 50 scored streams used **65 native generation legs** per arm. Each round had one short, one long, five four-agent and six mixed legs including continuations. The following sums use the native `strata serve: prompt` records, rounded to whole milliseconds per leg:

| Workload | Legs | Stock prompt clock (s) | Direct prompt clock (s) |
|---|---:|---:|---:|
| Short | 5 | 3.715 | 3.788 |
| Long | 5 | 14.077 | 14.153 |
| Four short | 25 | 14.324 | 14.478 |
| Mixed | 30 | 26.311 | 26.444 |
| **Total** | **65** | **58.427** | **58.863** |

In [generate.cpp](https://github.com/Niko1221/Strata/blob/119f81f2eff98c9a4516fe563c90cb51ff9fd9f3/engine/src/program/generate.cpp#L19729), `r0` precedes checkpoint joins, parking and restoration, including slot hand-back. `prompt_ms` ends before suffix reset and reindex, which in turn precede `d0`. Native leg decode clocks do not cover all subsequent batched `BDONE` work. These intervals can overlap other requests and are **not additive** with first-emission or wall times. The similar prompt-clock and first-emission differences are not proof of a cause.

Breaking the same clock down by leg, **416 of the 436 extra ms** came from initial prompts. Across 40 short reads the totals were 28,466 vs 28,788 ms (+322); ten long reads took 29,494 vs 29,588 ms (+94). Ten promotions rounded to zero in both arms. Five hand-backs contributed 467 vs 487 ms (+20). The logged leg decode sums were 22,862 vs 22,874 ms. This localizes a difference, not the underlying operation.

The legs counted 604,490 input positions, 178,135 reused and 426,355 fresh in each arm. Zero-reuse reads account for the 426,340 scored inputs; promotions and returns add 15 fresh positions. The legs logged only 2,865 generated tokens. Subtracting from the HTTP total leaves 13,135 (10,210 four-short and 2,925 mixed). This **residual is arithmetic**, not a count of verifier rows, padding, draws or batch emissions.

The long mixed stream switched to solo generation after `13,15,14,15,18` outputs on stock vs `11,16,16,15,17` on direct. Both totals were 75 before the switch and 885 after, but four of five switch points differed. The mixed burst median maximum emission gap was **1.49727 s** stock vs 1.51928 s direct, distinct from the separate writer-join pause. Four slots *decoding* with zero queue were observed on 515/818 four-short and 11/696 mixed polls on stock vs 517/821 and 13/699 on direct. Occupied slots can also be reading. Neither observation measures stage utilization.

### What pipeline profiling would measure

Source audit of the pinned generator and a separate two-span artificial-clock test, **not instrumentation of either measured arm**:

- At [pump entry](https://github.com/Niko1221/Strata/blob/119f81f2eff98c9a4516fe563c90cb51ff9fd9f3/engine/src/program/generate.cpp#L18583) `PipeProbe` samples busy stages, groups and free downstream stages before polling. These are tick-weighted host observations. `done` is when a poll reports completion, not a GPU timestamp. `pc.begin` sets the expert baseline when there are no windows or in-flight groups; it does not clear earlier admissions or drains. A synthetic 700 ms admission therefore appeared beside a 96 ms wall span.
- `pc.window(G.S, G.active)` counts scheduled and active rows at a **completed last-stage window**. In the ordinary path inactive rows are skipped and a nonfinite row can finish without a token. `bt_rows` instead counts emitted `BT` values. Neither is an HTTP stream count. At [idle](https://github.com/Niko1221/Strata/blob/119f81f2eff98c9a4516fe563c90cb51ff9fd9f3/engine/src/program/generate.cpp#L18909), with completed windows, the loop flushes counters and resets batch totals. The final pump scope ends after that flush.
- `pc.drain` records the main loop's elapsed drain and groups in flight **after** `pipe_drain()` returns; it classifies a `BGEN` prefix separately. `BSTOP` and optionally `BYIELD` skip that drain. [Concurrent reads](https://github.com/Niko1221/Strata/blob/119f81f2eff98c9a4516fe563c90cb51ff9fd9f3/engine/src/program/generate.cpp#L21923) can pump decode, finish a span during the read, join the reader and drain without a separate `pc.drain` record. `pc.admission` takes live length and the earlier prompt clock, not `tc4−tc0`. The generator does not call `pc.adapt` or `pc.no_launch`; zeros there prove nothing about activity.
- In the synthetic check the four launch inputs 1/2/3/4 ms each printed as **10 ms**: one aggregate divided by each stage's window count. Do not sum the displayed fields. `group wait` gave 6.5 ms, a mean of host-observed stage intervals, not transit between stages. The second cycle of 1,096 ms included 1,000 ms of idle time because prior launch and done timestamps survive a flush. The second gaps also crossed idle.
- `STRATA_PAR_COUNTERS` needs exactly `1`; `STRATA_P4_TIMING` and `STRATA_TRACE` test presence. Even an empty `STRATA_P4_TRACE` can open a file. Keep these unset on the serving recipe.

### Slot choice, parking and checkpoints

The pinned frontend converts numeric `INFO` values to integers, including zero. With `--batch 4 --batch-groups 2`, native groups 2, prompt cache enabled and no piped MTP, the native code reports `slot_cache=1 slot_read=0`. This gives frontend `slot_gs=2`. It is not the same as the number of occupied slots.

- Under `slot_cv`, `pick_slot()` fills a free row below a busy row in the same group first, otherwise it spreads in order `0,2,1,3`. For example, with only slot 3 busy it picks 2 before 0. With one running group or in-slot reads enabled the hole rule is off. A busy flag can also cover a reservation or a pending release.
- Solo work can be stopped and continued in a slot. With the slot cache, a sole text decoder and no waiters can hand back with at least 32 tokens left, up to twice. Prompt control is serialized; a yielded read retains its reserved slot while giving up control. The replay tested all 16 busy masks and held four real Python readers at synthetic token boundaries, then released slots 2, 0 and 1 and confirmed refill of 2. This is **not** evidence of historical slot order. The numerical extracts did not retain slot IDs.
- The measured argument checks on both arms required `--conversation-cache-min-tokens 1024`. The frontend adds it for a positive cache budget and a supporting binary when unspecified. The native default alone is zero. The profile has 16,384 MiB, eight parked entries and a 16,384 MiB minimum free floor. The threshold applies to the **outgoing** conversation. `park_slot()` skips active, uncached, image, empty or redundant state. `holds()` checks live or checkpoint coverage; `supersedes_richer()` prevents losing a richer parked checkpoint chain.
- Admission can move its own unpinned turn checkpoint. Borrowed, shared or pinned prefixes can still require copies. Other matching shorter checkpoints are preserved. Pool recycling of dropped vectors is distinct from preallocation: `pool_topup()` skips layer splits, even with `CKPT_POOL_READY=4`. Park storage reuse requiring zero later stages also does not apply. The separate KV segment pool permits a 2,048 MiB arena here, not necessarily warm pages. Neither actual allocation, CPU placement nor first-touch cost was measured.

The [native admission timer](https://github.com/Niko1221/Strata/blob/119f81f2eff98c9a4516fe563c90cb51ff9fd9f3/engine/src/program/generate.cpp#L24295) prints `copied in` for `tc4−tc0`, not just the copy. It includes parking, synchronization, state transfer, sampler/bias setup, old slot cleanup, initialization and checkpoint movement or copying. The third admissions of the two bursts (ordinals 3 and 7) totaled 403.9 of 533.4 ms of stock short admissions. No phase trace proves which step was responsible.

| Measured intervals across five rounds | Stock (ms) | Direct (ms) |
|---|---:|---:|
| 35 short admissions | 533.4 | 533.1 |
| 5 long admissions | 277.9 | 286.7 |
| 5 long hand-backs | 141.8 | 145.8 |
| **Sum** | **953.1** | **965.6** |

Even deleting all those stock intervals with no overlap and all other work unchanged gives `111.2686 / (111.2686 − 0.9531) ≈ 1.00864×`. A 1.01× total-wall ratio needs 1.102 s saved. This is an optimistic projection, not recoverable time or the separate median-round promotion test.

## Offline qualification, through 1 January 2027

The following studies use pinned Strata 0.2.26 / engine 0.1.74 source, private Linux SM86 build inputs and/or the retained .73 server with the approved lifecycle edits. They do **not** replace the worker frontend or signed engine. The direct SM86 **executable** is unrelated to the stock direct **slot-copy option**.

### Stock slot transfers

[Startup replay](../../tests/check_qwen4_startup.py) found that Linux CUDA parallel defaults already enable `STRATA_SLOT_COPY_DIRECT`, `STRATA_SLOT_COPY_BATCHSYNC`, checkpoint pooling and slot checkpoint movement. The [stage-parallel host-image prototype](../../scripts/qwen4/slot_stages.py) therefore does not run on the ordinary path. It only overlaps independent checkpoint work and first KV saves. Restores stay on the caller after joins because `kv_stream_reset()` can exit on error. No fallback after experimental transfers start.

[CPU admission replay](../../tests/check_qwen4_admission.py) checked stock queued, blocking, direct checkpoint-prefix and resident-preservation configurations in fresh processes. Independent verification matched all 71 lines: 12 image summaries, 15 direct summaries, 20 expected prototype and 14 expected stock fault diagnostics, and all pass markers. Selected full-copy API extents:

| Prefix tokens | Policy | Calls | Bytes requested | Ordering points | Resets |
|---:|---|---:|---:|---:|---:|
| 1 | Queued | 98 | 67,116,328 | 10 | 10 |
| 4 | Queued | 98 | 67,121,448 | 10 | 10 |
| 3,508 | Queued | 98 | 108,608,808 | 10 | 10 |
| 3,515 | Queued | 98 | 108,698,408 | 10 | 10 |
| 3,515 | Blocking | 98 | 108,698,408 | 0 | 10 |
| 3,515 | Direct-prefix option, full copy | 98 | 108,698,408 | 10 | 10 |
| 28,588 | Queued | 98 | 405,556,008 | 10 | 10 |
| 32,768 | Queued | 98 | 455,047,208 | 10 | 10 |
| 3,508 | Resident, one layer unavailable | 179 | 430,357,944 | 10 | 1 |
| 3,515 | Fully resident | 188 | 466,197,448 | 10 | 0 |

Ordinary bytes for `n` tokens are `67,068,968 + 10 × (ceil(n/4) × 4,224 + (floor(n/4)+1) × 512)`. Each compatible resident layer adds 35,749,904 bytes and nine calls. The separate image round trip requested 217,391,696 bytes at 3,515 tokens. Full hand-back uses direct copying; checkpoint-prefix KV normally uses an image. Even with `STRATA_SLOT_CKPT_KV_DIRECT=1` that prefix route is blocking.

The [fixture](../../tests/qwen4_admission.cpp) checks submitted addresses, sizes, mapped aliases, ownership, per-device private streams, event records, legacy-stream waits, resets and final barriers. Re-recording an event cannot extend a previous wait. Faults must drain pending work, invalidate the target cache and prevent publication. Stock clears continuation; the alternate prototype returns failure. Parking and publication are stubs. This models one legal order, **not** CUDA memory, PCIe traffic, hardware fault recovery or latency. Extra resident copies are not recommended without measured benefit.

### Dispatch, padding and experts

- Launcher `--spec 2` plus default suffix length 3 gives effective `spec=4`, MTP width setting 2 but no draft model, `lookup_max_t=0` and no lookup chain. The compiled verifier limit is eight, initialized capacity four. Ordinary pipelined groups schedule one or two rows; solo suffix windows and eligible known-token short reads use one to four. The SM86 short-read limit is 64 tokens **per eligible piece**, not a bulk prefill limit. Widths 5–8 and tensor-core probes at 9/16 are diagnostic.
- [Dense dispatch audit](../../tests/check_qwen4_dense_dispatch.py): 12 authenticated objects, 2,035 registrations and 10,712 checked host launches in 26 fresh CPU processes. All modeled normal resident widths already fuse scalar-gate auxiliary work. A switch reducing the diagnostic total from 410 to 402 launches added fusion only at widths 5–8. Counts do not measure speed. Do not deduplicate the distinct native/expert quantizers: there are rounding counterexamples.
- The scheduler runs through the last busy row. A leading hole gets token/position zero and loses its cache; trailing unscheduled rows do not. Across all 16 masks per history, 32 live rows and eight leading pads were scheduled. Fresh greedy pads skipped redraw; retained sampled settings produced **40 vs 32 draws** before inactive outputs were discarded. Never infer inactivity from token or position alone. Real frequency, device penalty staging, graph behavior and benefit of masking are unknown.
- Historical isolated GPU events favored the direct top-20 selector (~2.32×), checked picks (~1.62–1.71×) and fixed-Q8 operations (~1.12–1.23×). External Hive activity interrupted the synthetic window before dense timings. Crucially, the fixed-Q8 tests used expert mode 0. Normal SM86 startup selects **mode 8**, bypassing that specialization. Do not disable the default to make it reachable.
- A later [mode-8 experiment](../../scripts/qwen4/mode8.py) specializes only eligible fused Q8 gate/up and down paths at capacities 8/16. It preserves chunk loops, arithmetic, barriers and scatter. Capacity is not a populated-group count. [Build checks](../../tests/check_qwen4_mode8.py) preserved all 730 original instruction streams and added exactly two kernels, no spills. Registers changed 64→63 and 80→40. Full stock and specialized PTX each reassembled to their own embedded cubin byte-for-byte. [Symbolic tracing](../../tests/qwen4_mode8_trace.py) matched 17 block cases and rejected 53 trace mutations; 12 structural mutations also failed as expected. 102 fresh CPU dispatch processes passed. No device arithmetic parity, graph replay, GPU timing or inference qualification.

### Suffix reset and frontend accounting

- [Sparse reset](../../scripts/qwen4/suffix_reset.py) clears whole probe runs from prior trigram homes, including wraparound, rather than always clearing 128 MiB. It falls back outside the pinned layout or above 32,768 prior tokens. [Parity checks](../../tests/check_qwen4_suffix.py) included over-threshold, wrapped and mixed-home cases. The [65-leg replay](../../tests/check_qwen4_legs.py) used synthetic IDs at measured lengths, not user prompts. In the completed single-core worker CPU study, median reset plus reindex fell from 607.24 to 29.47 ms, or 581.61 to 41.23 ms with 64 MiB cache disturbance. Median paired savings were 577 and 540 ms respectively, about 0.5% of the stock wall **if fully transferable**. No model ran in this study.
- The [frontend experiment](../../scripts/qwen4/front74.py) has independent accounting, view and CSV switches, off by default. Disabled output equals the approved source bytes. [Replay](../../tests/check_qwen4_front74.py) on CPython 3.10.12 and 3.12.3 covered 32 matching exchanges / 60 commands, plus malformed records, interrupted reads, hand-backs, simultaneous readers, 45 ownership checks, subsequent requests and concurrent scrapes. All 22 [host units](../../tests/test_qwen4_host74.py) passed on each interpreter.
- On a two-leg fixture the original frontend lost three offers and one acceptance; the correction preserved them without changing seven generated tokens or 36.5 ms decode. A canceled wait no longer counted the same two-token leg twice. `DONE` carries accepted then offered; `BDONE drafts=` adds offered then accepted, but its generated count includes admission. Keep missing values unknown. Cache hits belong to the original segment, not its generated continuation.
- `YIELDED` names a slot and end offset, not a fresh count. The replay reproduced a false 750 tok/s read rate with a contradictory offset. The accounting experiment checks the requested slot, marker order, cancel terminal and contiguous intervals, including foreground STOP drains. It validates the raw delimiter and one canonical offset per command separately from the original resume decision. Repeated, malformed, late or contradictory markers cannot supply timings. Read counts are checked against the expanded sent length; incomplete cancellation and nonfinite reads need not cover it. Invalid evidence omits the affected rate without borrowing another request's statistics. Quarantine can clear only the original confirmed slot view; it cannot settle a departing thread's counters. This replay uses a histogram stub, not authenticated `.73` `Latencies` or an installed HTTP/tokenizer stack. No scored native read yielded, so this does not explain the historical mismatch.
- The optional [GIL-only CPython serializer](../../scripts/qwen4/prompt_csv.cpp) matched all 248,320 IDs and 500 seeded prompts. Unsupported inputs and embeddings use the original conversion. One local 3.10 run took 0.44→0.045 ms at 3,508 IDs and 6.84→0.57 ms at 28,588. This measures command construction only.

### Scope and next measurement

Use only authenticated external inputs with the offline checks: Linux UID 1000, GPUs hidden, isolated network, no ambient overrides, assertions on, `python3 -ISB`, no cores and new private scratch outside source/build/repository. The build audits require the original pinned Ninja tree, GCC 11.2 and CUDA 12.9 kit. Startup's historical paired matrix and the approved frontend sources are **not** in Git. The [build-only host links](../../tests/check_qwen4_host_link.py) stay non-executable (0600). Never install or run them. The [historical pair manifest](../../scripts/qwen4/package_cuda74_pair.py) grants no activation. Keep the [Strata MIT notice](../../scripts/hy41-strata/LICENSE.strata) and applicable ggml and component notices with derived material.

If separately authorized, measure prompt read, park/restore, checkpoint allocation/copy, suffix work, admission phases and stage waits separately. Record actual slot identities, active versus padded rows, expert dispatch and sampler work without collecting prompts or answers. Measure profiling overhead separately. Keep the normal recipe and compare complete requests with identical per-request suffix work, quality, sampling, genuine four-slot overlap and streaming checks. Require five paired rounds, median geometric ratio above 1.01, at least four wins, lower total wall and all regression limits. Deployment requires separate normal authority and rollback review.
