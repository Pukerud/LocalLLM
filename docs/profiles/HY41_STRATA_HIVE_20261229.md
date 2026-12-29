# HY4.1-Flash on Strata under Hive · 29 December 2026

**Historical hold, superseded by the [successful printed OCR trial and normal Strata LAN service](HY41_STRATA_LAN_20261229.md).** At 20:32:47 UTC both API ports were closed. Hive was running the selected, locked [28]/[16] profile. OctaSpace admission was active. No trial permission, pause lease, switch journal, client, inference process, GPU job or running container was found. This is a dated inspection, not permission to start anything.

[Numeric evidence](../../results/hy41-strata-hive-20261229.json) · [Worker revision](https://github.com/Pukerud/LocalLLM/commit/a66e2f9d74e8b8eff44c5178e568945f5a714206) · [Offline revision](https://github.com/Pukerud/LocalLLM/commit/51b2ff26c1eef188ac97eb5411a2fc6952b00a3e) · [First trial](HY41_STRATA_GPU_20261229.md)

## OctaSpace keeps control

At 19:11:05 UTC, after independent identity, boot, package, lock and empty-worker checks, the operator transaction retired **only** the matching interrupted Strata grant and lease. No miner command, marker edit, generic lease release, admission change or llama.cpp restoration. The normal llama.cpp grant remains closed.

The [fixed supervisor](../../localllm/models/hy41/supervisor.py) permits a [one-shot loopback trial](../../scripts/hy41-strata/hive_trial.py) only through a live, mutually verified administrator and a genuine stock invocation. The first handshake stopped **before permission**: Hive's pinned `miner-run` executes `( run_miner )` in a separate Bash process. We verified that child on the worker. The [ancestry proof](../../scripts/hy41-strata/backoff.py) now requires screen → runner → distinct same-command subshell → installed wrapper → supervisor, with exclusive children and unchanged process identities. A receive-only handshake matched the new seal at 19:45:26. No saved state authorizes a start.

The trial requires the original RUN, stock ancestry, live operator, unchanged selection, active admission, healthy hardware, exclusive GPU and API ownership, and no competing grant or lease throughout. Losing a proof aborts only the owned trial. No miner stop, restart, marker write or pause is part of this path. After the trial was already over, the OctaSpace journal recorded **stop at 19:56:32, start at 19:56:38**. The new RUN timestamp agreed. This demonstrates a later Hive cycle, not its reason, not a rental test during inference and not a model restart.

## What ran on four RTX 3090s

One [custom Strata 0.1.97 build](HY41_STRATA_PREP_20261229.md), [GSQ-RCO Q3_K_S + baked GCSA F16](HY41_GSQ_GCSA_20261229.md), BF16 Engram, CPU Q8 projector, all routed experts resident, two native 1,048,576-position Q4 slots, chunk 32, no draft. The fresh GPU-hidden integrity check of the release and 198,353,767,200 serving bytes took **192.110 s before authorization**. Loopback was ready **40.821 s from grant** at 19:50:01. This is not LAN switch time. Free VRAM in physical order was 6,974 / 5,184 / 5,264 / 5,261 MiB. The completed groups had at least 108,859 MiB RAM available and peaked at 66 °C.

| Sequential successful check | Slot | Input / output | TTFT (s) | Wall (s) |
|---|---:|---:|---:|---:|
| Arithmetic, Off | 0 | 37 / 2 | 0.3175 | 0.3413 |
| Arithmetic, default High | 1 | 34 / 80 | 0.2141 | 2.0782 |
| Transfer, High | 0 | 79 / 250 | 0.5862 | 6.4238 |
| Python aliasing, High | 1 | 98 / 687 | 0.6391 | 16.6537 |
| SQL NULL, High | 0 | 101 / 339 | 0.6666 | 8.4964 |

UI and Host/Origin controls passed. At **19:50:49**, while testing two images, the [live scheduler check](https://github.com/Pukerud/LocalLLM/blob/a66e2f9d74e8b8eff44c5178e568945f5a714206/scripts/hy41-strata/handoff.py#L80-L86) rejected the counts. Only trace locations survived, not the values. The trial did not report a clean completion. At 19:51:10 independent checks proved the worker unleased and clear. This is not evidence of failed OCR, a hardware fault or an OctaSpace interruption. No validated concurrent GPU output, retrieval, matched benchmark, full-window result, speedup or LAN promotion.

## Reproduction and candidate fix — development host only

The synchronous scheduler called `encode_pictures` **before** `DONE` / `BADM`. During CPU projection the first request held the server's control lock. A second request could wait even with a free slot. The [A/B fixture](../../tests/hy41_strata_vision.py) added 600 ms to the mock projection, with the same packaged HTTP handlers, private socket pairs, actual qualification client and unchanged rejection thresholds. The old loop reproduced the refusal: `(busy, waiting, admitting, in_flight) = (1, 1, 0, 2)`. This is a demonstrated mechanism, **not a recovered live counter sample**.

The [revised scheduler](../../scripts/hy41-strata/gsq_dual.inc) owns the validated pixels before acknowledging admission. [CPU projection](../../scripts/hy41-strata/vision.patch) runs per slot with at most five threads each and no cross-request image reuse. Only the scheduler uploads rows, binds the cache and runs CUDA. Projection or upload failure stops the engine rather than generating a text-only answer. The existing CPU ceiling of 2,097,152 normalized pixels per image is checked before admission; the aggregate limit remains 4,096 tokens. Stop and shutdown request cooperative cancellation; a slot cannot be recycled before its task joins. On scheduler refusal the supervisor now reports bounded numeric counts and the idle flag, never response bodies.

- Both delayed mock requests occupied separate slots, overlapped generation and drained without sampled queueing. Tested peer progress, targeted cancellation, active shutdown, slot reuse and injected errors. All seven **scripted** handler groups and timing checks passed. No synthetic rate is an inference result.
- The [CPU encoder comparison](../../tests/hy41_strata_projector.cpp) used the original sparse projector directory with synthetic tensor values, not serving weights. Original sequential vs new concurrent projections of 64×64 and 96×64 inputs matched byte for byte across 43,008 finite output values. Cancellation also passed. This is neither CUDA parity nor OCR.
- Fresh GPU-hidden UID1000 build: 207 steps, GCC 11.2, NVCC 12.9.86, 61 SM86 cubins, no PTX, glibc floor 2.34. Only the native binary, image preparation module and inventory changed in the runtime. Private transfer round-trip, release checks and simulated [Hive](../../tests/hy41_strata_hive.py) and [add-only publication](../../tests/hy41_strata_rehearse.py) passed. Local regression: 719 Python tests including six skips, five worker-only modules excluded, eight shell suites passed.

For offline reproduction use the [isolated toolchain](HY41_STRATA_PREP_20261229.md#reproducing-the-offline-checks), the original worker revision's patched source in a separate tree, and a fresh build of the offline revision. `tests/hy41_strata_vision.py` takes the old tree, new tree, new review package, merged header and pinned **sparse** projector metadata in that order. Never run this fixture on the worker.

## Decision at the time

At this inspection the new package was **not installed or GPU-qualified**. Preserve the installed predecessor. A separately reviewed source update and add-only installation must verify the new controller and package, current-boot health, rental state, API idleness, stock ancestry and retained approvals. Recheck the inactive worker and receive-only handshake before any newly authorized trial. Keep admission active; do not use the historical standalone path. Require a fresh full audit, all seven real groups in one run before capped samples, at least 4,096 MiB free per GPU, 24,576 MiB available RAM, 128 GiB disk free and 0 < temperature < 79 °C. Normal LAN operation is a separate decision.
