# HY4.1 end controls — CPU experiment only

This is **not** a release recipe, a worker controller or a launch instruction. It does not change any installed files. In the [failed GPU supplement](../../docs/profiles/HY41_STRATA_COMMISSION_20261230.md) request 4 had read 2,691 prompt tokens without reuse. Check 12 established only that at least one finish was not `stop`. Neither the number of emissions nor the finish pair was captured.

## What changes in the disposable copy

- [policy.py](policy.py) supplies the two exact, tokenizer-verified HY4 controls to the original `engine.cpp` option parser. `--stop-ids` **replaces** the list, so both `120025` (EOS) and `120008` (EOT) must be present. The HTTP service already recognizes both. The parallel drain must also recognize both to collect that request's own `BDONE` when the consumer stops early.
- [router.patch](router.patch) is a separate change to the **copy** of the combined Python router. Request-local `ignore_eos` still excludes only primary EOS from the sampler and disables native termination. The router counts an ignored EOT, retains it in token history and checks repetition, without printing the marker or assuming it implies a pending `BDONE`. On native cancellation, discard the router's unusable held-prefix and checkpoint hints, as the scheduler discards its history. The patch never edits a reported finish, token count or interval.
- No change to the sampler, scheduler, weights, context, reasoning mode, vision budget or 768-token test cap. A router delta and new argv would require a distinct reviewed release, plan, ownership checks, authorization and qualification. Never patch an installation or reuse an old permission.

## Reproduction

Use a separate GPU-hidden Linux CPU development environment as UID1000, CPython 3.10.12, reviewed dependencies, C++ compiler, private **development** copies of the [combined build](../hy41-combined/README.md) tree and package, and the pinned GCSA GGUF directory fixture. From the repository root, run these in separate interpreters:

```sh
python3.10 -B tests/hy41_stop_policy.py "$tree" "$package" "$header"
python3.10 -B tests/hy41_stop_policy.py "$tree" "$package" "$header" --aligned
python3.10 -B tests/hy41_stop_policy.py "$tree" "$package" "$header" --aligned --suite
```

[The fixture](../../tests/hy41_stop_policy.py) authenticates the source tree, runtime inventory and scripted forward inputs. It compiles the native parser fragment, full-vocabulary host sampler and scheduler against synthetic logits and simulated CUDA interfaces. The temporary frontend tree has no native executable. The handler uses private socket pairs; no TCP bind or connection. The control uses the packaged router. In the aligned arm only `terminal/serve/server.py` changes in that copy; both router digests are checked. The CPU-only argument check accepts only the fixture's stripped model paths.

| Synthetic case | Control API / native | Aligned API / native |
|---|---|---|
| EOS at 768 | stop / stop | stop / stop |
| Alternate EOT at 768 | stop / length | stop / stop |
| No end by 768 | length / length | length / length |
| Either end at 55 | not tested here | stop / stop |

The aligned arm checks each stopped setup with a same-slot High continuation (2,688 cached, 28 read) and a forced cold comparison (2,716 read). Other cases cover simultaneous streams with different stopping policies, greedy and sampled suppression of EOS, ignored EOT at the cap, a real socket-pair disconnect and two precise consumer interruptions at ignored EOT. The latter close the native generator or set its cancellation event; they are **not** socket disconnects. Check native cancel and peer completion separately, then require clean queues and fresh accounting. `--suite` runs the existing synthetic quality and timing harness rather than the targeted controls.

The experiment can distinguish the two synthetic failure mechanisms. It cannot identify which, if either, occurred on the worker, make an overlong answer fit, qualify the resident boundary or establish any speedup. No model inference, LAN service or GPU evidence.
