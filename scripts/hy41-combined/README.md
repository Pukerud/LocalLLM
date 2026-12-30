# HY4.1 combined candidate · 30 December 2026

**Installed, not serving.** The [primary GPU trial passed, but a separate boundary check stopped](../../docs/profiles/HY41_STRATA_COMMISSION_20261230.md). This directory contains the GPU-hidden build and packaging inputs for `d412d005`. It contains no executable, weights, approval, worker command or fallback. See [the measurement and review record](../../docs/profiles/HY41_STRATA_COMBINED_20261230.md) for tested identities and limitations. [Strata license](../hy41-strata/LICENSE.strata).

## What changes

- [Prompt checkpoints](../hy41-followup/README.md) retain one bounded 6,854,400-byte sliding-window snapshot **per slot** on the primary device. Exact committed text reuse still wins. Otherwise require an unchanged previous prompt of 2,049–65,535 tokens, a longer text request, and both the committed and incoming histories within 65,536 positions. Restore the original slot's rings and rewind its sparse indexer to `32 × floor((previous_prompt_tokens − 1) / 32)`. Replay the final 1–32 tokens plus the new text. This is not arbitrary prefix caching, stored reasoning, cross-slot sharing or a reduction of the native 1M limit.
- The [single-token kernel](../hy41-decode/README.md) specializes the existing half2 projection for input widths 1,536, 8,192 and 16,384. No conversion of weights, changed FMA order, speculation or new multi-token path. The old kernel remains for startup comparison, not runtime fallback.
- [Qualification checks](qualification.patch) compare all outputs of each checked single-token projection against the original GPU kernel during priming, in addition to the sampled double-precision check. [The replay probe](gsq_replay.inc) requires distinct finite reference logits from both slots, advances past the ring margin, restores to 2,048, replays the **original** tails, checks the full vocabulary byte for byte, then resets. Any failure blocks readiness. Both loopback sessions passed these startup checks on CUDA. A changed continuation requires separate HTTP checks; original-tail parity alone is not enough.

## Reconstruct offline

Use a separate UID1000 Linux workspace, [verified upstream checkout, toolchain, private CPython 3.10.12 and dependencies](../../docs/profiles/HY41_STRATA_PREP_20261229.md#reproducing-the-offline-checks). `STRATA` is the pinned v0.2.45 Git checkout, `BASE` an unused private build directory, `TUNED` the **inactive reviewed payload directory** for `199b3749`, and `HEADER` the authenticated sparse row fixture. A worker installation is not an offline payload. Set the absolute pinned CUDA 12.9 `CUDA_HOME`, GCC 11.2 `CC`/`CXX`, host compiler and sysroot paths as on the build host. No downloads or worker writes are part of this procedure.

```sh
set -eu
umask 077
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$DEPS:$PWD/scripts/hy41-strata:$PWD/tests:$PWD/scripts/hy41-combined:$PWD/scripts"
mkdir -m 700 "$BASE"
bash scripts/hy41-combined/compile.sh "$STRATA" "$BASE/clean"
ionice -c3 nice -n 15 "$PY310" -Bu scripts/hy41-combined/package.py \
  "$STRATA" "$BASE" "$TUNED" "$DEPS" "$HEADER"
```

[Source preparation](source.py) authenticates the tuned tree before applying both changes. [Packaging](package.py) reconstructs the source independently, checks all resulting files, ABI, CLI, tokenizer and arguments, then exercises the real scheduler and HTTP handler with a synthetic CPU forward. Only the native executable, router and manifest differ from tuned. The archive round trip and inactive mode do not confer launch permission. A different compiler output is a new candidate, not covered by this review.

The serving policy on `main` remains separate. A candidate needs its own locked, foreground Hive trial and a separately reviewed normal release. Never replace a serving file, withdraw a working permission to force an opening, reset a claim or start a second GPU process.
