# HY4.1 host-side candidate · `hy41-strata-host-rc1`

**Not production.** Only this development branch integrates the five pinned tuning inputs into [the private build](../hy41-strata/build.sh), after the reviewed Strata patches. The [baseline at `f321e53`](https://github.com/Pukerud/LocalLLM/tree/f321e53f21ed3e5819ffed7bada42a41a0bba17f) uses the same repeated probes, not this native variant. Keep `recipe(32)` identical. No deployment, launch approval or replacement of an existing runtime is implied. Never pull this branch into a running checkout. See the [upstream MIT license](../hy41-strata/LICENSE.strata).

- `turns.patch`: only when a long prompt shares the scheduler with a decoder, interleave one 32-token read per four generated tokens. The offset accounts for the fixed slot iteration order. Keep both decoders round-robin, poll both projection tasks and always handle cancellation. Keep the final 12 prompt passes at the original cadence to avoid delaying a nearly ready stream. This trades some long-prompt progress for fewer pauses; it does not make each pause shorter.
- `linear.patch` + `vision_tile.inc`: for supported GSQ CPU projections, share converted weights across four input rows. Retain per-row accumulation, bias, residual and activation order. Other shapes, types and ordinary non-GSQ invocations keep their original kernel.
- `sample.patch` + `gsq_sample.inc`: keep the full-vocabulary distribution. Use stable radix passes on finite logits with the original ID tie break and signed-zero equality. Keep the original top-k, penalties, softmax, top-p and random stream. The greedy scan checks all logits, including any excluded EOS, and selects the first ID on ties. The fast paths are limited to 120,832 tokens.

## Reproduce without a worker

Use the [separate CPU development environment](../../docs/profiles/HY41_STRATA_PREP_20261229.md#reproducing-the-offline-checks), UID 1000, GCC 11.2.0, CPython 3.10.12, x86-64 AVX2/FMA/F16C. `$TREE` is a fresh async `bundle.py source` tree **from the baseline commit**, `$ORIGINAL` the synchronous reviewed source tree, and `$SPARSE_DIRECTORY` the pinned sparse projector **metadata** test fixture, never a model file. Tests apply changes to private temporary copies only. From the LocalLLM root:

```sh
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$WORK/deps310:$PWD/scripts/hy41-strata:$PWD/tests"
nice -n 15 python3 -BS tests/hy41_strata_tune.py "$TREE"
nice -n 15 python3 -BS tests/hy41_strata_sampler.py "$TREE"
nice -n 15 python3 -BS tests/hy41_strata_tile.py "$TREE" "$ORIGINAL" "$SPARSE_DIRECTORY"
```

The scheduler uses a synthetic forward and counts work, **not time**. The sampler uses deterministic synthetic logits. The vision comparison uses random matrix data and a separate sparse synthetic projector, not OCR. For the combined build, `bundle.py source` **on this branch** automatically applies all three patches relative to `engine/src/hy4flash_gguf/` in a new tree, with both `.inc` files beside the patched sources. Its `build.sh` requires a fresh output and workspace. Do not apply the patches twice. Never patch a sealed directory or substitute a local binary for a pinned one.

Before adopting anything, require an independently reviewed clean build and a fresh, authorized testing window. Compare the unchanged 32-token baseline to the new 32-token build before considering 64 or 128. Gate each recipe on the same seven quality groups, real text/vision and resource checks. Measure greedy **and** default-sampled decoding separately, paired wall throughput, short-reply duration during competing reads, worst gap, both retrieval first-token times and OCR. Do not select a recipe from synthetic rates or prompt step counts.
