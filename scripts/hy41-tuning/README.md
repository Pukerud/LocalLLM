# HY4.1 host-side tuning inputs

The [four-GPU comparison](../../docs/profiles/HY41_STRATA_MATCHED_20261230.md) measured all three changes together. The five inputs here are pinned by the [host review](../hy41-strata/host_review.py) and the controller seal. Do not edit them in a serving checkout. The control builder still produces the async source. These changes apply **after** the reviewed [Strata patches](../hy41-strata/) on private development copies only. Do not reapply them to a tuned tree. Source files are not deployment authority. See the [upstream MIT license](../hy41-strata/LICENSE.strata).

- `turns.patch`: only when a long prompt shares the scheduler with a decoder, interleave one 32-token read per four generated tokens. The offset accounts for the fixed slot iteration order. Keep both decoders round-robin, poll both projection tasks and always handle cancellation. Keep the final 12 prompt passes at the original cadence to avoid delaying a nearly ready stream. This trades some long-prompt progress for fewer pauses; it does not make each pause shorter.
- `linear.patch` + `vision_tile.inc`: for supported GSQ CPU projections, share converted weights across four input rows. Retain per-row accumulation, bias, residual and activation order. Other shapes, types and ordinary non-GSQ invocations keep their original kernel.
- `sample.patch` + `gsq_sample.inc`: keep the full-vocabulary distribution. Use stable radix passes on finite logits with the original ID tie break and signed-zero equality. Keep the original top-k, penalties, softmax, top-p and random stream. The greedy scan checks all logits, including any excluded EOS, and selects the first ID on ties. The fast paths are limited to 120,832 tokens.

## Matched performance checks

[The trial harness](../../tests/hy41_strata_bench.py) requires all seven quality groups in the same guarded loopback session before timing. Do not run it against the public chat service. Each of six modes takes three samples. Greedy and full-vocabulary sampling use the same 45/47-token prompts, seed 921, thinking off, 128 emissions and 127 native decode intervals. For sampling request `temperature=0.9`, `top_p=1`, `top_k=-1`, `min_p=0`. The real serializer and native parser in the CPU fixture check that this leaves HY4’s unrestricted native `k=0`; HTTP `top_k=0` instead asks for 64.

Compare a cold 7,092-token lookup on its own with the same lookup joining **after eight visible content events** in an ongoing short stream. Record per-request medians, worst gaps, p95 client event spacing, pauses over 100 ms and both first-token times. Content events need not equal tokens. Require distinct occupied slots and no sampled queue. Paired short answers must overlap while decoding; the joining lookup need not start generating before the short reply finishes. Do not present a quicker short answer as a win if it hides a slower lookup. Retain failed arms, not partial medians.

## Reproduce without a worker

Use the [separate CPU development environment](../../docs/profiles/HY41_STRATA_PREP_20261229.md#reproducing-the-offline-checks), UID 1000, GCC 11.2.0, CPython 3.10.12, x86-64 AVX2/FMA/F16C. `$TREE` is a fresh async `bundle.py source` tree, `$ORIGINAL` the synchronous reviewed source tree, and `$SPARSE_DIRECTORY` the pinned sparse projector **metadata** test fixture, never a model file. Tests apply changes to private temporary copies only. From the LocalLLM root:

```sh
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$WORK/deps310:$PWD/scripts/hy41-strata:$PWD/tests"
nice -n 15 python3 -BS tests/hy41_strata_layout.py "$TREE" "$GCSA_HEADER"
nice -n 15 python3 -BS tests/hy41_strata_tune.py "$TREE"
nice -n 15 python3 -BS tests/hy41_strata_sampler.py "$TREE"
nice -n 15 python3 -BS tests/hy41_strata_tile.py "$TREE" "$ORIGINAL" "$SPARSE_DIRECTORY"
```

For the exact pair of private clean builds, [the compiled object comparison](../../tests/hy41_strata_objects.py) also takes the original and candidate workspaces (`tree/` and `build/` under each) and the same sparse directory. Set `CXX` to the absolute pinned GCC 11.2.0 C++ driver. Neither a new binary nor an arbitrary object is interchangeable with the reviewed bytes. See [offline results and limitations](../../docs/profiles/HY41_STRATA_TUNING_20261229.md).

The layout screen reads only the pinned GGUF directory from `$GCSA_HEADER` and uses the earlier per-card minimum free memory. It holds non-expert memory fixed. This does not prove an alternative will allocate or be faster. The scheduler uses a synthetic forward and counts work, **not time**. Both slot orders are checked, including a long prompt sent after eight output tokens; that check uses actual admission and every later read position. The sampler uses deterministic synthetic logits. The vision comparison uses random matrix data and a separate sparse synthetic projector, not OCR. An integration build needs all three patches applied relative to `engine/src/hy4flash_gguf/` in a new copy, with both `.inc` files beside the patched sources. Never patch a sealed directory or substitute a local binary for a pinned one.

Before adopting anything, require an independently reviewed clean build and a fresh, authorized testing window. Compare the unchanged 32-token baseline to the new 32-token build before considering 64 or 128. Gate each recipe on the same seven quality groups, real text/vision and resource checks. Measure greedy **and** default-sampled decoding separately, paired wall throughput, short-reply duration during competing reads, worst gap, both retrieval first-token times and OCR. Do not select a recipe from synthetic rates or prompt step counts.
