# Can HY4 skip most of the full-vocabulary sort?

**CPU experiment only.** On one synthetic row family the median time to choose a token fell from 2.361 to 0.819 ms. This does not include the model forward pass, transport, GPU work or prompt processing. It does not measure tokens per second or establish a 100× gain. The worker, controller, policies and all four runtimes are unchanged.

## What changes

The [tuned sampler](../hy41-tuning/README.md) sorts up to 120,832 entries on every unrestricted draw. [This experiment](gsq_draw.cpp) first computes every eligible scalar exponential. It groups them by distance below the maximum scaled logit. It sorts only the bin containing a tentative draw. It returns early only if rounding cannot move the draw across either adjacent probability boundary. Otherwise it discards the tentative RNG update and calls the original implementation, including its last-token fallback. No tail is cut off.

Only the tested 120,832-token, temperature `0.9f`, `top_k=0` (HTTP `-1`), `top_p=1`, unit penalty path is eligible. The original SSE scan rejects nonfinite values even at the excluded ID. Nonfinite scaling, a draw rounded to 0 or 1, unsupported settings, non-nearest rounding, FTZ, DAZ or unmasked SSE exceptions defer to `pick`. The experiment adds a nonvirtual method in a disposable header. It does **not** redirect an engine call. The rebuild with this declaration must reproduce the exact tuned sampler object; the new method is compiled separately without LTO. See the [upstream license](../hy41-strata/LICENSE.strata).

### Why the guard is conservative

Assume the reviewed GCC 11.2 x86-64 command, IEEE binary32 and binary64, nearest-even with gradual underflow and the same scalar `expf`. No relaxed math or reassociation. Sorting the scaled floats breaks ties by ascending ID, including signed zero and ties introduced by division. The nonnegative bin index is monotone in the descending order, including saturation at 2047. Only the index is clamped. Even if the provisional bin search rounds the wrong way, the final test uses the global prefix of the actual candidate.

Let `N <= 120832`, `w` be the *same* binary32 exponential weights as the control, `S` their exact sum, and `P` any exact sorted prefix. The maximum contributes 1. For nonnegative binary64 addition use `g(k) = k*2^-53 / (1-k*2^-53)`. The control sums `S` in double, divides in double, rounds each result to float and sums the rounded probabilities in double. Its cumulative probability differs from `P/S` by at most

```
(1+g(N)) * (1+2^-53) * (1+2^-24) / (1-g(N)) - 1
    + (1+g(N))*N*2^-150  <  5.97e-8
```

The additive term covers subnormal float rounding. In the new total and both prefixes, each contribution crosses at most `N+2048+10` additions, so absolute error is below `1.365e-11*S` per sum. No subtraction of nearly equal masses is used. Including target multiplication, scaling and guard additions, the combined discrepancy is below `6.0e-8*S`. Require both `prefix + 2^-20*total < u*total` and `u*total + 2^-20*total < after` in computed double arithmetic. This is stricter than the error bound. Only then commit the original generator's single step. Scratch contents and floating exception flags are **not** part of the token/RNG equivalence claim.

## Tests and limits · 30 December 2026

[Driver](../../tests/hy41_draw.py) and [synthetic tests](../../tests/hy41_draw.cpp) ran on an AMD Ryzen 7 5800H under WSL, GPUs hidden. Set `CXX` to the absolute private GCC 11.2.0 driver and `CUDA_HOME` as in the tuned build. `TUNED_CLEAN` contains the reviewed tuned `tree` and `build`, not an installation. From the LocalLLM root, as UID 1000:

```sh
CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void ionice -c3 nice -n 15 \
  python3.10 -B tests/hy41_draw.py "$TUNED_CLEAN"
```

The original sampler object (`e2148b8d…`) and the new object (`717a6e6c…`) both import scalar `expf`. The separate probe checks attempted draws on a copy. The linked driver checks every ID and complete 64-bit RNG state against the original. All 689 cases matched: 492 commitments, 196 deferrals and a separate floating environment test. Includes seeded endpoints, both sides of a two-token boundary and a 32,768-token prefix, adjacent double guard values, ties, exclusion, underflow, overflow, nonfinite rejection, two interleaved samplers and 128 alternating overflow/valid rows. The two samplers have different seeds and EOS settings; the fixture history is fixed. No model logits were used.

**Observed difference:** With one `-72` and all other logits zero, a preexisting invalid flag and seed 8, the low MXCSR flags and `fetestexcept` were 49 for the control and 33 for the experiment. The control raises underflow on float normalization. Both preserved the control bits and the existing flag, and both observed `errno=0`. Do not assume a bit-identical floating environment or scratch buffer. Review those dependencies before any integration.

| Four rotating rows per mode | Tuned median ms | Separate object ms | Tuned / experiment |
|---|---:|---:|---:|
| Uniform random logits | 2.360845 | 0.818634 | 2.884× |
| One high peak | 2.362210 | 1.343398 | 1.758× |
| Quarter-step ties | 2.027880 | 0.820487 | 2.472× |
| All equal | 1.263808 | 1.009221 | 1.252× |
| Greedy control | 0.054113 | 0.054423 | 0.994× |
| Top-20 control | 0.371093 | 0.370247 | 1.002× |

Each revision used A/B/B/A with 64 calls per mode per process and no discarded calls. Each timed series also matched IDs and RNG states. The earlier in-file implementation matched 555 cases but slowed top-20 median by 16.1% (0.310372 → 0.360398 ms). It is superseded, not averaged into the second measurement. Even in the second experiment **all four unrestricted maxima were slower**, e.g. peaked 3.406 → 4.298 ms. No streaming-tail improvement is established. Neither test measures the previously observed GPU sampled-pair regression.

[All 3,072 timings](../../results/hy41-strata-draw-20261230.json) are nanoseconds. Each `abba_ns` is indexed by process in A/B/B/A order, mode in table order, then call. `median_ns` pairs are control and experiment. `checks` is total, accepted, deferred, separate flag test. `side_effects` is control then experiment, each `[MXCSR flags, fetestexcept, errno]`, or null when not tested. The first implementation is retained as evidence only.

This is not release material. An actual integration would need fresh review of the caller, floating environment, source and binary, quality parity, matched four-GPU timing and both streaming and first-token latency checks under separate authorization. Do not patch a serving tree, replay a grant, or use this branch for recovery.
