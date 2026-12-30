# HY4.1 single-token F16 experiment · 30 December 2026

**No isolated GPU timing.** The [width specialization](widths.patch) passed a CPU arithmetic comparison and was subsequently linked into the [combined candidate](../hy41-combined/README.md). [Four-GPU measurements of both changes together](../../docs/profiles/HY41_STRATA_COMMISSION_20261230.md) showed little change in decode speed. The combined build is not approved for LAN serving. [Upstream license](../hy41-strata/LICENSE.strata).

## Can the current design reach 812.6 tokens/s?

That would be 100× the [retired Q8 result](../../docs/profiles/HY41_FLASH_UNBOUND_SPEED_20261228.md) of 8.126 tok/s, **not** a matched comparison. It would require 1.231 ms per token instead of [22.105 ms at 45.239 tok/s](../../docs/profiles/HY41_STRATA_MATCHED_20261230.md). The two slots interleave single-token forwards; they do not amortize reads with a two-row batch.

[The directory and row checks](../../tests/hy41_decode_widths.py) found 96 merged F16 matrices, all with 3,072 outputs. The [GSQ peer layout](../hy41-strata/strata.patch) assigns routed experts to four devices but leaves these dense operations on GPU 0. The [recipe](../hy41-strata/candidate.py) disables dense tensor parallelism and recompression.

| F16 inputs per row | Matrices | Logical weight bytes per token |
|---:|---:|---:|
| 1,536 | 64 | 603,979,776 |
| 8,192 | 8 | 402,653,184 |
| 16,384 | 24 | 2,415,919,104 |
| **Total** | **96** | **3,422,552,064** |

At one full weight read per token that is **2,781 GB/s on GPU 0** at the target. Even 100% of a nominal RTX 3090's `384 × 19.5 / 8 = 936 GB/s` would take 3.657 ms (273.48 tok/s) for these reads alone. The 61,426,630,656 routed bytes are **resident**, not all read every token. Counting 16 distinct experts of 512 per block gives another 1,919,582,208 logical bytes per token. Those two components together would demand 4,341 GB/s versus 3,744 GB/s nominal on four devices. These are conditional bandwidth estimates, **not** DRAM counters, a measured bottleneck or a limit on every possible multi-token algorithm. The experiment below does not reduce the logical bytes.

## What actually runs

Reviewed the clean tuned `engine/src/hy4flash_gguf` tree, not stock defaults. `mat_stage` calls `quantize_act`; `mat_staged` does not. The main F16 paths in `attention.cu` already use `mat_staged` after the gate in `mla_output`, after plain SwiGLU for shared down, and after the routed latent sum in `latent_moe`. Other `mat_stage` calls in layer-major preparation/finish or staggered verification are not evidence of redundant work at T=1: the sealed route disables layer-major and uses resident streaming. The attention and MoE gate inputs can have other quantized consumers. No global staging change.

`forward.cu` synchronizes at successful GSQ forward completion, checks the peer mailboxes and synchronizes on slot changes before swapping indexers. `peer_tier.cu` rejects unfinished or failed mailboxes. Removing those checks on the basis of source inspection could expose stale results. Profile kernel launches, fences, mailbox latency and host sampling separately before proposing overlap. A true paired forward would need independent attention histories. Sharding requires transfer and synchronization measurements on these PCIe links, not just summing board bandwidths.

## What changed in the private copy

The existing `gsq_half_mv<1>` already handles single-token FP32 activations. Instead of checking column bounds and using a runtime row stride, the variant specializes the three input widths. It groups four successive lane loads before consuming them in the original FP32 FMA and warp reduction order. The projection shape checks, error reporting, multi-token kernel and long cuBLAS route remain in place.

- CPU lane emulation: **1,536/1,536** single-token outputs bit-identical to control on 16 sampled rows from each matrix, synthetic activations, including out-of-range write guards. The original 1–8 column check passed 55,296 comparisons with relative L2 `3.736941e-7` against double accumulation. This does not establish CUDA parity.
- NVCC 12.9.86, SM86 only, no PTX. `cuobjdump` static report: control single-token **40** registers per thread, each specialization **26**, unchanged four-column **40**. Zero reported stack/shared/local bytes in each. Fewer registers do not imply better occupancy or speed. No disassembly claim; `nvdisasm` was unavailable.

Use the separate [offline environment](../../docs/profiles/HY41_STRATA_PREP_20261229.md#reproducing-the-offline-checks) as UID 1000 with GPU visibility disabled. Use the exact clean tuned `TREE` and `BUILD`, private `CUDA_HOME` and absolute Jammy G++ 11.2.0 `CXX`. `ROW_FIXTURE` needs the pinned directory **and** the sampled F16 rows; a header alone will fail. From LocalLLM:

```sh
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$WORK/deps310:$PWD/scripts/hy41-strata:$PWD/tests"
ionice -c3 nice -n 15 python3 -BS tests/hy41_decode_widths.py "$TREE" "$BUILD" "$ROW_FIXTURE"
```

The test checks the 5,200-file source inventory, native binary, compiler flags, patch and reversible result, builds two unlinked objects and runs only a CPU harness. Before any deployment: clean independent build, real GPU arithmetic and logit checks, dual-slot qualification, matched timings and separate operational review. Do not patch a serving checkout.
