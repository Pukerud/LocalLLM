# HY4.1 long follow-ups · offline experiment · 30 December 2026

**Not installed.** On a scripted High follow-up, the tuned scheduler reread all 5,702 prompt tokens. This experimental change read 38. A CPU trace counted 179 versus 2 calls to the synthetic prompt forward. **These are work counts, not time, inference quality, or a 100× speedup.** The [real four-GPU results](../../docs/profiles/HY41_STRATA_MATCHED_20261230.md) are for the previous tuning, not this change.

| Follow-up | Total | Common prefix | Reused | Read | Prompt calls | Same slot |
|---|---:|---:|---:|---:|---:|---|
| High, tuned control | 5,702 | 5,685 | 0 | 5,702 | 179 | no |
| High, checkpoint | 5,702 | 5,685 | 5,664 | 38 | 2 | yes |
| Off, control and checkpoint | 5,705 | 5,689 | 5,689 | 16 | 1 | yes |

The tokenization, chat template, slot selection, native admission parser and streaming HTTP handler are real. Answers, image projection, model forward, indexer and device storage are synthetic. The test sends only the visible assistant text back in the conversation. With High, the next prompt includes the entire preceding prompt but not the hidden reply tokens. The full committed prefix therefore no longer matches. With Off, the existing exact reuse already works. Applications that retain reasoning, change a system message, disable caching or use images can behave differently.

## What changes

- [The patch](turn.patch) is an optional overlay for a private source copy of tuned `199b3749`. It is not part of any build, selector, permission or runtime seal. The Python router prefers a **free** matching slot. Only the native scheduler can authorize reuse. The old exact path wins. No reply lookup, copied history between slots, queue, disk cache or change to context limits.
- [One checkpoint per slot](gsq_turn.inc) holds only that slot's 30 sliding-window rings at the end of its text prompt. Each bank requests `30 × 544 × (288 + 128 + 4) = 6,854,400` bytes on GPU 0, before allocator overhead. This is a size calculation, not a hardware allocation measurement. A save or restore issues 90 local copies plus synchronization. That overhead and effects on the other slot are unmeasured.
- The new path requires the **entire previous prompt**, a longer next prompt, and caching enabled. It saves for 2,049–65,535 tokens and requires both committed and incoming lengths ≤65,536. Reread the last 1–32 prompt tokens from a 32-aligned position. The 544-cell bank retains all 512 predecessors even at the worst offset. Restore the position tags, invalidate the discarded suffix and rewind the slot's indexer at a complete group of four. Keep the original sparse prefix in place. Never infer missing carry rows or reuse an arbitrary divergence.
- Short, changed, oversized or ineligible prompts don't use the new checkpoint. Images and cancellation invalidate it. Invalid geometry or allocation blocks startup; failed copies, truncation or indexer restore terminate the experiment rather than continuing with uncertain state. Only chunk 32 is accepted.

## Reproduce on a separate development host

Use the [private offline environment](../../docs/profiles/HY41_STRATA_PREP_20261229.md#reproducing-the-offline-checks) as UID 1000. Set `CXX` to the pinned Jammy G++ 11.2.0 driver. `TREE` is the clean **tuned** source tree, `PACKAGE` the original read-only offline `199b3749` review copy and `GCSA_HEADER` the pinned metadata fixture. Never edit them. Run from LocalLLM with CPython 3.10.12, the verified dependencies and no GPU visibility:

```sh
export CUDA_VISIBLE_DEVICES='' NVIDIA_VISIBLE_DEVICES=void PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$WORK/deps310:$PWD/scripts/hy41-strata:$PWD/tests"
for arm in control checkpoint; do
  ionice -c3 nice -n 15 python3 -BS tests/hy41_strata_followup.py "$TREE" "$PACKAGE" "$GCSA_HEADER" "$arm" --suite || exit 1
done
ionice -c3 nice -n 15 python3 -BS tests/hy41_strata_followup.py "$TREE" "$PACKAGE" "$GCSA_HEADER" protocol
```

[The test](../../tests/hy41_strata_followup.py) authenticates the control inputs, stages copies and checks forward and reverse patch application. A first exploratory Off request exhausted the old fixture's scripted response on exact reuse. The [fixture overlay](../../tests/hy41_strata_turn_mock.patch) starts another script for a new multi-token read after scripted EOS in **both** arms. It records only slot, input offset, length and whether logits were requested. The trace must match every declared prompt and decode interval. The [ring substitute](../../tests/hy41_strata_turn_mock.inc) checks every synthetic predecessor byte and tag, not floating-point results.

Both HTTP arms passed High/Off, Monitor, seven scripted groups and six series of three simulated requests. The protocol test covered all 32 tail lengths in both slots, wraparound, 2,048/8,192/65,536 boundaries, exact reuse, last-token divergence, images, cache controls, cancellation, fault injection and two overlapping decoders after independent 3,072-token restores. Separate regression: 719 Python tests run, six skipped, eight shell suites passed. A temporary host-only recompile of `serve.cpp` linked against the tuned CUDA objects, with 61 SM86 images and no PTX; CLI checks only. This was not a clean build, CUDA execution or deployment artifact. [Upstream license](../hy41-strata/LICENSE.strata).

Before considering deployment, require a separate clean build and review, full GPU qualification, cold-versus-restored output and logit comparisons across indexer transitions, cache invalidation tests and repeated matched latency measurements. Include first-turn overhead, time to first token, paired interference, and memory headroom. Do not substitute a local build into the sealed service.
