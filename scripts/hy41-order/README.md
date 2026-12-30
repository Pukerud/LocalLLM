# HY4.1 short-prompt order · CPU experiment only

The [paired GPU observation](../../docs/profiles/HY41_STRATA_COMMISSION_20261230.md#throughput-and-interruptions) remains a regression: worst sampled visible gap **145.519 → 199.040 ms**, above the 10% threshold. Actual native admission order was not recorded. These synthetic traces neither explain that run nor clear the hold.

## Trade-off

Two fresh text prompts of 33–64 tokens each need two reads at chunk 32. If slot 0 has just completed its first read and slot 1 joins, the stock order finishes slot 0's prompt first. Both of slot 1's reads then interrupt slot 0's stream. The [experimental change](order.patch) runs slot 1 first in each pass of this pair, including paired decode. Every admission recomputes the choice. If slot 1 was ahead, the existing order already puts the lagging read first. There is no timer, new queue, altered tile size, extra forward pass or delayed admission.

For the two affected 45/47-token cases (both prompt assignments):

| Work position, not milliseconds | Tuned and combined control | Combined with order change |
|---|---:|---:|
| Forward call producing slot 0's first token | 2 | 3 |
| Forward call producing slot 1's first token | 5 | 4 |
| Peer prompt work inside slot 0's stream | 32 then 13 or 15 tokens | 13 or 15 tokens |
| Forward calls for both requests | 258 | 258 |

**Slot 0 waits one more full tile before its first token.** The work moved, not disappeared. If the other request arrives *after* the leading stream has started, both peer reads can still interrupt it. This cannot improve the one-request decode rate. No claim about wall time, first-token latency, visible gap or actual GPU throughput.

## Verify offline

Use the authenticated clean tuned and [combined](../hy41-combined/README.md) **source trees** on the separate GPU-hidden UID1000 Linux development host, with the same dependencies and C++ compiler. No worker, runtime installation, CUDA execution or real model.

```sh
python3.10 -B tests/hy41_short_order.py "$tuned_tree" "$combined_tree"
```

[The test](../../tests/hy41_short_order.py) compares 16 admission cases across the tuned and combined schedulers and the combined overlay: both 45/47 mappings, both first admissions, and the second request in the same poll or 1, 2 or 9 passes later. Its deterministic input queue fixes the poll boundary; it does not rely on pipe timing. It verifies every tile and emission, all joint pass orders, overlap, both 128-emission streams and 127 decode intervals each. The two controls matched in all 16 cases. The overlay changed two, not the other 14. Eight further size controls include 32/33 and 64/65 transitions. Replacements after cancellation and an exact cached prefix check order reset and exclusions.

A separate build uses the original asynchronous queue for protocol, cancellation, image, checkpoint, fault and long-prefill tests. [The trace reader](../../tests/hy41_strata_tune.py) verifies the exact warmup, including the combined replay primer, before counting requests. All forwards and CUDA interfaces remain simulated. The experiment is independent of any stop-policy work.

Any later GPU comparison needs new review and explicit approval. Keep the measured baseline and thresholds. Record native admission order, active slot, prompt size, competing read phase and first-emission order, without content. Cover both leads, both mappings, concurrent and late arrivals, and both greedy and sampled requests. Compare both clients' first model delta, first visible content, worst native and visible gaps, wall times and N−1 decode rates. Keep every run and fail on missing coverage. A pause reduction bought by unacceptable initial latency is not a win.
