# Muse Glimmer Q8_0: two independent native 1M slots

**19 December 2026 · HostLLM [27] / Hive [15]** · [Measurements](../../results/muse-glimmer-15-dual-20261219.json) · [Paired client](../../tests/glimmer_dual_client.py) · [Profile](../../localllm/models/glimmer/profile.py) · [Previous single-slot tuning](MUSE_GLIMMER_15_Q8_20261219.md)

Two clients can generate at the same time without selecting a slot or changing their API calls. Each has **1,048,576 positions**, shared by its own prompt, history, images, reasoning and answer. This is not a 2M window for one user. The slots have separate KV caches but share the GPUs, so individual streams can slow down while both are active.

Use the existing [chat or OpenAI-compatible API](MUSE_GLIMMER_15_20261219.md#using-the-profile) on the trusted, firewalled LAN. Model ID: `muse-glimmer-1.5-30b-uncensored`. No API key required. `/props` must report `total_slots: 2` and `default_generation_settings.n_ctx: 1048576`. `/v1/models` must report 1,048,576 both loaded and trained. No writable properties, slot control endpoint or UI MCP proxy. Preserve browser Origin checks; the loopback Host check is not a LAN allowlist.

## What changed

- `--ctx-size 2097152 --parallel 2 --no-kv-unified --no-context-shift`. llama.cpp divides the total between fixed slots. Leaving the old total in place would give each client only 524,288 positions. The package's `CONTEXT` is per slot. No RoPE extension.
- Same sealed llama.cpp `b4db4eb`, locally quantized OpenUncensored **Q8_0 target**, F16 keys and values, BF16 vision on the first logical GPU, DFlash-2 Q4_K assistant on the last. The assistant proposes tokens; the Q8_0 model verifies them. Physical order 0/1/3/2, split `11,16,15,11`, full GPU offload, Flash Attention, batch/microbatch 1024/512 and six threads.
- `xhigh` by default (template strength 512, not a token budget). No fixed server output or reasoning cap. Temperature 1, top-p 0.95, top-k 64, min-p 0.

## Matched comparison

**Keep seven probabilistic proposals (`q8-p7`).** On the same worker-local LAN endpoint, the later client started streaming in **0.51 s instead of 4.68 s**. Combined throughput improved **49.2%** and median solo decode changed **−0.9%**. The first client no longer gets the entire machine: the median individual decode rate during the paired LAN repeat was 51.13 tok/s, versus 62.21 when serialized.

| Slots × 1M | Proposal limit / endpoint | Solo tok/s | Per stream when paired, tok/s | Combined tok/s | Later first token | Total solo / paired wall |
|---:|---|---:|---:|---:|---:|---:|
| 1 | 7 · original LAN | 62.20 | 62.21 (queued) | 60.28 | 4.677 s | 12.84 / 25.48 s |
| 2 | 7 · loopback | 62.07 | 44.52 | 80.19 | 0.515 s | 12.94 / 19.15 s |
| 2 | 5 · loopback | 56.92 | 48.07 | 86.85 | 0.516 s | 14.18 / 17.68 s |
| 2 | 3 · loopback | 58.12 | 49.21 | 86.00 | 0.519 s | 14.18 / 17.86 s |
| **2** | **7 · normal LAN repeat** | **61.64** | **51.13** | **89.97** | **0.514 s** | **12.97 / 17.07 s** |

Five proposals gave the best combined rate in the loopback comparison, but both shorter settings added more than 10% to solo wall time. Seven won on weighted time even without that threshold. A separate three-pair holdout with seven proposals (cutting stock, Rust LRU, cartographers; seed 19083) returned **82.87 tok/s** combined.

The two dual-slot `q8-p7` runs illustrate variation. The paired clients accepted 994 of 3,678 proposals on loopback and 1,056 of 3,274 on the normal service. Solo counts were identical at 520/1,688. Do not attribute the entire difference to the endpoint or expect a guaranteed 90 tok/s. These are short samples, not a network-latency test from a second machine.

Three cold single streams, then three pairs (garden + Python, Python + seasons, seasons + garden). Each stream produced 256 positions including reasoning. Same 173/173/171 rendered inputs, seed 528 and publisher sampling defaults. EOS ignored **only** for fixed-work timing. The first reference attempt stopped when the API was not idle; no partial timings were used. The fresh one-slot reference and the final two-slot LAN repeat each accounted for exactly 1,551 input and 2,304 generated positions in the server counters.

- **Solo** and **per stream** are median native decode rates. A queued stream's decode rate excludes its queue delay. **Combined** is 1,536 outputs divided by the sum of the three paired wall times, including queueing and prefill. It is not the sum of two native rates.
- **Later first token** is the median across pairs of the slower client's time to the first reasoning or answer token. One slot showed one active and one deferred request; the two-slot timing tests required two active requests, no observed queue and overlap after both first tokens. All streams completed with usage, zero reused prompt tokens and nonzero native speculative acceptance.
- The loopback trials varied only the probabilistic draft limit. To give solo and paired work equal output weight, selection minimized `2 × total solo seconds + total paired seconds`. We required solo total within 10% of the reference and paired throughput at least 95% of it, preferring seven proposals within 2% of the best eligible time. Holdout results did not select the winner.

## Capacity and isolation

The GPU-hidden fit tool estimated 13,409 → 26,819 MiB of target KV. The physical GPU 0/1/2/3 increments were approximately 2,071/4,126/3,090/4,124 MiB. Starting from the loaded one-slot measurements and reserving another 1,024 MiB on **each** GPU for other overhead left a minimum forecast of 5,486 MiB. The floor for planning was 5,120 MiB, with runtime guards at 4,096 MiB per GPU, 24 GiB available host RAM, no swap and temperatures below 79°C.

Each candidate passed text `63`, separate reasoning, low/medium/high/xhigh strengths, red/blue vision in both orders, a validated typed tool request and result, web UI HTTP, loopback Host and foreign-Origin controls. For isolation, both clients received the same keys at four depths in 5,413-token documents with different correct values. Both had to return their own four records in order. This tests the responses, not just concurrent TCP connections.

**Larger prompts can still block each other.** On a fresh `q8-p7` load, two simultaneous 41,207-token inputs had zero cache reuse and both returned their own four records in order (225 generated positions apiece). The server showed two processing and none deferred. First tokens arrived at 38.94 and 74.53 seconds; the first stream finished at 72.77 s, the pair at 76.39 s. Their generated output did **not** overlap. The short LAN timing pairs, by contrast, had 4.85 s median overlap. This verifies bounded retrieval, not two filled million-token windows, broad quality equivalence or a soak test.

Across 537 loopback observations, minimum free VRAM on physical GPUs 0/1/2/3 was **9,354 / 6,510 / 7,602 / 7,001 MiB**. Minimum available host RAM was 120,184 MiB and peak temperature was 73°C. The tightest card retained 6.36 GiB. Three full slots are not recommended on this layout: another 4,126 MiB on GPU 1 would leave only about 2,384 MiB before extra overhead.

## LAN handoff

The original stock Hive screen and miner-run stayed in place. Under the lifecycle and selector locks, each change required exact current identity, an idle API with no established connections, healthy hardware, active admission and no renter. The verified Glimmer supervisor alone received a pidfd stop request and drained its own child. The stopped bundle was exchanged atomically, with the previous bundle preserved. Only Glimmer metadata, label and profile geometry changed; no model, runtime, cloud, driver, hardware or admission change. Each test used an exact expiring, boot-bound loopback permission, disjoint from normal serving. The same stock runner started the fresh UID1000 processes after full asset checks. No direct server start, archived grant or saved process identity was used.

The normal `q8-p7` LAN service was verified independently at 11:04:29 UTC. Key-free SSE text, parsed reasoning, vision in both orders, typed tools, UI HTTP and foreign-Origin rejection passed, as did two concurrent 5,413-token lookups (4/4 each). The same-path timing repeat passed at 11:05:09 UTC. Isolated Chromium loaded Llama Chat and the correct two-slot properties; a generation request intercepted before submission carried no effort, thinking, budget or output override. No test permission, loopback listener, lease, journal or stop marker remained. Retained profiles [26], [25] and [24] and their permissions were rechecked.

GPU-hidden UID1000 regression: 734 Python tests run, four skipped, all eight shell suites passed. A separate read-only owner check during the regression refused an unexpected workload. The suite includes a temporary executable named `llama-server`; the specific transient was not identified. No intervention was made. After the suite, fresh inspection proved only the original normal server, its ownership on all four GPUs and the two-slot API. Keep checks strict and run postflight separately from process fixtures.

The [one-slot configuration](https://github.com/Pukerud/LocalLLM/tree/ccaafa778ea9a06aa3ac117872f3c5b541f37c97) is historical. A rollback needs fresh scope, idle ownership checks, matching bundle and a fresh exact permission. Selecting [27] again is not a restart.
