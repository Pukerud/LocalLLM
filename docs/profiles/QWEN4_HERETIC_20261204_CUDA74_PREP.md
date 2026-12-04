# Qwen4 Heretic Q8 — Strata 0.1.74 comparison preparation

**Preparation only. Do not install or run this branch on an active worker.** The approved `quad-4-pipe` 0.1.73 service stays on four RTX 3090s. Only the future, separately approved window may touch Hive or issue a live inference request.

## Drop-in engine, not a different model

[Release v0.2.26](https://github.com/Niko1221/Strata/releases/tag/v0.2.26), tagged source `119f81f2eff98c9a4516fe563c90cb51ff9fd9f3`. The official signed Linux x86-64 CUDA 12.9 `strata-q4-lite` component contains two programs. Use its `strata` GGUF program (0.1.74, `q4_lite`, actual `sm_86` code), not the standalone `.strata` program. Verified the existing trusted Ed25519 feed signer, component signature, release archive and every payload file. A GPU-hidden UID1000 probe confirmed version, geometry and loader compatibility. The engine-only arm uses the same pinned local CUDA 12.9 libraries, Python frontend, tokenizer and BF16 CPU reader as the base. Native `--help` segfaulted in both releases on this host; `--version`, `--geometry` and `--families` passed. It is not a GPU result or a requirement of the serving start path.

All arms preserve the exact publisher Heretic Q8_0 and Q8 Engram, native 1,048,576 configured positions, INT8/32,768 resident KV, 2,048-token chunk, four slots / two groups, cuts 8/20/32 and physical GPUs 0/1/3/2. Same cache allowance and 4 GiB VRAM reserve. No new quant, draft substitution, loop adapter, or RoPE scaling. Separate .74 normal and loopback state; never copy old state, tokens, bindings or permissions.

| Arm | Difference from current baseline |
|---|---|
| `quad-4-cuda74` | Signed 0.1.74 GGUF engine, including the Qwen4 CUDA optimizations. Other explicit settings unchanged. |
| `quad-4-cuda74-overlap` | Engine arm plus existing concurrent read/decode, only for fresh reads of at least 8,192 tokens. Optional, not transfer overlap. |
| `quad-4-cuda74-mtp1` | Engine arm plus the exact Heretic Q8 draft, one proposal per pipelined slot if headroom passes. Optional; not combined with the overlap arm. |

## Bounded live window, only on a fresh explicit go-ahead

The baseline and plain engine arm are the primary comparison. Synthetic 3,508/28,588-token solo and paired requests, two matched four-client 192-output bursts, a mixed burst, and a cold ~28.6K read joining three already-streaming writers. Measure makespan, aggregate completed output, occupied slots, TTFT, and the worst SSE emission gap during the read. Test bounded text, reasoning, synthetic tool callback, JSON, Host/Origin, BF16 ordered colors, and ~49K retrieval. No near-million prompts, GPU permutation search, soak, or new capacity claim. Candidate is eligible only after correct owned measurements and a meaningful improvement without a material solo regression. The overlap arm has a separate writer-gap and reader bound. The draft arm must show the intended native 2x2 drafting groups and nonzero acceptance during the batch workload.

Full preexisting model/frontend/vision and new payload byte checks passed as UID1000. The retained frontend produced the same engine argv for the engine-only pair, and the actual tokenizer counted 3,508/28,588 inputs for the speed fixtures and 49,148 for the isolated retrieval fixture. A GPU-hidden scripted 0.1.74 status/HTTP fixture exercised SSE, Host/Origin refusal and lifecycle endpoints; the independent real CPU vision probe produced distinct finite 2,048-wide embeddings for red and blue. 686 Python fixture cases ran (4 skipped) and all 8 shell suites passed. This is CPU preparation, not a measured speed, correctness, or stability result on 0.1.74.

The staging checkout has no activation authority. The future transaction starts with fresh current boot/hardware, rental, ownership, package, API-idle and installed permission checks. Publish only the reviewed source/approval-policy bindings with identical .73 fallback and retained model recipes. Candidate tests use ordinary Hive ownership and an expiring, boot-bound **loopback-only** permit. A separately confirmed winning LAN start uses a normal exact grant plus real LAN checks. A safe proved same-boot drain may restore .73; a changed owner, missing inventory, current-boot GPU fault, or unknown workload is a hold, not a restart. No service/driver/clock/power/reset operations or renter/admission interruption. No benchmark was run during preparation.
