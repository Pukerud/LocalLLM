# LocalLLM maintenance rules

Use the [repository layout](docs/repository-layout.md), [HiveOS operating guide](hive-llm-miner/README.md), and [current profile documentation](docs/README.md). The [former maintenance journal](archive/reports/operator-notes-2026-12-04.md) is preserved as history, not live operating authority.

## Live operations

- **Renters always win.** Never stop or override rentals, containers, admission, unknown GPU jobs, or manually launched inference. Preserve the actual current workload during repository work. A saved profile, run marker, or report does not prove liveness or idleness.
- Before a separately authorized lifecycle change, check the current boot's hardware/fault state, Docker/renters, API requests, package, service, and genuine Hive ownership. Serialize the lifecycle and selector changes. Preserve real UID, PID birth, executable, argv, session, parent and launch-token checks; use pidfds, never broad or numeric-PID signals, adoption, or replay. Preserve fail-closed behavior when identity or coordination changes.
- Run inference and CPU preparation as UID1000. Root is limited to verified package, permission, or lifecycle administration. Use the real Hive environment for normal metadata; preserve privacy of state and receipts. Do not replay archived controllers, grants, receipts, tokens, state or process identities.
- Do not change driver, clock, GPU limits, flight sheet, wallet, or cloud settings for a repository task. No reset, reboot, hardware-failure retry, admission stop, or stale configuration restore. Operator/HiveOS owns power settings. Hold on faults or missing inventory instead of bypassing a gate.
- Serve without a required key only on the trusted, firewalled LAN. Preserve Host/Origin checks, deliberately configured optional authentication, client-side tool validation, and existing token-fitting behavior. For any runtime upgrade, use an isolated, version-pinned build and verify real key-free LAN text, vision if supported, and verified lifecycle behavior; a CPU fixture or readiness is not inference.

## Retained choices

- **[25] / low [13]**: exact `quad-4-cuda74-overlap` Qwen4 Heretic Q8_0/Q8 Engram, Strata 0.1.74, BF16 CPU vision, native 1,048,576 context configured. Four GPUs in order 0/1/3/2, cuts 8/20/32, four serving slots/two groups. No separate MTP. Concurrent reads only at ≥8,192 input tokens. See the [tuning results and LAN handoff](docs/profiles/QWEN4_HERETIC_20261204_CUDA74_NIGHT.md). Former plain `.74` is the comparison and rollback recipe, not the deployed default. Recheck live status rather than rerunning near-1M or trusting a prior slot/resource measurement. The prior one-slot near-1M result does not prove concurrent full windows.
- **[24] / low [12]**: retain the frozen Unsloth IQ4_XS/Q8 PLE/projection/BF16 CPU vision/MTP3/two-slot profile, separate 524,288 YaRN2 state and 65,536 browser output default. The API stays uncapped by default: 65,536 is not a hard clamp or guaranteed generation length. Do not overwrite old native state or model-specific UI preferences.
- Swift remains the installation default. SC117 [7]/[18] remains the bounded two-slot .46 trial. [21]–[23] are not selectable; retain their exact owned-stop detection and bundle/approval dependencies. Keep retired Orca, DeepSeek, TensorSharp and older model routes out of the menu; don't redownload assets based on an archived report.

## Changes and verification

- Keep installed entrypoint names, serving configurations and signed result paths stable. Implementation lives in `localllm/`; root forwarding files are compatibility paths for installed Hive wrappers and identity checks. If approved source files move, review and revalidate the exact permission bindings, not the model, recipe, scope or gates. Older modules may still be required by retained profiles.
- Repository cleanup is not package installation or live approval. Use CPU-only tests/fixtures and read-only checks for a layout change. Do not install, republish, start, stop, or run historical experiments for cosmetic verification. Verify the existing LAN service after changes on a running worker without interrupting clients.
- Put dated reports and superseded scripts in [archive/](archive/README.md); keep unredacted state, identities and credentials outside Git. Publish only sanitized evidence. Continue to use stable menu IDs and update live documentation links when moving files.
