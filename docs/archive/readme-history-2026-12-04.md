# Archived README — 2026-12-04

This snapshot preserves the project journal from the former README. Dated status, menu numbers and lifecycle instructions below are historical, not live operating guidance. See the [current README](../../README.md) and [documentation index](../README.md).

[Original snapshot](https://github.com/Pukerud/LocalLLM/blob/6cfd0fb/README.md) · Relative links were adjusted for the archive.

---

# LocalLLM — Swift, SC117, Unsloth V3.1 and Qwen4

HostLLM and Hive custom-miner profiles for `.69`: four RTX 3090s and approximately 128 GB RAM. **Swift remains the installation default. Unsloth app0.2.20/engine0.1.66 Hive [24]/low [12] retains 524,288 context via YaRN2, two slots, a 65,536 web-UI default and no API output cap.** Rentals take priority over availability.

## Latest — 2026-12-04, Qwen4 [25] serving four slots on all four GPUs

Same-boot cleanup succeeded; no reboot. The existing Hive screen now serves `quad-4-pipe`: **four simultaneous slots**, exact Q8_0/Engram, BF16 CPU vision, native 1,048,576 configured. Key-free LAN text, vision and a cold 49,150-token retrieval passed. [24] is unchanged and OSN remains active. [Normal LAN handoff](../profiles/QWEN4_HERETIC_20261204_FOUR_SLOT_LAN.md).

## Earlier — 2026-12-04, Qwen4 four-GPU sweep and Hive ownership hold

The best completed all-four-GPU Qwen4 layout ran **four concurrent slots, 141.5 combined output tok/s** vs 84.9 on the one-slot reference. Q8, 1M configured and BF16 vision assets were unchanged; no million-token rerun. The last arm lost its Hive supervisor during startup, so the sweep stopped and the winner was **not deployed**. LAN was down at handoff; OSN stayed active and no retry is queued. [Results and recovery handoff](../profiles/QWEN4_HERETIC_20261204_QUICK_SLOTS.md).

## Earlier — 2026-12-04, Qwen4 [25] left serving for operator testing

**[25]/low [13] was selected and verified serving** on the trusted LAN at the operator's request. The one-slot native-1M recipe passed fresh key-free text and vision checks. [24] is retained unchanged; OSN remained active and there is no scheduled rollback.

## Earlier — 2026-12-04, Qwen4 [25] qualified after operator reboot

**[25]/low [13] is selectable for one native-1M slot**, using the exact two-card `recover-2gpu` recipe. Cold 1,020,982-token retrieval passed in 17:08; the cached follow-up reused 1,021,012 tokens and took 0.42 s. A 30-minute ordinary-load soak and real key-free Hive LAN text/vision test passed. The slower experimental two-slot recipe was not promoted. [24] was restored as the normal selection, with its 512K/UI64K settings untouched, and OSN stayed active. See [post-reboot results and limits](../../archive/reports/qwen4/QWEN4_HERETIC_20261204_POSTBOOT.md).

## Earlier — 2026-12-04, Qwen4 live baseline and GPU fault

The exact Q8 file and pack verified. **[25]** passed live text, swapped BF16 vision and a 65,527-token retrieval on one isolated Hive-owned slot. A two-card GPU bus fault during ~262K prefill ended qualification before any tuning or multiple slots. **[25] remains selected but locked, inference is down, OSN stayed active.** Failed inventory blocked [24] rollback; no reset, reboot or retry queued. See [live/fault results](../../archive/reports/qwen4/QWEN4_HERETIC_20261204_LIVE.md).

## Earlier — 2026-12-04, Qwen4 Heretic Q8 staging

**[25]/low [13] is installed but locked.** The isolated Strata 0.1.73 `q4_lite` build from PR #7774 and BF16 CPU vision passed offline checks. The exact 59.40 GB Q8_0 model still needed download/checksum and full pack validation at this checkpoint. Native 1,048,576 context is configured, not GPU-qualified. No GPU load, measured speed, concurrent-slot capacity or normal-Hive activation for [25] yet. [21]–[23]/low [9]–[11] are retired from selection; their files, histories and owned-stop detection remain. See [staging report](../../archive/reports/qwen4/QWEN4_HERETIC_20261204.md) and [qualification plan](../../archive/reports/qwen4/QWEN4_HERETIC_20261204_PLAN.md).

## 2026-11-24, menu[24] defaults512K context /64K UI output applied

[Applied defaults and live proof](../profiles/STRATA_V0166_524K_DEFAULTS_20261124.md): operator explicitly requested524288/YaRN2 and65536 StrataUI default on[24], then OSN+miner running. Real browser old16K migration/UI POST65536/stream/key-free63 and actual loaded .66/524288/2slots/UID1000/Hive token-parent proof passed, then owned stop/fresh-token new-process restart and final LAN63 with OSN active. API stays unlimited; no hard64K clamp. Old native state and other options retained; current cloud/OC untouched; no GPU setting/reset or renter stop.649PythonOK/4skipped+8shell+14JS. Hard-refresh UI; input+thinking+output must still fit. No pending test/controller. [Evidence](../../results/strata-v0166-524k-ui64k-defaults-20261124.json).

## Earlier — 2026-11-24, separate .66 510K bounded trial PASSED

[Results and limits](../../archive/reports/v3_1/STRATA_V0166_510K_20261124.md): actual510000 cold input,8/8 distributed records correct,**94.667s /5447.7prefill /124.2decode tok/s**; correct cached510139-input follow-up reused510098 tokens in**0.501s**. No hardware fault; same weights/quantization/vision/projection/MTP3/two slots/cache. Original raw helper error is disclosed: a cold-only assertion rejected the completed cached sample; independent CPU validation passed, no inference rerun. [Evidence](../../results/strata-v0166-510k-live-20261124.json). **[24] stays native262144 until separately changed; no permanent512K promotion, broad quality or stability claim.** OSN already inactive was preserved; user flight sheet untouched, temporary test cleaned up, no task pending. Server output default remains unlimited; UI Max tokens blank=Until done,65536 supported within remaining context.

## Earlier — 2026-11-24, first fresh 500K+ request blocked BEFORE GPU/model start

[Closed attempt](../../archive/reports/v3_1/STRATA_V0166_500K_20261124.md): exact isolated 524288/YaRN2 preparation, UID1000/full-data/runtime checks and real pinned-frontend CPU mock **510000-token count/key-free63** passed. An intervening renter finished naturally. After owned miner stop, OSN-managed Wildrig restarted despite the task pause; monitor refused before any frontend/model/500K inference. **No extended-context capacity/speed/IQ result.** Normal prior Hive mining restored, OSN active; original profiles/configs/approvals/cloud/histories unchanged. Temporary experiment permission revoked, no lease/journal/stop marker/controller/test queued. Need a verified miner-only idle pause that preserves admission before a newly scoped test. No service stop or GPU/power/reset/reboot change. [Evidence](../../results/strata-v0166-500k-preflight-20261124.json).

## Historical — 2026-11-23, new option/manual post-reboot test; no power-cap locking

[New option and status](../../archive/reports/v3_1/STRATA_V0220_CANDIDATE.md): exact signed separate runtime/private state, compatible existing tuning/fixes, same V3.1/Q8 PLE/projection/CPU vision/MTP3/native262K/2users/16GiB8histories/default-1. All power-cap comparisons removed; no LocalLLM power/clock writes, HiveOS owns its normal settings. GPU/VRAM/fault/renter/token/UID/pidfd/Host-Origin checks remain. Initial real .66 short feature suite passed;131K prefill failed with GPU3 Xid79/Xid154, cause unknown. Tests stopped, exact owned cleanup performed, no reset/reboot/retry. Latest user explicitly will reboot/test manually: fresh [24] permission excludes this faulted boot; normal Hive can load it only after a different healthy boot. **639Python OK/4skipped +all8shell**, no automated test/controller queued; [23] retained rollback, admission active. [Sanitized evidence](../../results/strata-v0220-trial-20261123.json). No full-context/quality/speed-win claim.

## Historical — 2026-11-22, [23] power-guard repair completed

The operator approved exact300/300/300/280W **or300/300/300/300W**. The read-only hardware guard now accepts both full profiles while preserving all GPU identity/order/driver/VRAM/kernel/fault and rental/ownership gates. **No actual power limits, clocks, drivers, Hive/cloud settings or serving configuration changed.** Both .59 permissions refreshed only for this guard's source SHA. Existing Hive supervision naturally restored selected[23], no manual/duplicate start. Fresh real Hive/UID1000 ownership, key-free LAN63/completeSSE/usage, loaded .59/native262K/two slots/defaultn_predict-1 passed; `undeclared_tool_calls="call"` retained. **620Python OK/4skipped +all8shell**; admission active, no renter stopped, no lease/journal/stop marker or pending controller/test/switch. [Evidence](../../results/strata-v0159-power-policy-repair-20261122.json) / [profile](../../archive/reports/v3_1/STRATA_V0159_TUNED.md). This is startup-repair evidence, not a new speed or real-agent-quality claim.

## Historical — 2026-11-15, [23] call-mode staged without disturbing .46

Only [23] now adds `"undeclared_tool_calls": "call"`, with matching inactive expected config/exact permission. Current .46 process/config/selection and all binaries/weights/templates/tuning remain untouched. CPU HTTP/SSE mock/error-correction checks, real owner readiness,610Python OK/4skipped and8shell suites passed; no candidate GPU request or switch/restart queued. User will test manually later. See [details/limits](../../archive/reports/v3_1/STRATA_V0159_TUNED.md); earlier quality results were versus stock .59, not .46 or real agent-task parity.

## Historical — 2026-11-14, tuned .59 Hive [23] then active

[Full tuned profile/evidence](../../archive/reports/v3_1/STRATA_V0159_TUNED.md): separate Q5_0-MMQ build, scratch reuse, balanced12/24/36 layers and fit-checked solo pipeline. Same frozen weights/Q8 PLE/projection/CPU BF16 vision/stock MTP3/native262K per chat/two slots/16GiB/eight histories; unlimited default unchanged. Six-sample bracketed medians: half-context prefill1374→6420tok/s, request96.80→21.62s; decode roughly13–18% faster across fixtures.72 objective tasks matched baseline outcomes (56correct, no new failures), both196K/259K retrievals and real features/owned Hive restart passed. Bounded evidence, not universal IQ/full-window concurrency assurance. See the separate [qualification receipt](../../results/strata-v0159-overnight-qualification-20261114.json) and final live/soak checkpoint linked in the profile document.

## Historical activation — 2026-11-07, IQ4_XS Hive [21] then ACTIVE

[Unsloth V3.1 IQ4_XS active trial](../../archive/reports/v3_1/UNSLOTH_V31_IQ4XS.md): real key-free LAN text/thinking/ordered vision, projection on/off telemetry, two occupied chat slots/complete SSE, tool-format-only, Host/Origin guards and **8/8 ~4K cache histories** passed. Actual owned Hive stop/restart/new-token verification passed, and **the new model was left running as the miner**, UID1000, native262144/2slots/2groups/16GiB/eight histories, CPU vision, Q8 PLE and projection on. No full-context/quality/speed/stability qualification. Swift's exact current owner session was explicitly stopped after requests drained, not adopted as Hive-owned. Admission/cloud settings retained; no lease/journal/stop marker or pending controller/reboot. See [sanitized results](../../results/unsloth-v31-iq4xs-activation-20261107.json).

## Historical preparation — 2026-11-06, before later switch approval

[Unsloth V3.1 **UD-IQ4_XS** offline preparation](../../archive/reports/v3_1/UNSLOTH_V31_IQ4XS_PREP.md): exact pinned main shards, new Q8 PLE, original-Qwen refusal projection, CPU BF16 vision, supported stock Strata MTP and an **inactive native262K / 2-slot / 8-history** configuration. **Await separate explicit continue before stopping/switching the current LLM, loading/testing the candidate or publishing a serving profile.** Offline checks are not GPU fit/quality/speed qualification. Q4's engram-packaging update was corrected before any Q4 download; IQ4_XS has an explicit “Better UD 3.1 quants” weight-file commit.

Requested TensorSharp **[8]/[19]** menu entries and proven-unused private source/.NET/CUDA13/NuGet/build software have now been removed. Original Swift/SC117 assets, active installed bundle/selection, services and cloud settings are preserved. Only history remains; no TensorSharp/512K retry.

## Historical recovery checkpoint — 2026-11-06, before the later Swift selection

**Cleanup completed; native262K Hive [18] recovered and ACTIVE; TensorSharp GPU deployment rejected.** Hauhau and the single-slot Heretic/SC117 routes were removed. Only unused Hauhau/Heretic model trees were deleted, freeing approximately **137 GiB**; shared SC117 weights, original dense shards, Q8 PLE, CPU vision, runtime and preset metadata remain intact.

During TensorSharp TP4’s **2048-token startup warm-up**, GPU3 fell off the bus (**Xid79**, followed by **Xid154: Node Reboot Required**). No TensorSharp HTTP inference/speed result was obtained, and it is **not deployed**. This was not a 512K test. Root cause remains unknown.

After the operator’s manual restart and “continue,” **all four original GPUs recovered, the current boot’s fault scan was clear, and native262K [18] is ACTIVE**. Fresh rental/ownership checks preceded release of only this task’s exact fault lease; an existing owned startup was observed without duplication. UID1000 key-free LAN text/thinking/vision/concurrent-tags/complete-SSE/tools-format and Host/Origin checks passed. OctaSpace admission stayed active; no renter/container/service was stopped and cloud settings were preserved. No lease/journal, test/controller, reset, reboot or retry is pending.

See **[the full checkpoint](../../archive/reports/retired_models/TENSORSHARP_SWIFT_20261106.md)** and [sanitized results](../../results/tensorsharp-swift-cleanup-20261106.json). Earlier pause instructions and controllers are historical; do not replay them or retry TensorSharp/512K.

## Current menu

| Direct | Hive | Model/runtime |
|---:|---:|---|
| **1** | **12** | Swift 1.5 Uncensored **Q8_K_XL**, existing pinned llama.cpp; BF16 vision, native MTP n3, xhigh, two native-262K slots |
| **7** | **18** | SC117 abliterated IQ3_S with **Q8_0 PLE**, Strata **.46**; two pipelined slots/groups, 16 GiB/eight histories, CPU vision; unqualified trial |
| — | **21** | **CURRENT** Unsloth V3.1 **IQ4_XS** .46; Q8 PLE/projection/CPU vision/stock MTP; native262K/two users/eight histories |
| — | **22** | Retained official Unsloth V3.1 **IQ4_XS** .59 rollback; same frozen model/features |
| — | **23** | Prepared tuned .59 / `undeclared_tool_calls=call`, manual test pending; Unsloth V3.1 IQ4_XS; Q5_0 MMQ, balanced layers/buffer reuse/solo pipeline; same native262K/vision/two users/eight histories |

**[9]** owned stop, **[10]** update, **[11]** exit. Former **[2–6], [8], [13–17] and [19]** are gone; their numbers were not reused. The low-level Hive selector has **[1] Swift / [8] SC117 / [9] Unsloth .46 / [10] official .59 / [11] tuned .59**. High-level [9] uses the verified Hive supervisor to stop the active V3.1 profile.

Hauhau, Heretic and the original one-slot SC117 IQ4_NL/Q8 routes are retired. Orca/DeepSeek retirement also remains in force. Historical source, wrappers and reports remain audit evidence where useful; they are not current serving instructions or permission to redownload retired models.

## Retained settings

### Swift

The retained file is the **27B dense Qwen model**, not Flash-Next:
`Swift-1.5-Qwen3.8-27B-Uncensored-Dynamic-MTP-UD-Q8_K_XL.gguf`.

- Original pinned model/projector retained unchanged; unused TensorSharp software is retired.
- Existing llama.cpp `4cbe8b07`, four-GPU layer split, Q8 K/V, BF16 vision, embedded target-verified MTP depth 3.
- Two **262144-token** slots. Its `--ctx-size 524288` is the aggregate allocation for two native windows, **not** a 512K-per-slot extension.
- Normal xhigh thinking; temperature 1, top-p .95, top-k 20, min-p/presence 0, repetition 1.
- `v1qwen38.sh --print-command --profile swift15u-q8` prints JSON argv without downloading, building or starting inference.

### SC117 two-user

[SC117_Q8_2SLOT.md](../profiles/SC117_Q8_2SLOT.md) documents the separately bounded `sc117-q8-2slot` / `iq3_s-sc117-abliterated-ple-q8-2slot-v0146` preset:

- Strata .46; **native262144 per slot**, two slots/two pipelined groups.
- INT8 KV/32768 resident, BF16 CPU vision, split `14,24,36`, spec 3/windows 2.
- **16384 MiB/eight cached histories**, isolated state/adaptive profile; not proof of eight full-context histories.
- Solo MTP remains; concurrent windows have no drafts. Long prefill can pause another stream.
- Q8_0 applies to the **PLE table only**, not main weights or KV. Original SC117 shards remain required native-dense/provenance dependencies even though the serving PLE is Q8.
- Unqualified trial. **No 512K promotion/retry** or output/thinking-budget change.

## Installation and lifecycle

```bash
cd /home/user/LocalLLM
./HostLLM.sh
```

For an existing live package, after operator-owned preparation and with **no lease/journal/rental**, the narrow publication mode preserves current selection, active files, stable links, miner markers, services and cloud configuration:

```bash
sudo ./install-hive-llm-miner.sh --publish-retained-profiles
```

`--add-ple-q8-profiles` remains a compatibility spelling for this **retained-only** publisher; it cannot reintroduce the retired profiles. The ordinary full installer remains **idle-only** and never stops a workload to make itself run. Never use publication/installation to bypass any future fault hold.

High-level Hive selection verifies exact ownership/ancestry and readiness before changing an owned workload. **Renters always have priority. OctaSpace admission stays running.** New rental/unknown work blocks or yields only our LLM. No `pkill`, numeric-PID signal fallback, GPU reset, driver/clock/power change or cloud-agent suppression.

Use only on a trusted, firewalled LAN: **http://192.168.1.69:8080/**, **no mandatory key, dummy token or Authorization header**. Preserve Host/Origin checks and deliberately configured optional auth. Not public hosting.

## TensorSharp retirement

The failed **2.8.6** trial is historical, not a serving route. Its private source/.NET10/CUDA13/NuGet/build archives and repository preparation/build helpers were explicitly retired after proving them unused. Small calibration/results and private metadata remain audit evidence. System CUDA12.9, driver and actual Swift model/projector were not changed. External/manual TensorSharp detection remains a safety blocker, not stop authority.

The earlier CPU-only LAN tests did not qualify GPU serving: TP4 faulted before HTTP readiness. **No winning configuration or speed improvement exists. No TensorSharp/512K retry.** See the historical [trial/recovery report](../../archive/reports/retired_models/TENSORSHARP_SWIFT_20261106.md).

Historical evidence: [concurrency](../../archive/reports/sc117/SC117_Q8_CONCURRENCY_20261101.md), [two-user activation](../profiles/SC117_Q8_2SLOT.md), [rejected 512K test](../../archive/reports/sc117/SC117_512K_TEST_20261101.md), [PLE pins](../profiles/PLE_Q8.md), [retired Heretic](../../archive/reports/retired_models/HERETIC_RE.md). Their old menu/install instructions are superseded above.
