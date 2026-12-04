# Flash-Next Q8_0 PLE-only variants

2026-10-30, `.69`. The operator normally runs **SC117 .46**. Initial preparation/publication added the options **without stopping, switching, reloading or reconfiguring the running miner**. After explicit live-test authorization, all four new menu routes passed bounded functional checks; the original SC117 .46/IQ4_NL Hive selection and active OctaSpace were restored. Existing IQ4_NL routes remain available. This is not quality/speed or production qualification.

## Menu map

| Model / PLE | Direct HostLLM | Hive HostLLM | Runtime |
|---|---:|---:|---|
| Heretic RE / original IQ4_NL | **3** | **14** | .46 + the existing isolated BF16-gate engine |
| SC117 IQ3_S / original IQ4_NL | **4** | **15** | Direct .45; Hive .46 |
| Heretic RE / **Q8_0** | **5** | **16** | Same .46/BF16-gate engine |
| SC117 IQ3_S / **Q8_0** | **6** | **17** | Direct .45; Hive .46 |
| SC117 Q8_0 / **two-user preset** | **7** | **18** | **.46**, two pipelined slots, 16 GiB/eight histories |

Old Hive SC117 [17] becomes [15]; [17] now deliberately names **SC117 with Q8_0 PLE**. This does not change the selected Hive profile. The low-level Hive selector keeps [1]–[5], adds **[6] Heretic Q8_0** and **[7] SC117 .46 Q8_0**, and later **[8] SC117 Q8 two-user**. See [the separate two-user profile](SC117_Q8_2SLOT.md) for its exact .46/2-slot/2-group policy, isolated state and operator-requested activation; the original choices remain one-slot. Swift/Hauhau and the menu's existing Swift installation default are unchanged.

**Q8_0 here describes only the learned PLE/n-gram table.** It does not turn the IQ3_S experts, Heretic's mixed-quantized experts, or INT8 KV into a different model quantization. No runtime upgrade, retraining, new routing shortcut, YaRN or context extension is involved.

## Exact data source

Only the table-only third shard is downloaded; the rest of the Unsloth Q6 model is neither downloaded nor used:

- Repository: `unsloth/Qwen3.8-Flash-Next-GGUF`.
- Revision: **`38bb39ee97821de2c9009abb7e93950eec396e66`**.
- File: `UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00003-of-00006.gguf`.
- Bytes: **54,400,261,312** (about **50.66 GiB**).
- SHA-256: **`34efd79a80a1ce540a517a5d56171924b66ce1c38b04c904f17ad6d8ef17cf20`**.
- Exactly one tensor: `per_layer_token_embd.weight`, **Q8_0**, shape **[160, 320001536]**, 170 bytes/row.
- Tensor payload: **54,400,261,120 bytes** following the 192-byte header.
- One shared, unchanged published file under `profiles/qwen-flash-next-ple-q8/`; no conversion from the already-lossy IQ4_NL table and no second 54-GB copy for the other model.

Both original model PLE tensors were independently hashed in full. Their **28,800,138,240-byte IQ4_NL payloads are bit-identical**, SHA-256 **`dd55c28902f38cd88134b2a569c51282c5ffce30080487e1a645740115c56cc3`**. The SC117 publisher also documents that this table was untouched by abliteration. This supports using the same matching original-Qwen replacement with either model; it is not a quality benchmark.

Local preparation verifies the full published file checksum, exact one-tensor header/encoding/shape/bounds and immutable provenance pins. Readiness rejects changed path, size, mtime, inode/device, owner, manifest pins, tensor format or symlinks. Each actual Q8 start rehashes the full sidecar **before spawning any model/GPU process**. Initial startup therefore includes additional checksum time.

## Same serving policy, separate state/cache

For the original single-slot variants, the only numerical model input changed is `--ple-gguf`. The later separate two-user preset also changes serving/cache policy to 2/2 and 16384 MiB/eight histories; it never changes the one-slot profiles. The overlay also explicitly binds all **original** model shards through `--native-dense-gguf` (Heretic eight, SC117 two), preventing the table-only shard's unrelated six-shard metadata from triggering model-shard auto-discovery. No Q6 model weights are loaded. Keep the original expert/dense weights, pack, tokenizer, MTP, projector, engine and tuning:

- Native **262144** context; no silent fit/truncation or RoPE extension.
- Four GPUs, split **14,24,36**, one serving slot/group.
- BF16 **CPU** vision; INT8 KV with **32768** resident.
- `--spec 3 --pipeline-windows 2`, auto prefill, trimmed stage weights.
- **8192 MiB / four parked histories**, not four concurrent serving slots.
- Existing thinking/sampling policy, target-verified stock/non-abliterated MTP.
- No mandatory LAN key; preserve Host/Origin checks and deliberately configured optional authentication.

The separate API model IDs end in `-ple-q8_0`; existing model aliases remain accepted. Isolated adaptive profiles, runtime configs and state are:

```text
~/.local/state/locallm-strata/swift15-heretic-re-ple-q8/
~/.local/state/locallm-strata/sc117-iq3s-ple-q8-trial/
```

Original IQ4_NL state/configuration and conversation histories are not rewritten or adopted. Native conversation snapshots are process-local; any file-tier compatibility key also includes the PLE input identity. Never reuse KV computed with another PLE table for a quality comparison. Q8-specific stop commands and Hive supervision require the recorded variant marker and exact process identity; a wrong PLE variant is not an authorized stop target. SC117 remains unqualified/trial-only, including the new variants.

## Preparation and no-stop package addition

If the root-owned parent prevents creation of this **new** directory, create only that directory administratively, then perform downloads/preparation as the normal operator:

```bash
sudo install -d -o "$USER" -g "$(id -gn)" -m 700 \
  "$HOME/.local/share/localllm-strata/profiles/qwen-flash-next-ple-q8"

cd /home/user/LocalLLM
./v1strata.sh --prepare-ple-q8 --download-only
./v1strata.sh --prepare-ple-q8 --prepare

# Narrow add-only mode: safe while the current miner remains running.
sudo ./install-hive-llm-miner.sh --add-ple-q8-profiles
```

The downloader is resumable, size/SHA-pinned, serialized and low-priority. No model-repository code is executed. The original model files are kept for rollback, so this adds the full **54.4 GB** of disk data, not just the difference between table formats.

The **add-only** installer serializes against HostLLM/Hive selection, refuses rentals or a pending lease/journal, checks both .46 candidates as unprivileged `user`, publishes only missing complete inactive Q8 profile directories (including the later two-user choice) and atomically replaces the selector. It refuses to overwrite a differing existing Q8 profile. It verifies that `current`, stable entrypoint links, active profile files and miner markers stay unchanged. It does **not** rewrite rig/wallet files, active wrappers/configs, service state or the selected profile, and contains no stop/start/switch operation.

The ordinary full installer still refuses active workloads and is **not** the no-stop command. Reopen HostLLM after updates; existing shells retain their old menu functions. Merely adding/listing the options does not choose them. A future explicit Hive [16]/[17] selection invokes the existing ownership/rental-checked switching workflow; direct [5]/[6] refuse to replace an already-running Strata instance.

## Later .46 concurrency/cache experiment

The operator authorized temporary parameter tests on 2026-11-01: [seven .46 measurements](../../archive/reports/sc117/SC117_Q8_CONCURRENCY_20261101.md). Two pipelined slots led the measured two-user throughput; eight cached histories reused all eight test histories. These are not new menu defaults or full-context concurrency qualification. Original **Q8 SC117 .46 Hive [17]**, one-slot/four-history settings and active OctaSpace were restored. Partial unnecessary .45 work was cancelled/excluded after clarification. No benchmark controller is pending.

## What was and was not tested

Initial no-stop preparation: full sidecar checksum/header checks, full original-table identity comparison, actual offline readiness for Heretic .46 and SC117 .45/.46, unit/shell checks and add-only publication. [The original receipt](../../results/ple-q8-no-interruption-20261030.json) remains historical; no inference occurred during that stage.

**Later authorized live window:** actual root HostLLM **[5], [6], [16], [17]** loaded the intended runtimes as UID 1000. All passed key-free LAN UI/models/status/health, known text, high-thinking arithmetic, swapped/ordered real images, complete SSE, tool-call formatting (no tool execution), Host/Origin 403, same-origin requests and genuine restoration of all four parked histories. Direct Ctrl+C released the exact owned family/lease; Hive switches stopped only their owned launches. Both Hive variants retrieved `271828` from **259835 actual input tokens** with zero cached prompt tokens. Direct variants also passed approximately 14K-token retrieval. A further cold Heretic Hive startup passed after handoff hardening.

Live work corrected explicit native-shard selection and made new Q8 starts wait for two identical complete identities of their still-unreaped spawned child: exact birth, parent, argv, executable, UID, session and group. Stop/recovery identity checks were not relaxed. The first handoff refusal, ambiguous initial retrieval fixture and asynchronous-start test-driver correction are disclosed in [the sanitized live results](../../results/ple-q8-live-menus-20261030.json); diagnostic receipts do not authorize adoption or stopping another session.

**441 Python tests OK/one skipped; seven shell suites passed.** Final original SC117 .46/IQ4_NL configuration, rig/wallet hashes and GPU limits matched the baseline; OctaSpace active, no lease/journal. No host reboot or driver/runtime change occurred. Only version-matched inactive Q8 metadata and the selector were refreshed afterward.

**Not established:** a matched IQ4_NL-versus-Q8 quality/speed A/B, demanding-task equivalence, broad near-native-context quality, sustained stability/concurrency, or cold persisted-cache recovery. Native per-request timings in the receipt are observations, not comparative benchmarks. Optional-auth support was preserved, not separately reconfigured or retested. SC117 remains trial-only.

Higher table precision may improve fidelity, but does not guarantee smarter answers or unchanged speed. SSD access, cold/warm page cache, available RAM, long prompts and the remaining expert quantization still matter. Strata also supports BF16 PLE; Q8_0 is an opt-in precision/storage compromise, not full-BF16 inference or a performance promotion.
