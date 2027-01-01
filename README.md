# LocalLLM

HostLLM manages language models on a HiveOS GPU worker. See what’s on disk, download missing weights and switch Hive profiles from one terminal. OctaSpace rentals take priority.

[Quick start](#quick-start) · [Model storage](#model-storage) · [Profiles](#profiles) · [HiveOS setup](hive-llm-miner/README.md) · [Documentation and benchmarks](docs/README.md)

![HostLLM showing three profiles on disk, two needing downloads, two retired and the storage controls.](docs/assets/hostllm-menu.png)

*Example data. The list follows the worker’s files, but model numbers stay the same.*

## Quick start

On a [prepared worker](hive-llm-miner/README.md#install-or-refresh-the-package), run this from the repository as the regular operator:

```bash
./HostLLM.sh
```

1. Pick a number under **ON DISK** to use an existing model, or under **NEEDS DOWNLOAD** to see how to restore missing files. Press `r` to refresh, `d` for details or `q` to exit without stopping the miner.
2. To switch models, let requests finish, close clients and confirm with `y`. Selecting the same profile checks readiness without restarting it.
3. Wait for **API READY**. **SELECTED** only identifies the Hive profile. Verification and loading can take several minutes. If Hive is stopped, choosing a profile does not start it.

| Client | Address |
|---|---|
| Web chat | `http://<worker-ip>:8080/` |
| OpenAI-compatible API base | `http://<worker-ip>:8080/v1` |

Use key-free access only on a **trusted, firewalled LAN**. Never expose the endpoint to the internet. **Do not update a running, sealed checkout.**

## Model storage

| Action | How |
|---|---|
| Download or resume | Select **12**, **18**, **24** or **25** when files are missing. Review the files and free space, then confirm with `y`. Enter cancels. |
| Inspect a model | Press `s`, then enter its **HostLLM** number. See missing files, remaining bytes, protected inputs and what can be removed. |
| Delete weights | Press `s`, enter a non-selected model number, then press `x` to preview the exact paths. Type `DELETE 28` for model 28, for example. Deletion is permanent. |
| List storage without changing anything | Run `./HostLLM.sh --storage`. |

With a running Hive profile other than normal [25] Qwen4 .74, `x` only previews files. **NOT DELETED** means nothing was removed or queued. After a confirmed deletion HostLLM rescans the files. Missing **[28]** appears under **NEEDS DOWNLOAD** as **MISSING / OFFLINE BUILD**, not as a one-click download.

With **[25] Qwen4 .74** online and idle, close clients, press `s`, enter another model’s number, press `x` and review the exact paths. Type `DELETE <number>` to confirm. Menu downloads and changes under any other selection require inactive Hive. The separate [Ajax candidate downloader](docs/profiles/AJAX_ODYSSEUS_20270101.md#guarded-ajax-download) only stages model files beside idle stock [25]. Rentals block all changes. HostLLM never stops a service to make room. Approval alone does not prevent removing unused weights. The selected model, shared dependencies and approval records stay. **[28]** can free 184.7 GiB, but HostLLM cannot download or rebuild it automatically. **[24]** removes the weights used by all Unsloth versions.

Deletion checks the reviewed paths and file metadata without reading or hashing the weights. Downloads still require a full SHA-256 match before publication. Downloads preserve 128 GiB free plus 1 GiB for staging. **LOW SPACE** shows the transfer size; select the row to see the shortfall.

Downloading does not build a runtime, grant permission or switch models. **NEEDS SETUP** means a local dependency or preparation step is missing. **LOCKED** means the required approval is unavailable. See [storage safety and preparation](hive-llm-miner/README.md#managing-model-files) before changing files.

## Profiles

HostLLM selects **Hive-managed profiles only**. The separate [Hive selector](hive-llm-miner/README.md#switching-a-running-hive-miner) uses its own numbers and sets the next start on an idle worker.

| HostLLM | Hive selector | Profile | Slots | Context per slot |
|---:|---:|---|---:|---|
| 12 | 1 | [Swift 1.5 Uncensored Q8](docs/profiles/SWIFT15U_2SLOT_2026-09-26.md) · installation default | 2 | 262,144 native |
| 18 | 8 | [SC117 IQ3_S + Q8 PLE](docs/profiles/SC117_Q8_2SLOT.md) · Strata 0.1.46 trial | 2 | 262,144 native |
| 24 | 12 | [Unsloth V3.1 IQ4_XS](docs/profiles/STRATA_V0166_524K_DEFAULTS_20261124.md) · Strata 0.1.66 | 2 | 524,288 via YaRN2 |
| 25 | 13 | [Qwen4-35B-A3B Heretic Q8_0](docs/profiles/QWEN4_HERETIC_20261221_FINISH89.md) · Strata 0.1.74 | 4 | 1,048,576 native |
| 26 | 14 | [NemoChonk Nano 95B Heretic MXFP4](docs/profiles/NEMOCHONK_NANO95_512K_LAN_20261218.md) · llama.cpp | 2 | 524,288 fixed |
| 27 | 15 | [Muse Glimmer 1.5 30B Uncensored Q8_0](docs/profiles/MUSE_GLIMMER_15_DUAL_20261219.md) · llama.cpp | 2 | 1,048,576 native |
| 28 | 16 | [Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA](docs/profiles/HY41_STRATA_RECOVERY_20261230.md) · custom Strata 0.2.45 | 2 | 1,048,576 native |

Context includes input and output. These are configured limits, not a guarantee that all slots can be filled at once. The reference worker retired 26 and 27. HostLLM won’t restore those models or substitute a stock download for the custom 28 build.

For **28**, use API model ID `hy4.1-flash-gsq-rco-q3_k_s-gcsa`. See the [LAN text client](scripts/hy41_chat.py), [tuned Hive restoration](docs/profiles/HY41_STRATA_COMMISSION_20261230.md#tuned-restoration) and [four-GPU benchmarks](docs/profiles/HY41_STRATA_MATCHED_20261230.md).

## Documentation

- [HiveOS installation, switching and safe operation](hive-llm-miner/README.md)
- [Profile guides, benchmark data and historical reports](docs/README.md)
- [Archived README journal](docs/archive/readme-history-2026-12-04.md)
