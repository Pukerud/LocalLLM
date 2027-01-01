# HiveOS setup and operation

The `llm-hosting` custom miner starts the selected LocalLLM profile through ordinary Hive supervision. See the [current menu and profile table](../README.md#profiles). Profile availability requires prepared assets and, for gated profiles, exact local approval; the repository alone does not activate a model.

## On a prepared worker

From the repository checkout, run the Hive profile menu as the regular operator:

```bash
./HostLLM.sh
```

Every model choice uses Hive supervision. Choose **[12]** for Swift or **[18]** for the SC117 two-slot trial. The former standalone shortcuts are retired. Press `s` for storage, `r` to refresh, `d` for details, `11` or `q` to exit, or `9` to request an owned stop. Use `10` to update only an inactive checkout, never a running sealed one.

### Managing model files

**ON DISK** comes first, in stable HostLLM number order. The [catalogue](../localllm/hive/model_library.py) checks file metadata on each refresh, not hundreds of gigabytes of checksums. Sizes count pinned model inputs, not total directory usage, packs, source backups, generated derivatives or caches. In `--storage`, **ON DISK** includes resumable fragments; **TO FETCH** counts only remaining bytes. A matching size says nothing about approval or API readiness. **CHECK FILES** indicates unexpected size, type, links or permissions; inspect the paths rather than forcing replacement. **NEEDS SETUP** flags missing local preparation files. The normal launch preflight remains mandatory.

Use the regular model owner (UID 1000) in an interactive terminal. Menu downloads require inactive, rental-free Hive. For menu deletion only, the verified normal [25] Qwen4 .74 service can stay online. Close API clients and let any requests finish first. Select a missing model number to see remaining bytes and projected free space. Confirm `y` for a download only. Or press `s`, enter the number and choose `g` to download or `x` to delete if offered. The summary’s **DELETE** column estimates eligible bytes before the final safety checks. No action is queued. Outside the storage screen, `x` still exits.

| Profile | What can be fetched | What is separate |
|---|---|---|
| 12 Swift | Q8_K_XL model and BF16 projector | Prepared llama.cpp. Deletion keeps the shared projector. |
| 18 SC117 | Pinned IQ3_S shards, SHA-256-pinned supporting files and original-Qwen Q8 PLE | [SC117 preparation](../docs/profiles/SC117_Q8_2SLOT.md), including Git-pinned `dense.txt`, manifests, pack and [PLE metadata](../docs/profiles/PLE_Q8.md). Only the two model shards can be removed. |
| 24 Unsloth | Four IQ4_XS shards and Q8 Engram | Removing these weights affects .59, .59 tuned and .66. The [data receipt](../localllm/models/unsloth/prepare_unsloth_v31.py), pack, vector, shared SC117 vision/MTP and approvals stay. |
| 25 Qwen4 | Publisher model, vision and draft inputs | [Preparation](../localllm/qwen4/qwen4_heretic_prepare.py), derived trunk, runtime pack and approval. |
| 26–27 | No automatic download | Retired on the reference worker. Only dedicated pinned weights can be removed. The Glimmer draft and projector stay. |
| 28 HY4.1 | No automatic download | `s` → `28` → `x` previews the merged trunk, BF16 Engram and Q8 vision (184.7 GiB total). The original backbone, adapter, DFly and runtimes stay. Restoration requires [offline intake and merge](../docs/profiles/HY41_GSQ_GCSA_20261229.md) and approval review. |

The [owner tool](../localllm/hive/model_storage.py) uses public HTTPS revisions without credentials, up to 64 MiB/s. It leaves at least 128 GiB plus 1 GiB staging margin; later preparation may need more space. Transfers use private `.hostllm-part` files. Select the same model again to resume an interrupted transfer with a checked byte range, or verify a complete part. A wrong digest, oversized or ambiguous partial needs manual inspection. Existing final files are never replaced. **Download does not switch**: finish preparation and select the model again.

**DELETE** shows removable bytes, `selected`, `shared`, or `-` when nothing is installed. `check`, `review` and `partial` identify files or state requiring inspection. For example, with [25] online: `s` → `28` → `x`. Review the three paths, wait for the worker check, then type exactly `DELETE 28`. Press Enter instead to cancel. Keep clients closed until the operation finishes. Deletion does not read or hash the weight contents. With any other running profile `x` is **Preview files (no deletion)**. **NOT DELETED** means no change was made or queued. Merely selecting a number never deletes anything.

After a confirmed deletion HostLLM checks that the listed files are absent before reporting completion. The menu reads the disk again on return or `r`. Missing [28] moves to **NEEDS DOWNLOAD** with **MISSING / OFFLINE BUILD** even if its approval remains. Selecting it shows the restoration requirements, not a download or switch. Retired [26] and [27] remain under **UNAVAILABLE** when missing.

An unchanged ordinary approval is not a deletion lock. Its file is retained, not revoked or renewed. The selected model, shared dependencies, commissioning, changed or unsafe approvals and active references still block removal of affected files. HostLLM locks all targets and checks their ownership, size, inode, permissions and timestamps against the preview before removing any. This detects changes since preview, not same-size corruption already present at preview. Full SHA-256 checks still apply to downloads. No recursive deletion, runtime, pack, manifest, permission, conversation or cache removal. Restoration may require fresh preparation and approvals because file identities change.

Both actions use the operator’s existing noninteractive sudo access for the [read-only worker guard](../scripts/model_storage_guard.py). Use a trusted, reviewed checkout; do not grant sudo access to a writable script. It checks the installed selection, hardware, active admission, empty Docker, no clients, pause lease or switch journal, and an inactive worker by default. The online delete path requires the same stock Qwen4 RUN, normal grant, launch token, process family, four-GPU placement, exclusive listener and idle scheduler throughout verification. Commissioning and other workloads block the operation. It checks process arguments, mappings and open files for references to the target directories. It rechecks during preparation and holds the existing lifecycle and selector locks only for the final file operations. It never issues miner commands. If interrupted during publication or removal, inspect `--storage` and the exact paths before continuing: changes are atomic per file, not across a group.

**Candidate [29] only:** a [separate foreground downloader](../docs/profiles/AJAX_ODYSSEUS_20270101.md#guarded-ajax-download) can stage the pinned Ajax files before deployment alongside idle stock [25]. It stops on client or rental activity. The reference worker already has all 19 files and a separately staged [GPU-only Jeff runtime](../docs/profiles/AJAX_ODYSSEUS_20270101.md#gpu-routing-and-runtime-staging). The tool and thinking adapters must share GPU 0 with Ajax. [Offline commissioning checks](../docs/profiles/AJAX_ODYSSEUS_20270101.md#offline-commissioning-checks) do not establish real GPU fit or authorize Hive publication. The expired-attempt review is [inspection only](../docs/profiles/AJAX_ODYSSEUS_20270101.md#recovery-review-required), not a switch or recovery command.

### Hy4.1-Flash

**[28]** (Hive selector **[16]**) is the [Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA](../docs/profiles/HY41_STRATA_RECOVERY_20261230.md) recipe. The [tuned four-GPU Strata build](../docs/profiles/HY41_STRATA_MATCHED_20261230.md) requires its own exact normal grant, an unclaimed genuine Hive RUN, offline-merged backbone, BF16 Engram and Q8_0 CPU vision. Loopback success does not authorize LAN serving. Do not edit an attempt marker or force a restart. The previous Unbound assets and permissions are retired. Do not infer readiness from the selection, change the running sealed source or restore a historical grant.

Strata shares one model across four GPUs with two independent Q4_0 caches, each limited to 1,048,576 positions. Use API model ID `hy4.1-flash-gsq-rco-q3_k_s-gcsa`. Choose **Reasoning → Off** or send `"reasoning_effort":"none"` for direct answers. The sealed chat template is required.

On 30 December 2026, the reference worker [returned to the tuned build under stock Hive](../docs/profiles/HY41_STRATA_COMMISSION_20261230.md#tuned-restoration). The combined and native trial builds remain unapproved for LAN use. Normal approval is boot-bound. Each genuine RUN can claim one attempt and must verify the inputs in full. Do not issue miner commands, change markers or pause admission to obtain another attempt.

Only the [normal HY4 guard](../localllm/models/hy41/audio.py) and its pre-grant checks recognized one specific OctaSpace audio runner, including its start time, image and configuration. That instance was gone after the restart. A replacement or restarted runner does **not** qualify. The runner could see all four GPUs, so independent GPU ownership and resource checks are essential. The generic menu can withhold readiness when Docker is nonempty; this is not proof the normal API is down. Switches, commissioning, publication and other profiles retain the empty-Docker rule.

### Switching a running Hive miner

1. Let requests finish and close clients. **Docker clear** is not the same as an idle API. The menu shows port-8080 connections plus running/queued requests on Strata, Glimmer, Hy4.1 and NemoChonk.
2. Select the new number and confirm with `y` (Enter cancels). HostLLM waits up to 60 seconds for clients to disconnect naturally before invoking the guarded switch **once**. It never forces a client off. A rental, changed listener or failed safety check can still block the switch.
3. Wait for **API READY**. **SELECTED** is the next-start pointer and **VERIFIED** is a profile approval. Neither means the new model has loaded. Hy4.1 and Qwen4 can take several minutes to verify weights and start. The foreground check reports elapsed time and verifies the model, context, serving slots and, for Strata, the engine version. It runs after releasing the launch lock, without sending a chat request.

Selecting the same profile checks the API without stopping or reloading anything. **API LIVE** on the dashboard means the API responds with the expected configuration; it does not prove ownership or idleness. If an operator left Hive stopped, a selection does not start it. If the run changes or readiness times out (15 minutes), check the Hive miner log and refresh the menu. There is no background retry. Cancelling the readiness display does not cancel a completed selection or stop the new miner.

**HY4.1 Strata [28] → Qwen4 [25] on the five-release worker:** Use a new `hostllm` session. The [wait check](../localllm/hive/switch_status.py) reads Strata JSON, not llama.cpp counters. The [foreground handoff](../scripts/hy41_to_qwen4.py) requires the verified tuned service, the current boot and claimed RUN, exact live process family, empty slots and admission queue, no clients, and independent normal Qwen4 .74 approval. The approval file used for menu routing is not proof. Only a confirmed operator switch can request a stock stop. The existing inactive selector performs native readiness after drain; the live HY4 watchdog treats another `strata` executable or a normal switch journal as a competing operation.

This is a **one-way handoff**. Returning to Strata [28] requires separate review: the old selector expects a llama.cpp permission. Do not create one. If Hive restarts independently, work arrives or a handoff is interrupted, inspect the actual worker before any recovery. `/run/hostllm-hy41-to-qwen4.pending` is an interruption guard, not authorization to retry. Do not change grants, claims or miner markers. Never copy a menu update over the approved controller.

For a read-only view without entering the menu:

```bash
./HostLLM.sh --show-menu --plain
./HostLLM.sh --storage
./HostLLM.sh --details
sudo /hive/miners/custom/llm-hosting/profile-menu.sh --list
```

The low-level selector uses [different numbers](../README.md#profiles): for example, Swift is **[1]** there but **[12]** in HostLLM. It changes only the next-start choice on an idle, rental-free host. It does not launch or restart a miner. Use HostLLM for an authorized switch of a running, verified Hive-owned instance.

## Install or refresh the package

Keep the checkout at `/home/user/LocalLLM` on the target worker. Prepare runtime and model data as the unprivileged operator; see the [profile notes](../docs/README.md#profiles-and-serving).

- **First installation on an idle worker:** run `sudo ./install-hive-llm-miner.sh`. This installs the retained bundles and sets the Hive custom-miner flight-sheet fields; it does not start or stop a workload. Swift is the default for a new installation.
- **Existing package:** use `sudo ./install-hive-llm-miner.sh --publish-retained-profiles` for approved, no-stop publication. It preserves the current selection, active bundle, services, and flight-sheet settings. It refuses on failed readiness, unexpected ownership, rentals, or an active hosting lease. Do not use the full installer on a running worker.

## Operating boundaries

**Renters always have priority.** LocalLLM keeps OctaSpace admission active and will not stop a renter, unknown GPU job, or manual inference process. It verifies ownership and hardware health before switching, and signals only the verified process family. Do not bypass a fault or ownership hold.

For Glimmer, **[d] Details** distinguishes the target precision from the DFlash-2 assistant. The Q4_K assistant proposes tokens; the Q8_0 target verifies them. The recipe name and quantization reflect the exact local permission, not a request parameter. Selecting the same menu number does not reload it. For the two-slot profile, `/props` should show `total_slots: 2` and `default_generation_settings.n_ctx: 1048576`. The two slots share compute, not a 1M context pool. No client-side slot selection is needed.

Serve only on a **trusted, firewalled LAN**. The selected engine normally owns port 8080 and the API uses `/v1`. The normal HY4 Strata route checks Host/Origin and provides `/health`, `/v1/status`, `/slots` and filtered JSON `/metrics` for Monitor and About. Hive owns lifecycle controls. The historical HY4 llama.cpp, Glimmer and NemoChonk builds instead used `/props` and Prometheus `/metrics`; a loopback-only Host check is not a LAN allowlist. Key-free access is intentional. Preserve the runtime's existing Host/Origin checks and any deliberately configured optional authentication. Retired profile IDs are not reused, and archived run records are not start or stop authority.

[Back to LocalLLM](../README.md) · [Documentation & archive](../docs/README.md)
