# HiveOS setup and operation

The `llm-hosting` custom miner starts the selected LocalLLM profile through ordinary Hive supervision. See the [current menu and profile table](../README.md#profiles). Profile availability requires prepared assets and, for gated profiles, exact local approval; the repository alone does not activate a model.

## On a prepared worker

From the repository checkout, run the menu as the regular operator:

```bash
./HostLLM.sh
```

**[28]** (low **[16]**) is the [Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA](../docs/profiles/HY41_STRATA_RECOVERY_20261230.md) recipe. The [tuned four-GPU Strata build](../docs/profiles/HY41_STRATA_MATCHED_20261230.md) requires its own exact normal grant, an unclaimed genuine Hive RUN, offline-merged backbone, BF16 Engram and Q8_0 CPU vision. Loopback success does not authorize LAN serving. Do not edit an attempt marker or force a restart. The previous Unbound assets and permissions are retired. Do not infer readiness from the selection, change the running sealed source or restore a historical grant.

Strata shares one model across four GPUs with two independent Q4_0 caches, each limited to 1,048,576 positions. Use API model ID `hy4.1-flash-gsq-rco-q3_k_s-gcsa`. Choose **Reasoning → Off** or send `"reasoning_effort":"none"` for direct answers. The sealed chat template is required. The commissioning endpoint on loopback is not a LAN permission. The [memory measurement and combined candidate](../docs/profiles/HY41_STRATA_COMBINED_20261230.md) describe two different builds. The reference worker is [offline after a supplemental checkpoint check stopped](../docs/profiles/HY41_STRATA_COMMISSION_20261230.md). The fourth build is installed, not approved for LAN use.

The reference worker served the tuned build under stock Hive and recovered after an independent OctaSpace stop/start. Each genuine RUN can claim one attempt and must verify the inputs in full. The boot-bound normal approval survived that restart but was later withdrawn during supervised idle maintenance. Do not issue miner commands, change markers or pause admission to obtain another attempt.

Only the [normal HY4 guard](../localllm/models/hy41/audio.py) and its pre-grant checks recognized one specific OctaSpace audio runner, including its start time, image and configuration. That instance was gone after the restart. A replacement or restarted runner does **not** qualify. The runner could see all four GPUs, so independent GPU ownership and resource checks are essential. The generic menu can withhold readiness when Docker is nonempty; this is not proof the normal API is down. Switches, commissioning, publication and other profiles retain the empty-Docker rule.

The reference worker retired [26] and [27] weights and approvals on 29 December. On independently prepared and approved hosts, use **[27]** (low **[15]**) for [Muse Glimmer 1.5 30B Uncensored Q8_0](../docs/profiles/MUSE_GLIMMER_15_DUAL_20261219.md) with two independent native 1M slots, BF16 vision and `xhigh` reasoning, **[25]** for the verified four-slot Qwen4 profile, **[24]** for Unsloth V3.1 with 524,288 context via YaRN2, or **[26]** (low **[14]**) for [NemoChonk Nano 95B Heretic](../docs/profiles/NEMOCHONK_NANO95_512K_LAN_20261218.md) with two fixed 524,288-position F16 slots and no MTP. [9] requests an owned stop, [d] shows details, and [11] exits.

### Switching a running Hive miner

1. Let requests finish and close clients. **Docker clear** is not the same as an idle API. The menu shows port-8080 connections plus running/queued requests on Strata, Glimmer, Hy4.1 and NemoChonk.
2. Select the new number and confirm with `y` (Enter cancels). HostLLM waits up to 60 seconds for clients to disconnect naturally before invoking the guarded switch **once**. It never forces a client off. A rental, changed listener or failed safety check can still block the switch.
3. Wait for **API READY**. **SELECTED** is the next-start pointer and **VERIFIED** is a profile approval. Neither means the new model has loaded. Hy4.1 and Qwen4 can take several minutes to verify weights and start. The foreground check reports elapsed time and verifies the model, context, serving slots and, for Strata, the engine version. It runs after releasing the launch lock, without sending a chat request.

Selecting the same profile checks the API without stopping or reloading anything. **API LIVE** on the dashboard means the API responds with the expected configuration; it does not prove ownership or idleness. If an operator left Hive stopped, a selection does not start it. If the run changes or readiness times out (15 minutes), check the Hive miner log and refresh the menu. There is no background retry. Cancelling the readiness display does not cancel a completed selection or stop the new miner.

For a read-only view without entering the menu:

```bash
./HostLLM.sh --show-menu --plain
sudo /hive/miners/custom/llm-hosting/profile-menu.sh --list
```

The low-level selector changes only the next-start choice on an idle, rental-free host. It does not launch or restart a miner. Use HostLLM for an authorized switch of a running, verified Hive-owned instance.

## Install or refresh the package

Keep the checkout at `/home/user/LocalLLM` on the target worker. Prepare runtime and model data as the unprivileged operator; see the [profile notes](../docs/README.md#profiles-and-serving).

- **First installation on an idle worker:** run `sudo ./install-hive-llm-miner.sh`. This installs the retained bundles and sets the Hive custom-miner flight-sheet fields; it does not start or stop a workload. Swift is the default for a new installation.
- **Existing package:** use `sudo ./install-hive-llm-miner.sh --publish-retained-profiles` for approved, no-stop publication. It preserves the current selection, active bundle, services, and flight-sheet settings. It refuses on failed readiness, unexpected ownership, rentals, or an active hosting lease. Do not use the full installer on a running worker.

## Operating boundaries

**Renters always have priority.** LocalLLM keeps OctaSpace admission active and will not stop a renter, unknown GPU job, or manual inference process. It verifies ownership and hardware health before switching, and signals only the verified process family. Do not bypass a fault or ownership hold.

For Glimmer, **[d] Details** distinguishes the target precision from the DFlash-2 assistant. The Q4_K assistant proposes tokens; the Q8_0 target verifies them. The recipe name and quantization reflect the exact local permission, not a request parameter. Selecting the same menu number does not reload it. For the two-slot profile, `/props` should show `total_slots: 2` and `default_generation_settings.n_ctx: 1048576`. The two slots share compute, not a 1M context pool. No client-side slot selection is needed.

Serve only on a **trusted, firewalled LAN**. The selected engine normally owns port 8080 and the API uses `/v1`. The normal HY4 Strata route checks Host/Origin and provides `/health`, `/v1/status`, `/slots` and filtered JSON `/metrics` for Monitor and About. Hive owns lifecycle controls. The historical HY4 llama.cpp, Glimmer and NemoChonk builds instead used `/props` and Prometheus `/metrics`; a loopback-only Host check is not a LAN allowlist. Key-free access is intentional. Preserve the runtime's existing Host/Origin checks and any deliberately configured optional authentication. Retired profile IDs are not reused, and archived run records are not start or stop authority.

[Back to LocalLLM](../README.md) · [Documentation & archive](../docs/README.md)
