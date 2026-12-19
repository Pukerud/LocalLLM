# HiveOS setup and operation

The `llm-hosting` custom miner starts the selected LocalLLM profile through ordinary Hive supervision. See the [current menu and profile table](../README.md#profiles). Profile availability requires prepared assets and, for gated profiles, exact local approval; the repository alone does not activate a model.

## On a prepared worker

From the repository checkout, run the menu as the regular operator:

```bash
./HostLLM.sh
```

Use **[27]** (low **[15]**) for [Muse Glimmer 1.5 30B Uncensored Q8_0](../docs/profiles/MUSE_GLIMMER_15_DUAL_20261219.md) with two independent native 1M slots, BF16 vision and `xhigh` reasoning, **[25]** for the verified four-slot Qwen4 profile, **[24]** for Unsloth V3.1 with 524,288 context via YaRN2, or **[26]** (low **[14]**) for [NemoChonk Nano 95B Heretic](../docs/profiles/NEMOCHONK_NANO95_512K_LAN_20261218.md) with two fixed 524,288-position F16 slots and no MTP. [9] requests an owned stop, [d] shows details, and [11] exits. **Docker clear** is not the same as an idle API: the menu shows open port-8080 connections separately, plus running/queued requests when Glimmer or NemoChonk is serving. Let requests finish and close remaining clients before switching. **API LIVE** means the selected llama.cpp model ID and live metrics responded, not that a stop is safe. **VERIFIED** means an exact profile approval is present. Confirm a switch with `y` at the prompt; pressing Enter cancels. A confirmation does not bypass the ownership, idleness, or rental checks. For a read-only view without entering the menu:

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

Serve only on a **trusted, firewalled LAN**. The selected engine normally owns port 8080 and the API uses `/v1`. Glimmer and NemoChonk run on separate pinned llama.cpp builds, not Strata, and use `/props` plus Prometheus `/metrics` for monitoring. Key-free access is intentional. Preserve the runtime's existing Host/Origin checks and any deliberately configured optional authentication. For this NemoChonk build, the upstream Host-only DNS-rebinding check is loopback-specific; it is not a LAN Host allowlist. Retired profile IDs are not reused, and archived run records are not start or stop authority.

[Back to LocalLLM](../README.md) · [Documentation & archive](../docs/README.md)
