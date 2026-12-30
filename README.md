# LocalLLM

HostLLM is a terminal menu for managing language models on a HiveOS GPU worker. Choose a Hive profile, check GPU and API activity, then open web chat or connect an OpenAI-compatible client. OctaSpace rentals take priority.

[Quick start](#quick-start) · [Profiles](#profiles) · [HiveOS setup](hive-llm-miner/README.md) · [Documentation and benchmarks](docs/README.md)

![HostLLM HiveOS menu showing GPU usage, API activity and seven Hive profiles, with Unsloth selected.](docs/assets/hostllm-menu.png)

*Example menu. Availability and approval depend on the worker.*

## Quick start

On a [prepared worker](hive-llm-miner/README.md#install-or-refresh-the-package), run this from the repository as the regular operator:

```bash
./HostLLM.sh
```

1. Choose a **HostLLM** number below. Press `d` for profile details or `q` to exit without stopping the miner.
2. To switch models, let requests finish, close clients and confirm with `y`. Selecting the same profile checks readiness without restarting it.
3. Wait for **API READY**. **SELECTED** only identifies the Hive profile. Verification and loading can take several minutes. If Hive is stopped, choosing a profile does not start it.

| Client | Address |
|---|---|
| Web chat | `http://<worker-ip>:8080/` |
| OpenAI-compatible API base | `http://<worker-ip>:8080/v1` |

Use key-free access only on a **trusted, firewalled LAN**. Never expose the endpoint to the internet. **Do not update a running, sealed checkout.**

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

Context includes input and output. These are configured limits, not a guarantee that all slots can be filled at once. **MISSING FILES** means required assets are absent; the menu does not download them. **LOCKED** means the required approval is unavailable. The reference worker retired the weights and approvals for 26 and 27.

For **28**, use API model ID `hy4.1-flash-gsq-rco-q3_k_s-gcsa`. See the [LAN text client](scripts/hy41_chat.py), [tuned Hive restoration](docs/profiles/HY41_STRATA_COMMISSION_20261230.md#tuned-restoration) and [four-GPU benchmarks](docs/profiles/HY41_STRATA_MATCHED_20261230.md).

## Documentation

- [HiveOS installation, switching and safe operation](hive-llm-miner/README.md)
- [Profile guides, benchmark data and historical reports](docs/README.md)
- [Archived README journal](docs/archive/readme-history-2026-12-04.md)
