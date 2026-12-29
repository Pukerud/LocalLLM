# LocalLLM

Run local language models on a HiveOS GPU worker. HostLLM brings profile selection, GPU status, web chat, and an OpenAI-compatible API into one workflow. OctaSpace renters keep priority.

[Quick start](#quick-start) · [Profiles](#profiles) · [HiveOS setup](hive-llm-miner/README.md) · [Documentation & archive](docs/README.md)

![HostLLM showing Hy4.1-Flash GSQ-RCO Q3_K_S + GCSA running as option 28, the API live, and options 26 and 27 locked.](docs/assets/hostllm-menu.png)

*Earlier llama.cpp snapshot on four RTX 3090s, 29 December 2026. [LAN checks and measured limits](docs/profiles/HY41_GSQ_GCSA_20261229.md#live-qualification). Both APIs were offline after the [Hive-supervised Strata trial](docs/profiles/HY41_STRATA_HIVE_20261229.md).*

## Quick start

On a **prepared HiveOS worker**, run this as the regular operator from the repository checkout:

```bash
./HostLLM.sh
```

**[28] Hy4.1-Flash GSQ-RCO + GCSA** uses a separately verified offline merge. **[25] Qwen4 Heretic** retains its four-slot profile. The operator retired **[26] NemoChonk** and **[27] Muse Glimmer** weights and grants on the reference worker; these menu IDs remain locked there.

Each requires its own local approval. Close API clients, confirm the switch with `y`, and wait for **API READY**. **SELECTED** is only the Hive pointer; verifying weights and loading can take several minutes. Selecting the same model again checks readiness without restarting it. Then connect from your LAN:

| Client | Address |
|---|---|
| Web chat (selected engine) | `http://<worker-ip>:8080/` |
| OpenAI-compatible API | `http://<worker-ip>:8080/v1` |

No API key is required on a **trusted, firewalled LAN**. Do not expose the key-free endpoint to the internet. For initial preparation, an existing package update, or a read-only menu check, see the [HiveOS guide](hive-llm-miner/README.md).

## Profiles

| Profile | Direct | HostLLM Hive | Hive selector | Slots | Configured context |
|---|---:|---:|---:|---:|---|
| Swift 1.5 Uncensored Q8 | 1 | 12 | 1 | 2 | 262,144 native |
| SC117 IQ3_S + Q8 PLE · Strata 0.1.46 trial | 7 | 18 | 8 | 2 | 262,144 native |
| Unsloth V3.1 IQ4_XS · Strata 0.1.66 | — | 24 | 12 | 2 | 524,288 via YaRN2 |
| Qwen4-35B-A3B Heretic Q8_0 · Strata 0.1.74 | — | 25 | 13 | 4 | 1,048,576 native |
| [NemoChonk Nano 95B Heretic MXFP4](docs/profiles/NEMOCHONK_NANO95_512K_LAN_20261218.md) · llama.cpp | — | 26 | 14 | 2 | 524,288 per slot, F16 KV, MTP off |
| [Muse Glimmer 1.5 30B Uncensored Q8_0](docs/profiles/MUSE_GLIMMER_15_DUAL_20261219.md) · llama.cpp | — | 27 | 15 | 2 | 1,048,576 native per slot, F16 KV, BF16 vision |
| [Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA](docs/profiles/HY41_GSQ_GCSA_20261229.md) · llama.cpp | — | 28 | 16 | 2 | 1,048,576 native per slot, Q4_0 KV, Q8 vision |

Use the exact model ID `hy4.1-flash-gsq-rco-q3_k_s-gcsa` for [28]. [Why llama.cpp rather than Strata?](docs/profiles/HY41_GSQ_ENGINE_20261229.md) The [Hive-supervised four-GPU Strata trial](docs/profiles/HY41_STRATA_HIVE_20261229.md) passed arithmetic and reasoning but stopped during paired vision. The revised scheduler has passed offline tests only. No LAN promotion. The [previous throughput numbers](docs/profiles/HY41_FLASH_UNBOUND_SPEED_20261228.md) are for the retired Unbound checkpoints, not GSQ. Their IQ4_NL Engram and BF16 projector have also been removed.

Swift is the installation default. **MISSING FILES** flags absent legacy assets, not a running model or an automatic download. Qwen4 uses the exact Q8_0 weights and Q8 Engram with BF16 CPU vision. Context includes input and output; four simultaneous requests were verified, not four simultaneous full context windows. Qwen4 retains 0.1.74. None of the seven Strata 0.1.89 settings met both the speed and answer requirements. See the [five follow-up tests and LAN handoff](docs/profiles/QWEN4_HERETIC_20261221_FINISH89.md), [first two settings](docs/profiles/QWEN4_HERETIC_20261221_TUNING89.md) and [direct engine comparison](docs/profiles/QWEN4_HERETIC_20261221_CUDA89.md).

## Documentation

- [HiveOS setup and safe operation](hive-llm-miner/README.md)
- [Profile details, benchmark data, and historical reports](docs/README.md)
- [Archived README journal](docs/archive/readme-history-2026-12-04.md)
