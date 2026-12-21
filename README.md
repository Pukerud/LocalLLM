# LocalLLM

Run local language models on a HiveOS GPU worker. HostLLM brings profile selection, GPU status, web chat, and an OpenAI-compatible API into one workflow. OctaSpace renters keep priority.

[Quick start](#quick-start) · [Profiles](#profiles) · [HiveOS setup](hive-llm-miner/README.md) · [Documentation & archive](docs/README.md)

![HostLLM showing Muse Glimmer 1.5 Q8_0 with two 1M slots as option 27, API activity and four GPU memory bars.](docs/assets/hostllm-menu.png)

*HostLLM’s read-only menu view on a prepared four-GPU worker.*

## Quick start

On a **prepared HiveOS worker**, run this as the regular operator from the repository checkout:

```bash
./HostLLM.sh
```

Choose **[27] Muse Glimmer 1.5 30B Uncensored** for Q8_0 with two independent native 1M slots, vision and `xhigh` reasoning, **[25] Qwen4 Heretic** for four slots, or **[26] NemoChonk** for MXFP4 and Pixtral. Each requires its own local approval. Close API clients, confirm the switch with `y`, and wait for **API READY**. **SELECTED** is only the Hive pointer; Qwen4 can take several minutes to load. Selecting the same model again checks readiness without restarting it. Then connect from your LAN:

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
| **Qwen4-35B-A3B Heretic Q8_0** · Strata 0.1.74 | — | **25** | **13** | **4** | **1,048,576 native** |
| [NemoChonk Nano 95B Heretic MXFP4](docs/profiles/NEMOCHONK_NANO95_512K_LAN_20261218.md) · llama.cpp | — | 26 | 14 | 2 | 524,288 per slot, F16 KV, MTP off |
| [Muse Glimmer 1.5 30B Uncensored Q8_0](docs/profiles/MUSE_GLIMMER_15_DUAL_20261219.md) · llama.cpp | — | 27 | 15 | 2 | 1,048,576 native per slot, F16 KV, BF16 vision |

Swift is the installation default. Qwen4 uses the exact Q8_0 weights and Q8 Engram with BF16 CPU vision. Context includes input and output; four simultaneous requests were verified, not four simultaneous full context windows. Qwen4 retains 0.1.74. None of the seven Strata 0.1.89 settings met both the speed and answer requirements. See the [five follow-up tests and LAN handoff](docs/profiles/QWEN4_HERETIC_20261221_FINISH89.md), [first two settings](docs/profiles/QWEN4_HERETIC_20261221_TUNING89.md) and [direct engine comparison](docs/profiles/QWEN4_HERETIC_20261221_CUDA89.md).

## Documentation

- [HiveOS setup and safe operation](hive-llm-miner/README.md)
- [Profile details, benchmark data, and historical reports](docs/README.md)
- [Archived README journal](docs/archive/readme-history-2026-12-04.md)
