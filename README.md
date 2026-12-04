# LocalLLM

Run local language models on a HiveOS GPU worker. HostLLM brings profile selection, GPU status, web chat, and an OpenAI-compatible API into one workflow. OctaSpace renters keep priority.

[Quick start](#quick-start) · [Profiles](#profiles) · [HiveOS setup](hive-llm-miner/README.md) · [Documentation & archive](docs/README.md)

![HostLLM profile menu showing Qwen4 Heretic Q8_0 selected as option 25, with four GPU memory bars and the other serving profiles.](docs/assets/hostllm-menu.png)

*HostLLM’s read-only menu view on a prepared four-GPU worker.*

## Quick start

On a **prepared HiveOS worker**, run this as the regular operator from the repository checkout:

```bash
./HostLLM.sh
```

Choose **[25] Qwen4 Heretic Q8_0** for image input, four concurrent serving slots, and a configured **1,048,576-token** context. Then connect from your LAN:

| Client | Address |
|---|---|
| Strata Chat | `http://<worker-ip>:8080/` |
| OpenAI-compatible API | `http://<worker-ip>:8080/v1` |

No API key is required on a **trusted, firewalled LAN**. Do not expose the key-free endpoint to the internet. For initial preparation, an existing package update, or a read-only menu check, see the [HiveOS guide](hive-llm-miner/README.md).

## Profiles

| Profile | Direct | HostLLM Hive | Hive selector | Slots | Configured context |
|---|---:|---:|---:|---:|---|
| Swift 1.5 Uncensored Q8 | 1 | 12 | 1 | 2 | 262,144 native |
| SC117 IQ3_S + Q8 PLE · Strata 0.1.46 trial | 7 | 18 | 8 | 2 | 262,144 native |
| Unsloth V3.1 IQ4_XS · Strata 0.1.66 | — | 24 | 12 | 2 | 524,288 via YaRN2 |
| **Qwen4-35B-A3B Heretic Q8_0** · Strata 0.1.73 | — | **25** | **13** | **4** | **1,048,576 native** |

Swift is the installation default. Qwen4 uses the exact Q8_0 weights and Q8 Engram with BF16 CPU vision. Context includes input and output; four simultaneous requests were verified, not four simultaneous full context windows. See the [Qwen4 validation](docs/profiles/QWEN4_HERETIC_20261204_FOUR_SLOT_LAN.md) and [benchmark comparison](docs/profiles/QWEN4_HERETIC_20261204_QUICK_SLOTS.md).

## Documentation

- [HiveOS setup and safe operation](hive-llm-miner/README.md)
- [Profile details, benchmark data, and historical reports](docs/README.md)
- [Archived README journal](docs/archive/readme-history-2026-12-04.md)
