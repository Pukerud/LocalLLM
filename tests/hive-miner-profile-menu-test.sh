#!/usr/bin/env bash
# CPU/static package and selector contracts; never touch the live package or GPU lifecycle.
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
MENU="$ROOT/hive-llm-miner/profile-menu.sh"
HOST="$ROOT/HostLLM.sh"
INSTALL="$ROOT/install-hive-llm-miner.sh"
scratch="$(mktemp -d)";trap 'rm -rf -- "$scratch"' EXIT
for script in "$HOST" "$MENU" "$INSTALL" "$ROOT/uninstall-hive-llm-miner.sh";do bash -n "$script";done
PYTHONDONTWRITEBYTECODE=1 python3 "$ROOT/tests/menu_render_fixture.py" > "$scratch/rendered-menu"
for expected in 'HIVE MODELS' '[9] Stop owned' '[12] Swift 1.5 Uncensored' '[18] SC117 Q8 PLE' '[24] Unsloth' '[25] Qwen4' '[26] NemoChonk' '[27] Muse Glimmer' '[28] Hy4.1-Flash 220B GSQ-RCO' 'LOCKED';do grep -Fq "$expected" "$scratch/rendered-menu";done
if grep -Eq 'LOCAL HOSTING|\[([1-8]|1[3-7]|19|2[0-3])\]' "$scratch/rendered-menu"; then
    echo 'Retired HostLLM entry still visible' >&2; exit 1
fi
# These IDs belong to the separate, next-start Hive selector.
grep -Fq '1|swift15u-q8)' "$MENU"
grep -Fq '8|iq3_s-sc117-abliterated-ple-q8-2slot-v0146)' "$MENU"
! grep -Fq 'TensorSharp' "$HOST"
grep -Fq 'sc117_two_slot_command --stop' "$HOST"
! grep -Fq 'heretic_profile_command --stop' "$HOST"
! grep -Fq 'sc117_trial_command --stop' "$HOST"
grep -Fq '12) set_next_hive_profile swift15u-q8' "$HOST"
grep -Fq '18) set_next_hive_profile iq3_s-sc117-abliterated-ple-q8-2slot-v0146' "$HOST"
grep -Fq 'initial_profile=swift15u-q8' "$INSTALL"
grep -Fq -- '--publish-retained-profiles' "$INSTALL"
grep -Fq -- '--add-ple-q8-profiles' "$INSTALL"
grep -Fq '15|muse-glimmer-1.5-30b-uncensored)' "$MENU"
grep -Fq '16|hy4.1-flash-gsq-rco-q3_k_s-gcsa)' "$MENU"
grep -Fq '28) set_next_hive_profile hy4.1-flash-gsq-rco-q3_k_s-gcsa' "$HOST"
! grep -Fq 'hy4.1-flash-unbound-q8_0' "$HOST" "$MENU" || exit 1
grep -Fq -- '--stop-owned-hy41' "$HOST"
for profile in swift15u-q8 iq3_s-sc117-abliterated-ple-q8-2slot-v0146 nemochonk-nano-95b-heretic-mxfp4 muse-glimmer-1.5-30b-uncensored hy4.1-flash-gsq-rco-q3_k_s-gcsa;do
 for file in h-manifest.conf h-config.sh h-run.sh h-stats.sh llm-hosting.conf;do [[ -f "$ROOT/hive-llm-miner/profiles/$profile/$file" && ! -L "$ROOT/hive-llm-miner/profiles/$profile/$file" ]];done
done
python3 - "$MENU" > "$scratch/labels.sh" <<'PY'
from pathlib import Path
import sys
text=Path(sys.argv[1]).read_text();start=text.index('profile_label() {');end=text.index('\n}\n',start)+3
print(text[start:end])
PY
source "$scratch/labels.sh"
profile_label swift15u-q8 | grep -Fq 'DEFAULT'
llama_permission() { return 1; }
if profile_label hy4.1-flash-unbound-iq2_m; then exit 1; fi
profile_label hy4.1-flash-gsq-rco-q3_k_s-gcsa | grep -Fq 'LOCKED'
llama_permission() { [[ $1 == hy4.1-flash-gsq-rco-q3_k_s-gcsa && $2 == normal-hive ]]; }
profile_label hy4.1-flash-gsq-rco-q3_k_s-gcsa | grep -Fq '220B GSQ-RCO Q3_K_S + GCSA - 2x1M / vision / AUTHORIZED'
profile_label iq3_s-sc117-abliterated-ple-q8-2slot-v0146 | grep -Fq 'unqualified'
for retired in unsloth-v31-iq4xs-q8-cvec-2slot-v0146 unsloth-v31-iq4xs-q8-cvec-2slot-v0159 unsloth-v31-iq4xs-q8-cvec-2slot-v0159-tuned hauhau-q8-fastmtp-q4kv-xhigh swift15-heretic-re iq3_s-sc117-abliterated iq3_s-sc117-abliterated-v0146 swift15-heretic-re-ple-q8 iq3_s-sc117-abliterated-ple-q8-v0146 orca-q4_k_s deepseek41-abiray-iq2_xxs swift15u-q8-tensorsharp;do
 if profile_label "$retired";then echo 'Retired/failed profile selectable' >&2;exit 1;fi
done
for needle in secure_root_dir assert_secure_layout assert_idle 'check_selected_profile_ready "$target"' 'mv -Tf -- "$temporary" "$CURRENT_LINK"' 'PORTS=(8080 18080)' 'docker ps' 'nvidia-smi' 'hosting_lifecycle.py" lease-path' 'flock -n 9' 'S.preflight_profile(sys.argv[1])';do grep -Fq "$needle" "$MENU";done
ready="$(grep -nF 'check_selected_profile_ready "$target"' "$MENU" | cut -d: -f1)"
swap="$(grep -nF 'mv -Tf -- "$temporary" "$CURRENT_LINK"' "$MENU" | cut -d: -f1)"
[[ "$ready" -lt "$swap" ]]
for script in "$INSTALL" "$ROOT/uninstall-hive-llm-miner.sh";do grep -Fq "PROFILE_LOCK_FILE='/run/llm-hosting-profile-menu.lock'" "$script";grep -Fq 'flock -n 9' "$script";done
wrapper="$ROOT/hive-llm-miner/profiles/iq3_s-sc117-abliterated-ple-q8-2slot-v0146/h-run.sh"
bash -n "$wrapper"
for needle in owned_state_identity START_STATE_IDENTITY STRATA_LAUNCH_TOKEN HIVE_STRATA_LAUNCH_ID request_hive_stop docker_workload_info check_port_free runuser STOPPER_ARMED 'sc117_q8_two_slot' '--parallel 2 --batch-groups 2';do grep -Fq -- "$needle" "$wrapper";done
for script in "$HOST" "$MENU" "$INSTALL" "$wrapper";do ! grep -Eq '^[[:space:]]*(pkill|killall|nvidia-smi[[:space:]]+--gpu-reset|reboot|shutdown|systemctl[[:space:]]+stop)' "$script";done
grep -Fq 'lines != [sc117_two.READY]' "$ROOT/localllm/hive/hive_profile_switch.py"
grep -Fq 'Keeping OctaSpace admission running' "$ROOT/localllm/hive/hive_profile_switch.py"
grep -Fq "lease.get('hardware_recovery_required')" "$ROOT/localllm/core/hosting_lifecycle.py"
for helper in tensorsharp_runtime.py prepare_tensorsharp.py build_tensorsharp.sh tensorsharp_bootstrap_cuda.py tensorsharp_bootstrap_sdk.py;do [[ ! -e "$ROOT/$helper" ]];done
grep -Fq 'TensorSharp.Server.Host' "$ROOT/localllm/core/engine_safety.py"
echo 'Retained-only menus, retired TensorSharp software/entries absent, exact two-slot delegated readiness, secure idle-only atomic selection and renter-first/fault-hold guards: PASS'
