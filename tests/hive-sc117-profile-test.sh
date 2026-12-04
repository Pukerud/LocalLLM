#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILE_DIR="$ROOT/archive/hive-bundles/iq3_s-sc117-abliterated"
PROFILE_046_DIR="$ROOT/archive/hive-bundles/iq3_s-sc117-abliterated-v0146"
MENU="$ROOT/hive-llm-miner/profile-menu.sh"
INSTALL="$ROOT/install-hive-llm-miner.sh"
EXPECTED='TRIAL CONFIG: unqualified SC117 IQ3_S; Strata=0.1.45; trusted-LAN=0.0.0.0:8080 (unauthenticated); native 262144; INT8 KV (32768 resident); stock/non-abliterated MTP head; --spec=3; CPU vision; one serving slot/group; prefill=auto; split=14,24,36; trim-stage-weights; conversation cache=8192 MiB / 4 slots; pipeline-windows=2. This is not qualification.'
EXPECTED_046='TRIAL CONFIG: unqualified SC117 IQ3_S; Strata=0.1.46; trusted-LAN=0.0.0.0:8080 (unauthenticated); native 262144; INT8 KV (32768 resident); stock/non-abliterated MTP head; --spec=3; CPU vision; one serving slot/group; prefill=auto; split=14,24,36; trim-stage-weights; conversation cache=8192 MiB / 4 slots; pipeline-windows=2; new SM86 release defaults enabled. This is not qualification.'

for file in h-manifest.conf h-config.sh h-run.sh h-stats.sh llm-hosting.conf; do
    [[ -f "$PROFILE_DIR/$file" && ! -L "$PROFILE_DIR/$file" ]]
    [[ -f "$PROFILE_046_DIR/$file" && ! -L "$PROFILE_046_DIR/$file" ]]
done
for script in "$PROFILE_DIR/h-manifest.conf" "$PROFILE_DIR/h-config.sh" "$PROFILE_DIR/h-run.sh" \
    "$PROFILE_DIR/h-stats.sh" "$PROFILE_046_DIR/h-config.sh" "$PROFILE_046_DIR/h-run.sh" \
    "$PROFILE_046_DIR/h-stats.sh" "$MENU" "$INSTALL" "$ROOT/HostLLM.sh"; do
    tr -d '\r' < "$script" | bash -n
done

grep -Fq "expected_readiness='$EXPECTED'" "$PROFILE_DIR/h-run.sh"
! grep -Fq "expected_readiness='$EXPECTED'" "$MENU"  # historical one-slot profile is no longer selectable
grep -Fq "$EXPECTED" "$ROOT/HostLLM.sh"
grep -Fq 'PROFILE=iq3_s-sc117-abliterated' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq "PROFILE='iq3_s-sc117-abliterated'" "$PROFILE_DIR/h-run.sh"
grep -Fq "RUNTIME='0.1.45'" "$PROFILE_DIR/h-run.sh"
grep -Fq "PORT='8080'" "$PROFILE_DIR/h-run.sh"
grep -Fq "STRATA_HOST='0.0.0.0'" "$PROFILE_DIR/h-run.sh"
grep -Fq "STRATA_STATE_ROOT='/home/user/.local/state/locallm-strata/sc117-iq3s-trial'" "$PROFILE_DIR/h-run.sh"
grep -Fq 'STRATA_SC117_IQ3S_TRIAL=1' "$PROFILE_DIR/h-run.sh"
grep -Fq 'PYTHONPYCACHEPREFIX=$STRATA_STATE_ROOT/pycache' "$PROFILE_DIR/h-run.sh"
grep -Fq 'SETUPTOOLS_USE_DISTUTILS=stdlib' "$PROFILE_DIR/h-run.sh"
grep -Fq -- '--check-ready --profile "$PROFILE"' "$PROFILE_DIR/h-run.sh"
grep -Fq 'actual_readiness="$(grep '\''^TRIAL CONFIG:'\'' <<< "$readiness" || true)"' "$PROFILE_DIR/h-run.sh"
grep -Fq 'if [[ "$actual_readiness" != "$expected_readiness" || "$readiness" == *'"'"'READY CONFIG:'"'"'* ]]; then' "$PROFILE_DIR/h-run.sh"
grep -Fq "\$readiness\" == *'READY CONFIG:'*" "$PROFILE_DIR/h-run.sh"
! grep -Fq -- '--qualify' "$PROFILE_DIR/h-run.sh"
! grep -Fq 'require_qualification' "$PROFILE_DIR/h-run.sh"
grep -Fq 'STRATA_HOST=$STRATA_HOST' "$PROFILE_DIR/h-run.sh"
! grep -Fq 'exec_with_stdin_api_key.py' "$PROFILE_DIR/h-run.sh"

# The safe lifecycle and fail-closed workload checks remain identity-bound.
for guard in owned_state_identity HIVE_STRATA_LAUNCH_ID active_engine check_port_free docker_workload_info nvidia-smi; do
    grep -Fq "$guard" "$PROFILE_DIR/h-run.sh"
done
grep -Fq 'current="$(owned_state_identity 2>/dev/null || true)"' "$PROFILE_DIR/h-run.sh"
grep -Fq 'if [[ -z "$current" || "$current" != "$START_STATE_IDENTITY" ]]; then' "$PROFILE_DIR/h-run.sh"
grep -Fq 'run_strata_user "$STRATA_LAUNCHER" --stop --profile "$PROFILE" --runtime "$RUNTIME"' "$PROFILE_DIR/h-run.sh"
! grep -Eq '(systemctl|service)[[:space:]].*(stop|disable)|osn\.service.*stop' "$PROFILE_DIR/h-run.sh"
grep -Fq "'STRATA_PARALLEL=1' 'STRATA_BATCH_GROUPS=1'" "$PROFILE_DIR/h-run.sh"
grep -Fq 'STRATA_HOST=$STRATA_HOST' "$PROFILE_DIR/h-run.sh"
grep -Fq 'unset STRATA_API_KEY HIVE_STRATA_API_KEY' "$PROFILE_DIR/h-run.sh"

for script in "$ROOT/hive-llm-miner/profile-menu.sh" "$INSTALL" "$ROOT/uninstall-hive-llm-miner.sh"; do
    grep -Fq 'unset STRATA_API_KEY' "$script"
done
grep -Fq 'HOST=0.0.0.0' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'PORT=8080' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'RUNTIME=0.1.45' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'VISION=cpu' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'KV=int8' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'KV_RESIDENT=32768' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'MTP_DEPTH=4' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'CONVERSATION_CACHE_MIB=8192' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'CONVERSATION_CACHE_SLOTS=4' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'PREFILL=auto' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'LAYER_SPLIT=14,24,36' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'TRIM_STAGE_WEIGHTS=1' "$PROFILE_DIR/llm-hosting.conf"
grep -Fq 'QUALIFIED=0' "$PROFILE_DIR/llm-hosting.conf"
! grep -Fq 'PIPELINE_WINDOWS=' "$PROFILE_DIR/llm-hosting.conf"
! grep -Fq '4|iq3_s-sc117-abliterated) target=' "$MENU"
! grep -Fq '5|iq3_s-sc117-abliterated-v0146) target=' "$MENU"
grep -Fq 'check_selected_profile_ready "$target"' "$MENU"
grep -Fq 'S.preflight_profile(sys.argv[1])' "$MENU"
grep -Fq 'iq3_s-sc117-abliterated-ple-q8-2slot-v0146' "$INSTALL"
grep -Fq 'initial_profile=swift15u-q8' "$INSTALL"
grep -Fq 'retired/unknown current pointer; no automatic migration' "$INSTALL"
grep -Fq 'ln -s "profiles/$initial_profile"' "$INSTALL"
! grep -Eq 'miner[[:space:]]+(start|stop)' "$PROFILE_DIR/h-run.sh" "$MENU" "$INSTALL"

# Qualification remains impossible without the reviewed/trusted runner and pin policy; every SC117 start stays trial-only.
grep -Fq "SC117 is unqualified: only its explicit trusted-LAN .45 or .46 trial is allowed; .39 hosting is retired" "$ROOT/localllm/strata/strata_launcher.py"
grep -Fq 'SC117 trial binding is fixed to trusted-LAN' "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
grep -Fq 'SC117 remains unqualified; normal/qualified hosting is disabled' "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
grep -Fq "mtp_note = 'SC117 strata/rt; stock/non-abliterated head'" "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
grep -Fq "'mtp_acceptance'," "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
grep -Fq "mtp.get('head_variant') != assets.MTP_SOURCE_VARIANT" "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
grep -Fq "TRUSTED_QUALIFICATION_PATH = Path('/var/lib/localllm-strata/qualifications/sc117-iq3s.json')" "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
grep -Fq 'TRUSTED_QUALIFICATION_RUNNER_SHA256 = None' "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
! grep -Fq 'def save_qualification(' "$ROOT/localllm/models/sc117/iq3_s_sc117_abliterated_profile.py"
grep -Fq 'def build_native_pack(root' "$ROOT/localllm/models/sc117/prepare_iq3_s_sc117_abliterated.py"
grep -Fq "parser.add_argument('--build-pack'" "$ROOT/localllm/models/sc117/prepare_iq3_s_sc117_abliterated.py"
! grep -Fq "parser.add_argument('--record-pack'" "$ROOT/localllm/models/sc117/prepare_iq3_s_sc117_abliterated.py"

[[ "$(grep '^TRIAL CONFIG:' <<< "$EXPECTED")" == "$EXPECTED" ]]
[[ "$(grep '^TRIAL CONFIG:' <<< "prefix $EXPECTED")" != "$EXPECTED" ]]
[[ "$(grep '^TRIAL CONFIG:' <<< "$EXPECTED extra")" != "$EXPECTED" ]]
[[ "$(printf '%s\n%s\n' "$EXPECTED" "$EXPECTED" | grep '^TRIAL CONFIG:')" != "$EXPECTED" ]]
! grep -Fq 'mv -Tf -- "$tmp_current" "$CUSTOM_DIR/current"' "$INSTALL"

grep -Fq "RUNTIME='0.1.46'" "$PROFILE_046_DIR/h-run.sh"
grep -Fq "PROFILE='iq3_s-sc117-abliterated'" "$PROFILE_046_DIR/h-run.sh"
grep -Fq "expected_readiness='$EXPECTED_046'" "$PROFILE_046_DIR/h-run.sh"
grep -Fq 'new SM86 release defaults enabled' "$PROFILE_046_DIR/h-run.sh"
grep -Fq 'RUNTIME=0.1.46' "$PROFILE_046_DIR/llm-hosting.conf"
grep -Fq 'PIPELINE_WINDOWS=2' "$PROFILE_046_DIR/llm-hosting.conf"
grep -Fq 'QUALIFIED=0' "$PROFILE_046_DIR/llm-hosting.conf"
! grep -Fq "0.1.46) printf 'iq3_s-sc117-abliterated-v0146'" "$INSTALL"
echo 'Historical SC117 .45/.46 CPU-vision/ownership evidence retained; retired selectors blocked; separate .46 two-slot preset only: PASS'
