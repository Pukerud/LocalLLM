#!/usr/bin/env bash
# Retained next-start profiles only. No process, Docker, service or credential changes.
set -Eeuo pipefail
unset STRATA_API_KEY BASH_ENV ENV CDPATH PYTHONPATH PYTHONHOME LD_PRELOAD LD_LIBRARY_PATH || true
export PATH='/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
CUSTOM_DIR='/hive/miners/custom/llm-hosting'
PROFILE_ROOT="$CUSTOM_DIR/profiles"
CURRENT_LINK="$CUSTOM_DIR/current"
LOCK_FILE='/run/llm-hosting-profile-menu.lock'
LLM_ROOT='/home/user/LocalLLM'
PORTS=(8080 18080)
ajax=ajax-9b-q8-odysseus
ajax_control() {
    /usr/bin/env -i HOME=/home/user PATH=/usr/sbin:/usr/bin:/sbin:/bin /usr/bin/python3.10 -ISB \
        -X pycache_prefix=/dev/null /opt/hostllm-ajax1/scripts/ajax.py "$@"
}
PROFILES=(swift15u-q8 iq3_s-sc117-abliterated-ple-q8-2slot-v0146 unsloth-v31-iq4xs-q8-cvec-2slot-v0166 qwen4-35b-a3b-heretic-q8 nemochonk-nano-95b-heretic-mxfp4 muse-glimmer-1.5-30b-uncensored hy4.1-flash-gsq-rco-q3_k_s-gcsa)
say() { printf '[llm-hosting-profile] %s\n' "$*"; }
fail() { say "ERROR: $*" >&2; exit 1; }
secure_root_dir() {
    local path="$1" owner mode
    [[ -d "$path" && ! -L "$path" ]] || return 1
    owner="$(stat -c '%u' -- "$path")"; mode="$(stat -c '%a' -- "$path")"
    [[ "$mode" =~ ^[0-7]{3,4}$ ]] || return 1
    if [[ "$path" == /hive && "$owner" != 0 ]]; then
        [[ "$owner" == "$(id -u user)" && "$mode" == 755 ]] || return 1
    else [[ "$owner" == 0 ]] || return 1; fi
    (( (8#$mode & 0022) == 0 ))
}
assert_secure_layout() {
    local path
    for path in /hive /hive/miners /hive/miners/custom "$CUSTOM_DIR" "$PROFILE_ROOT"; do
        secure_root_dir "$path" || fail "unsafe directory or writable parent: $path"
    done
}
profile_label() {
    case "$1" in
        swift15u-q8) printf '%s' 'Swift 1.5 Uncensored Q8 - DEFAULT' ;;
        ajax-9b-q8-odysseus)
            if ajax_control check >/dev/null 2>&1; then
                printf '%s' 'Ajax 9B Q8 + Odysseus / 1x256K / AUTHORIZED'
            else
                printf '%s' 'Ajax 9B Q8 + Odysseus / LOCKED'
            fi ;;
        iq3_s-sc117-abliterated-ple-q8-2slot-v0146) printf '%s' 'SC117 Q8 PLE - Strata .46 / unqualified' ;;
        qwen4-35b-a3b-heretic-q8)
            if /usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 \
              /usr/bin/python3 -c 'import sys;sys.path.insert(0,"/home/user/LocalLLM");import qwen4_heretic_profile as C;raise SystemExit(C.authorize_activation()["phase"] != "normal-hive")' >/dev/null 2>&1; then
                printf '%s' 'Qwen4 Heretic Q8_0 - native 1M / BF16 CPU vision / VERIFIED'
            else
                printf '%s' 'Qwen4 Heretic Q8_0 - native 1M / BF16 CPU vision / LOCKED'
            fi ;;
        unsloth-v31-iq4xs-q8-cvec-2slot-v0166)
            if /usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 \
              /usr/bin/python3 -c 'import sys;sys.path.insert(0,"/home/user/LocalLLM");import unsloth_v31_v0166_profile as C;C.authorize_activation()' >/dev/null 2>&1; then
                printf '%s' 'Unsloth V3.1 IQ4_XS - .66 / 512K YaRN2 / UI64K / TRIAL AUTHORIZED'
            else
                printf '%s' 'Unsloth V3.1 IQ4_XS - .66 / 512K YaRN2 / UI64K / LOCKED'
            fi ;;
        hy4.1-flash-gsq-rco-q3_k_s-gcsa)
            if llama_permission "$1" normal-hive >/dev/null 2>&1; then
                printf '%s' 'Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA - 2x1M / vision / AUTHORIZED'
            else
                printf '%s' 'Hy4.1-Flash 220B GSQ-RCO Q3_K_S + GCSA - LOCKED'
            fi ;;
        muse-glimmer-1.5-30b-uncensored)
            if llama_permission "$1" normal-hive >/dev/null 2>&1; then
                printf '%s' 'Muse Glimmer 1.5 30B Uncensored - 2x1M / vision / xhigh / AUTHORIZED'
            else
                printf '%s' 'Muse Glimmer 1.5 30B Uncensored - LOCKED'
            fi ;;
        nemochonk-nano-95b-heretic-mxfp4)
            if llama_permission "$1" normal-hive >/dev/null 2>&1; then
                printf '%s' 'NemoChonk Nano Heretic MXFP4 - llama.cpp / Pixtral / AUTHORIZED'
            else
                printf '%s' 'NemoChonk Nano Heretic MXFP4 - llama.cpp / Pixtral / LOCKED'
            fi ;;
        *) return 1 ;;
    esac
}
llama_permission() {
    /usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 \
      /usr/bin/python3 -c 'import sys;sys.path.insert(0,"/home/user/LocalLLM");from localllm.hive.hive_profile_switch import LLAMA_PROFILES;g=LLAMA_PROFILES[sys.argv[1]].authorize_activation();raise SystemExit(bool(sys.argv[2]) and g["phase"]!=sys.argv[2])' "$1" "${2:-}"
}
read_current_profile() {
    local target
    [[ -L "$CURRENT_LINK" ]] || return 1
    target="$(readlink -- "$CURRENT_LINK")"
    case "$target" in
        profiles/swift15u-q8|profiles/iq3_s-sc117-abliterated-ple-q8-2slot-v0146|profiles/unsloth-v31-iq4xs-q8-cvec-2slot-v0146|profiles/unsloth-v31-iq4xs-q8-cvec-2slot-v0159|profiles/unsloth-v31-iq4xs-q8-cvec-2slot-v0159-tuned|profiles/unsloth-v31-iq4xs-q8-cvec-2slot-v0166|profiles/qwen4-35b-a3b-heretic-q8|profiles/nemochonk-nano-95b-heretic-mxfp4|profiles/muse-glimmer-1.5-30b-uncensored|profiles/hy4.1-flash-gsq-rco-q3_k_s-gcsa) printf '%s' "${target#profiles/}" ;;
        profiles/ajax-9b-q8-odysseus) printf '%s' "$ajax" ;;
        # Recognize an existing retired pointer only to allow a guarded migration away from it.
        profiles/hy4.1-flash-unbound-iq2_m) printf '%s' "${target#profiles/}" ;;
        *) return 1 ;;
    esac
}
check_profile_files() {
    local profile="$1" file owner mode
    secure_root_dir "$PROFILE_ROOT/$profile" || return 1
    for file in h-manifest.conf h-config.sh h-run.sh h-stats.sh llm-hosting.conf; do
        [[ -f "$PROFILE_ROOT/$profile/$file" && ! -L "$PROFILE_ROOT/$profile/$file" ]] || return 1
        owner="$(stat -c '%u' "$PROFILE_ROOT/$profile/$file")"; mode="$(stat -c '%a' "$PROFILE_ROOT/$profile/$file")"
        [[ "$owner" == 0 ]] && (( (8#$mode & 0022) == 0 )) || return 1
    done
}
validate_profile_layout() {
    local file
    read_current_profile >/dev/null || fail 'unrecognized/retired current pointer; no files changed'
    for file in h-manifest.conf h-config.sh h-run.sh h-stats.sh llm-hosting.conf; do
        [[ -L "$CUSTOM_DIR/$file" && "$(readlink -- "$CUSTOM_DIR/$file")" == "current/$file" ]] || fail "unexpected stable entrypoint: $file"
    done
}
show_profiles() {
    printf 'Current profile: %s\n' "$(read_current_profile)"
    printf '  [1] %s\n' "$(profile_label swift15u-q8)"
    printf '  [8] %s\n' "$(profile_label iq3_s-sc117-abliterated-ple-q8-2slot-v0146)"
    printf ' [12] %s\n' "$(profile_label unsloth-v31-iq4xs-q8-cvec-2slot-v0166)"
    printf ' [13] %s\n' "$(profile_label qwen4-35b-a3b-heretic-q8)"
    printf ' [14] %s\n' "$(profile_label nemochonk-nano-95b-heretic-mxfp4)"
    printf ' [15] %s\n' "$(profile_label muse-glimmer-1.5-30b-uncensored)"
    printf ' [16] %s\n' "$(profile_label hy4.1-flash-gsq-rco-q3_k_s-gcsa)"
    printf ' [17] %s\n' "$(profile_label "$ajax")"
}
check_selected_profile_ready() {
    local effective="$1"
    /usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/sbin:/usr/bin:/sbin:/bin \
      PYTHONDONTWRITEBYTECODE=1 QWEN38_OWNER_USER=user HOSTLLM_STATE_ROOT=/home/user/.local/state/hostllm \
      /usr/bin/python3 -c 'import sys;sys.path.insert(0,"/home/user/LocalLLM");import hive_profile_switch as S;S.preflight_profile(sys.argv[1])' "$effective" || fail 'exact selected-profile readiness failed; pointer unchanged'
}
assert_idle() {
    local listeners containers gpu_apps port lease_path
    command -v pgrep >/dev/null || fail 'cannot inspect launchers'
    if pgrep -f 'strata_launcher[.]py|tensorsharp_launcher[.]py|TensorSharp[.]Server[.]Host|serve[.]server|llama_cpp[.]server|v1qwen38[.]sh|llama-server|/engine/strata[[:space:]]|/strata-vision[[:space:]]|/hive/miners/custom/llm-hosting/h-run[.]sh' >/dev/null 2>&1; then
        fail 'an LLM launcher/server is present; profile change refused'
    fi
    for port in "${PORTS[@]}"; do
        listeners="$(ss -Hltpn "( sport = :${port} )" 2>/dev/null)" || fail 'cannot inspect API port'
        [[ -z "$listeners" ]] || fail "API port $port is occupied"
    done
    containers="$(docker ps --format '{{.ID}}' 2>/dev/null)" || fail 'Docker state unavailable'
    [[ -z "$containers" ]] || fail 'Docker/rental work present; profile unchanged'
    gpu_apps="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null)" || fail 'GPU state unavailable'
    ! grep -qvE '^[[:space:]]*(None)?[[:space:]]*$' <<< "$gpu_apps" || fail 'GPU work present; profile unchanged'
    lease_path="$(python3 "$LLM_ROOT/hosting_lifecycle.py" lease-path 2>/dev/null)" || fail 'cannot resolve pause lease'
    [[ ! -e "$lease_path" ]] || fail 'hosting lease exists; profile unchanged'
}
usage() {
    printf '%s\n' 'Usage: profile-menu.sh [--list | --profile NAME | --help]' \
      'Selects only the next-start pointer for retained models; never starts/stops a miner, rental or service.'
}
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then usage; exit 0; fi
[[ "$EUID" == 0 ]] || fail 'run as root'
assert_secure_layout
for profile in "${PROFILES[@]}"; do check_profile_files "$profile" || fail "incomplete/unsafe profile: $profile"; done
validate_profile_layout
case "${1:-}" in
    --list) show_profiles; exit 0 ;;
    --profile) [[ "$#" == 2 ]] || fail '--profile requires one name'; target="$2"; profile_label "$target" >/dev/null || fail 'unknown or retired profile' ;;
    '')
        show_profiles; printf '  [q] Quit\n'
        read -r -p 'Select next Hive profile: ' choice || exit 0
        case "${choice//[[:space:]]/}" in
            1|swift15u-q8) target=swift15u-q8 ;;
            8|iq3_s-sc117-abliterated-ple-q8-2slot-v0146) target=iq3_s-sc117-abliterated-ple-q8-2slot-v0146 ;;
            12|unsloth-v31-iq4xs-q8-cvec-2slot-v0166) target=unsloth-v31-iq4xs-q8-cvec-2slot-v0166 ;;
            13|qwen4-35b-a3b-heretic-q8) target=qwen4-35b-a3b-heretic-q8 ;;
            14|nemochonk-nano-95b-heretic-mxfp4) target=nemochonk-nano-95b-heretic-mxfp4 ;;
            15|muse-glimmer-1.5-30b-uncensored) target=muse-glimmer-1.5-30b-uncensored ;;
            16|hy4.1-flash-gsq-rco-q3_k_s-gcsa) target=hy4.1-flash-gsq-rco-q3_k_s-gcsa ;;
            17|ajax-9b-q8-odysseus) target=$ajax ;;
            q|Q|'') exit 0 ;;
            *) fail 'invalid/retired selection; no files changed' ;;
        esac ;;
    *) fail 'unknown option' ;;
esac
for marker in /run/hostllm-ajax.pending /run/hostllm-ajax.commission; do
    if [[ -L $marker || -e $marker ]]; then fail 'unresolved Ajax transaction'; fi
done
current=$(read_current_profile)
if [[ $target == "$ajax" || $current == "$ajax" ]]; then
    ajax_control select "$current" "$target"
    exit $?
fi
if [[ "$target" == qwen4-35b-a3b-heretic-q8 ]]; then
    /usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 \
      /usr/bin/python3 -c 'import sys;sys.path.insert(0,"/home/user/LocalLLM");import qwen4_heretic_profile as C;C.authorize_activation()' || fail 'Qwen4 locked; no pointer/marker/process/service action'
fi
if [[ "$target" == unsloth-v31-iq4xs-q8-cvec-2slot-v0166 ]]; then
    /usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/bin:/bin PYTHONDONTWRITEBYTECODE=1 \
      /usr/bin/python3 -c 'import sys;sys.path.insert(0,"/home/user/LocalLLM");import unsloth_v31_v0166_profile as C;C.authorize_activation()' || fail '.66 locked; no pointer/marker/process/service action'
fi
case "$target" in
    nemochonk-nano-95b-heretic-mxfp4|muse-glimmer-1.5-30b-uncensored|hy4.1-flash-gsq-rco-q3_k_s-gcsa)
        llama_permission "$target" || fail "$target locked; no pointer/marker/process/service action" ;;
esac
[[ -d /run && ! -L /run && "$(stat -c '%u' /run)" == 0 ]] || fail 'unsafe /run'
[[ ! -L "$LOCK_FILE" ]] || fail 'symlinked profile lock'
if [[ -e "$LOCK_FILE" ]]; then
    [[ -f "$LOCK_FILE" && "$(stat -c '%u' "$LOCK_FILE")" == 0 && "$(stat -c '%a' "$LOCK_FILE")" == 600 ]] || fail 'unsafe profile lock'
fi
umask 077; exec 9>"$LOCK_FILE"; flock -n 9 || fail 'another selector/installer is active'
assert_idle
current="$(read_current_profile)" || fail 'current pointer changed'
check_profile_files "$target" || fail 'unsafe target files'
check_selected_profile_ready "$target"
[[ "$current" != "$target" ]] || { say "$target is already selected; no files changed"; exit 0; }
assert_idle; assert_secure_layout; validate_profile_layout
[[ "$(read_current_profile)" == "$current" ]] || fail 'concurrent selection; no change made'
check_profile_files "$target" || fail 'target changed'
temporary="$CUSTOM_DIR/.current.$$.$RANDOM"
trap 'rm -f -- "$temporary"' EXIT
ln -s -- "profiles/$target" "$temporary"
mv -Tf -- "$temporary" "$CURRENT_LINK"
sync
say "Selected $target for the next normal Hive start. No process/service/renter was touched."
