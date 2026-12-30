#!/usr/bin/env bash
set -Eeuo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
scratch="$(mktemp -d)"
trap 'rm -rf "$scratch"' EXIT
export QWEN38_DATA_ROOT="$scratch/data" QWEN38_STATE_ROOT="$scratch/state"
source <(head -n -1 "$root/v1qwen38.sh" | tr -d '\r')
GPU_COUNT=4
GPU_INDICES=(0 1 2 3)
GPU_NAMES=('NVIDIA GeForce RTX 3090' 'NVIDIA GeForce RTX 3090' 'NVIDIA GeForce RTX 3090' 'NVIDIA GeForce RTX 3090')
GPU_MEMORY_MIB=(24576 24576 24576 24576)
GPU_DEVICE_LIST=CUDA0,CUDA1,CUDA2,CUDA3
GPU_TENSOR_SPLIT=1,1,1,1
# Direct Qwen startup holds the HostLLM shared lock until it records its live identity.
HOSTLLM_STATE_ROOT="$scratch/direct-host-state"
export HOSTLLM_STATE_ROOT
acquire_hostllm_launch_reservation
python3 - <<'PY'
import fcntl, os
fd = os.open(os.path.join(os.environ['HOSTLLM_STATE_ROOT'], 'lifecycle.lock'), os.O_RDONLY)
try:
 try:
  fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
 except BlockingIOError:
  pass
 else:
  raise SystemExit('direct Qwen startup did not hold the lifecycle reservation')
finally:
 os.close(fd)
PY
release_hostllm_launch_reservation
# Qwen rejects inherited descriptors outside lifecycle.lock and refuses an FD/lease mismatch.
mkdir -p "$scratch/inherited-host-state" "$scratch/wrong-host-state"
: > "$scratch/inherited-host-state/lifecycle.lock"
: > "$scratch/wrong-host-state/lifecycle.lock"
exec {test_lock_fd}<"$scratch/wrong-host-state/lifecycle.lock"
HOSTLLM_STATE_ROOT="$scratch/inherited-host-state"
HOSTLLM_LAUNCH_LOCK_FD="$test_lock_fd"
HOSTLLM_LAUNCH_LEASE_ID="$(printf 'a%.0s' {1..64})"
if acquire_hostllm_launch_reservation; then exit 1; fi
exec {test_lock_fd}<&-
exec {test_lock_fd}<"$scratch/inherited-host-state/lifecycle.lock"
HOSTLLM_LAUNCH_LOCK_FD="$test_lock_fd"
unset HOSTLLM_LAUNCH_LEASE_ID
if acquire_hostllm_launch_reservation; then exit 1; fi
HOSTLLM_LAUNCH_LEASE_ID="$(printf 'a%.0s' {1..64})"
flock -x "$test_lock_fd"
acquire_hostllm_launch_reservation
release_hostllm_launch_reservation
python3 - "$scratch/inherited-host-state/lifecycle.lock" <<'PY'
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
try:
 fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
finally:
 os.close(fd)
PY
unset HOSTLLM_LAUNCH_LOCK_FD HOSTLLM_LAUNCH_LEASE_ID
exec {test_lock_fd}<&-
# Even if an archived comparison is downloaded later, it is not reintroduced into the curated menu.
for PROFILE in swift15u-q8 turbo-q8-mtp swift15-q8 swift15u-bf16; do
    configure_profile
    mkdir -p "$(dirname "$MODEL_PATH")" "$(dirname "$MMPROJ_PATH")"
    touch "$MODEL_PATH" "$MMPROJ_PATH"
    if [[ -n "$DRAFT_PATH" ]]; then touch "$DRAFT_PATH"; fi
done
choose_profile <<< 1 > "$scratch/menu"
[[ "$PROFILE" == swift15u-q8 ]]
configure_profile; make_server_args
args=" ${SERVER_ARGS[*]} "
[[ "$args" == *' --ctx-size 524288 '* && "$args" == *' --parallel 2 '* ]]
[[ "$args" == *' --reasoning-effort xhigh '* && "$args" == *' --cache-type-k q8_0 '* ]]
[[ "$args" == *' --spec-draft-n-max 3 '* && "$args" == *' --mmproj '* ]]
[[ "$(grep -c '^  \[[12]\]' "$scratch/menu")" == 1 ]]
! grep -qE 'Hauhau|TURBO|UkisAI|Uncensored BF16|\[3\] Swift|GSQ-RCO' "$scratch/menu"
grep -Fq 'HostLLM [18]' "$scratch/menu"
(choose_profile <<< 2 > "$scratch/invalid-menu")
grep -q 'Cancelled.' "$scratch/invalid-menu"
source "$root/HostLLM.sh"
# Pure UI has dedicated fixture tests; lifecycle tests must never query live display state.
show_menu() { :; }
exit_lease_trace="$scratch/exit-lease.trace"
(
  detect_engine() { echo none; }
  hosting() { printf '%s\n' "$*" >> "$exit_lease_trace"; }
  HOSTLLM_ACTIVE_LEASE_ID=''
  main < <(printf '11\n') > /dev/null
)
[[ ! -s "$exit_lease_trace" ]]  # An unrelated menu exit cannot release another operation's lease.
(
  detect_engine() { echo none; }
  hosting() { echo 'unexpected-quit-lease' >> "$exit_lease_trace"; }
  run_selected() { echo 'unexpected-quit-start' >> "$exit_lease_trace"; }
  main < <(printf 'q\n') > /dev/null
)
[[ ! -s "$exit_lease_trace" ]]  # q exits without touching a session.
(
  HOSTLLM_ACTIVE_LEASE_ID="$(printf 'c%.0s' {1..64})"
  hosting() { printf '%s\n' "$*" >> "$exit_lease_trace"; }
  release_menu_lease_on_exit
  [[ -z "$HOSTLLM_ACTIVE_LEASE_ID" ]]
)
grep -qx "release --lease-id $(printf 'c%.0s' {1..64})" "$exit_lease_trace"
[[ "$(declare -f stop_owned_engines)" != *pkill* ]]
[[ "$(declare -f run_selected)" == *'hosting begin'* ]]
[[ "$(declare -f run_selected)" == *'release_owned_lease'* ]]
# An active engine is accepted only if the root lifecycle proves it is Hive-managed Qwen; no lease is borrowed.
parity_trace="$scratch/parity.trace"
(
  detect_engine() { echo unmanaged; }
  hosting() {
    echo "$*" >> "$parity_trace"
    [[ "$1" != managed-qwen ]]
  }
  if run_q4ks_parity; then exit 1; fi
)
grep -qx managed-qwen "$parity_trace"
[[ "$(wc -l < "$parity_trace")" -eq 1 ]]
: > "$parity_trace"
# A pre-existing pause lease is never borrowed/released by the parity helper.
(
  detect_engine() { echo none; }
  hosting() { [[ "$1" == status ]] && echo 'paused for hosting'; echo "$*" >> "$parity_trace"; }
  if run_q4ks_parity; then exit 1; fi
)
grep -qx status "$parity_trace"
[[ "$(wc -l < "$parity_trace")" -eq 1 ]]
# The guarded route binds the one-time lease token and selected port, and runs parity unprivileged.
if [[ "$EUID" -ne 0 ]]; then
  setup_cli="$scratch/setup-cli"
  mkdir -p "$setup_cli"
  printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "%s"\n' "$parity_trace" > "$setup_cli/v1strata.sh"
  chmod +x "$setup_cli/v1strata.sh"
  (
    SCRIPT_DIR="$setup_cli" STRATA_PORT=18880
    detect_engine() { echo none; }
    hosting() {
      [[ "$1" != status ]] || { echo 'not paused by HostLLM'; return 0; }
      printf '%s\n' "$*" >> "$parity_trace"
    }
    run_q4ks141_prepare
    [[ -z "$Q4_SETUP_LEASE_ID" ]]
  )
  grep -Eq '^begin --require-new-lease --lease-id [a-f0-9]{64} --port 18880$' "$parity_trace"
  grep -qx -- '--prepare-orca-q4ks-141' "$parity_trace"
  grep -Eq '^release --lease-id [a-f0-9]{64}$' "$parity_trace"
  : > "$parity_trace"
  (
    detect_engine() { echo strata; }
    hosting() { printf '%s\n' "$*" >> "$parity_trace"; }
    if run_q4ks141_prepare; then exit 1; fi
  )
  [[ ! -s "$parity_trace" ]]
  parity_cli="$scratch/parity-cli"
  mkdir -p "$parity_cli"
  printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "%s"\n' "$parity_trace" > "$parity_cli/v1strata.sh"
  chmod +x "$parity_cli/v1strata.sh"
  (
    SCRIPT_DIR="$parity_cli" STRATA_PORT=18199
    detect_engine() { echo none; }
    hosting() {
      printf '%s\n' "$*" >> "$parity_trace"
      [[ "$1" != status ]] || echo 'not paused by HostLLM'
    }
    run_q4ks_parity
    [[ -z "$Q4_PARITY_LEASE_ID" ]]
  )
  grep -Eq '^begin --require-new-lease --lease-id [a-f0-9]{64} --port 18199$' "$parity_trace"
  grep -Eq '^--verify-orca-q4ks-parity --lease-id [a-f0-9]{64} --port 18199$' "$parity_trace"
  grep -Eq '^release --lease-id [a-f0-9]{64}$' "$parity_trace"
  : > "$parity_trace"
  (
    SCRIPT_DIR="$parity_cli" STRATA_PORT=18200
    detect_engine() { echo none; }
    hosting() {
      printf '%s\n' "$*" >> "$parity_trace"
      [[ "$1" != status ]] || echo 'not paused by HostLLM'
    }
    run_q4ks141_parity
    [[ -z "$Q4_PARITY_LEASE_ID" ]]
  )
  grep -Eq '^begin --require-new-lease --lease-id [a-f0-9]{64} --port 18200$' "$parity_trace"
  grep -Eq '^--verify-orca-q4ks-141-parity --lease-id [a-f0-9]{64} --port 18200$' "$parity_trace"
  grep -Eq '^release --lease-id [a-f0-9]{64}$' "$parity_trace"
fi
PYTHONDONTWRITEBYTECODE=1 python3 "$root/tests/menu_render_fixture.py" > "$scratch/rendered-menu"
grep -Fq '[12] Swift 1.5 Uncensored Q8' "$scratch/rendered-menu"
grep -Fq '[18] SC117 Q8 PLE' "$scratch/rendered-menu"
! grep -q 'TensorSharp' "$root/HostLLM.sh"
grep -q 'SC117.*0.0.0.0:8080' "$root/HostLLM.sh"
grep -q 'pipeline-windows=2' "$root/HostLLM.sh"
grep -q -- '--prepare-q4ks141' "$root/HostLLM.sh"
grep -q -- '--run-q4ks141-32k-validation' "$root/HostLLM.sh"
grep -q 'Q4KS_V0141_VALIDATION_ONLY=1 STRATA_HOST=127.0.0.1' "$root/HostLLM.sh"
grep -q 'future profile context=32768; text-only; single-slot; conversation cache=8192 MiB / 4 cache slots.' "$root/HostLLM.sh"
grep -q -- '--prepare-orca-q4ks-141' "$root/v1strata.sh"
grep -q 'the server will not run as root' "$root/HostLLM.sh"
grep -q -- '--verify-orca-q4ks-141-parity' "$root/v1strata.sh"
grep -q -- '--validate-orca-q4ks-141-32k' "$root/v1strata.sh"
grep -q -- '--validate-orca-q4ks-141-native' "$root/v1strata.sh"
grep -q -- '--verify-q4ks141-parity' "$root/HostLLM.sh"
! grep -q '\[4\].*probes passed' "$root/HostLLM.sh"
! grep -qE '^[[:space:]]*(pkill|killall)[[:space:]]' "$root/HostLLM.sh"
# Old keystrokes must not open a dashboard, inspect a lease, launch or switch.
for engine in none qwen38 strata unmanaged unknown; do
  (
    SCRIPT_DIR="$scratch"
    detect_engine() { echo "$engine"; }
    hosting() { exit 1; }
    sc117_two_slot_command() { exit 1; }
    run_selected() { exit 1; }
    stop_owned_engines() { exit 1; }
    set_next_hive_profile() { exit 1; }
    main < <(printf '%s\n' ' 1 ' 2 3 4 5 6 ' 7 ' 8 19 21 22 23 11) > /dev/null
  )
done
# The seven remaining model keys each reach exactly one Hive switch.
hive_target_trace="$scratch/hive-target-trace"
(
  detect_engine() { echo none; }
  run_selected() { exit 1; }
  set_next_hive_profile() { printf '%s\n' "$1" >> "$hive_target_trace"; }
  main < <(printf '%s\n' 12 13 14 15 16 17 18 24 25 26 27 28 11) > /dev/null
)
diff -u - "$hive_target_trace" <<'PROFILES'
swift15u-q8
iq3_s-sc117-abliterated-ple-q8-2slot-v0146
unsloth-v31-iq4xs-q8-cvec-2slot-v0166
qwen4-35b-a3b-heretic-q8
nemochonk-nano-95b-heretic-mxfp4
muse-glimmer-1.5-30b-uncensored
hy4.1-flash-gsq-rco-q3_k_s-gcsa
PROFILES
# The missing branch, a failed check and malformed output must not fall through to a switch.
(
  detect_engine() { echo none; }
  hive_switch_status() { echo UNEXPECTED; return 1; }
  run_as_root() { echo UNEXPECTED; return 1; }
  model_storage() {
    case "$*" in
      '--route swift15u-q8') echo inspect ;;
      '--get swift15u-q8') echo 'download finished' ;;
      '--route qwen4-35b-a3b-heretic-q8') return 3 ;;
      '--route nemochonk-nano-95b-heretic-mxfp4') echo bogus ;;
      '--manage') echo storage ;;
      *) echo UNEXPECTED; return 1 ;;
    esac
  }
  set_next_hive_profile qwen4-35b-a3b-heretic-q8 && exit 1 || :
  set_next_hive_profile nemochonk-nano-95b-heretic-mxfp4 && exit 1 || :
  main < <(printf '12\ns\nr\nq\n')
) > "$scratch/storage.trace" 2>&1
grep -Fxq 'download finished' "$scratch/storage.trace"
grep -Fxq 'storage' "$scratch/storage.trace"
if grep -Eq 'UNEXPECTED|switch models|Cannot read the Hive selection' "$scratch/storage.trace"; then exit 1; fi
# Only an explicit yes in the outer menu reaches the gated switch helper.
confirmation_trace="$scratch/hive-confirm.trace"
(
  detect_engine() { echo unmanaged; }
  show_menu() { :; }
  model_storage() { [[ "$1" == --route ]] || return 1; echo switch; }
  HIVE_PROFILE_ROOT="$scratch/confirmation/profiles"
  mkdir -p "$HIVE_PROFILE_ROOT"
  ln -s profiles/muse-glimmer-1.5-30b-uncensored "$scratch/confirmation/current"
  hive_switch_status() { printf '%s\n' "$*" >> "$scratch/watch.trace"; }
  run_as_root() {
    printf '%s\n' "$*" >> "$confirmation_trace"
    ln -sfn "profiles/$4" "$scratch/confirmation/current"
  }
  main < <(printf '25\nn\n25\n\n25\nmaybe\n25\n') > "$scratch/hive-confirm-cancel.log"
  [[ ! -e "$confirmation_trace" && ! -e "$scratch/watch.trace" ]]
  [[ "$(grep -Fc 'Switch cancelled; no miner was stopped.' "$scratch/hive-confirm-cancel.log")" -eq 4 ]]
  main < <(printf '25\nY\n25\n27\nno\n27\ny\n11\n') > "$scratch/hive-confirm-yes.log"
  diff -u - "$scratch/watch.trace" <<'WATCH'
--wait-idle muse-glimmer-1.5-30b-uncensored
--wait-ready qwen4-35b-a3b-heretic-q8
--wait-ready qwen4-35b-a3b-heretic-q8
--wait-idle qwen4-35b-a3b-heretic-q8
--wait-ready muse-glimmer-1.5-30b-uncensored
WATCH
  # Failed drain must not switch; failed helper must not wait for success or retry.
  hive_switch_status() { [[ $1 == --wait-idle ]] || exit 1; return 5; }
  set_next_hive_profile qwen4-35b-a3b-heretic-q8 <<<y > /dev/null && exit 1 || [[ $? == 5 ]]
  hive_switch_status() { [[ $1 == --wait-idle ]] || exit 1; }
  run_as_root() { echo called >> "$scratch/failure.trace"; return 7; }
  set_next_hive_profile qwen4-35b-a3b-heretic-q8 <<<yes > /dev/null && exit 1 || [[ $? == 7 ]]
  [[ "$(wc -l < "$scratch/failure.trace")" -eq 1 ]]
)
grep -Fq 'without restarting' "$scratch/hive-confirm-yes.log"
grep -Fq 'switch models? [y/N]' "$scratch/hive-confirm-yes.log"
[[ "$(wc -l < "$confirmation_trace")" -eq 2 ]]
grep -Fxq "/usr/bin/python3 $root/hive_profile_switch.py --profile qwen4-35b-a3b-heretic-q8" "$confirmation_trace"
grep -Fxq "/usr/bin/python3 $root/hive_profile_switch.py --profile muse-glimmer-1.5-30b-uncensored" "$confirmation_trace"
# Reproduce the [28] -> [25] prompt with the grant hint redirected to a private fixture.
(
  hy41_strata_selected() { [[ "$1" == profiles/hy4.1-flash-gsq-rco-q3_k_s-gcsa ]]; }
  hy41_strata_running() { hy41_strata_selected "$1"; }
  HIVE_PROFILE_ROOT="$scratch/confirmation/profiles"
  ln -sfn profiles/hy4.1-flash-gsq-rco-q3_k_s-gcsa "$scratch/confirmation/current"
  model_storage() { [[ $1 == --route ]]; echo switch; }
  hive_switch_status() { echo "$*" >> "$scratch/gsq.trace"; }
  run_as_root() { echo "$*" >> "$scratch/gsq.trace"; }
  set_next_hive_profile qwen4-35b-a3b-heretic-q8 <<<n > /dev/null
  if set_next_hive_profile unsloth-v31-iq4xs-q8-cvec-2slot-v0166 <<<y 2>/dev/null; then exit 1; fi
  # A stock drain or a changed selection must not bypass an interrupted handoff.
  (
    hy41_strata_running() { return 1; }
    hy41_handoff_pending() { return 0; }
    if set_next_hive_profile qwen4-35b-a3b-heretic-q8 <<<y 2>/dev/null; then exit 1; fi
  )
  (
    hive_switch_status() { pending=1; }
    hy41_handoff_pending() { [[ ${pending:-0} == 1 ]]; }
    if set_next_hive_profile qwen4-35b-a3b-heretic-q8 <<<y >/dev/null 2>&1; then exit 1; fi
  )
  [[ ! -e "$scratch/gsq.trace" ]]
  set_next_hive_profile qwen4-35b-a3b-heretic-q8 <<<y > /dev/null
  diff -u - "$scratch/gsq.trace" <<GSQ
--wait-idle hy4.1-flash-gsq-rco-q3_k_s-gcsa
/usr/bin/python3.10 -ISB -X pycache_prefix=/dev/null $root/scripts/hy41_to_qwen4.py --switch
--wait-ready qwen4-35b-a3b-heretic-q8
GSQ
)
# Exercise the inner package/pointer stage with inert installed files. The
# transaction's owned-stop/OctaSpace ordering has dedicated Python tests.
hive_menu_trace="$scratch/hive-menu.trace"
hive_sudo_trace="$scratch/hive-sudo.trace"
hive_install_trace="$scratch/hive-install.trace"
hive_fake_bin="$scratch/fake-bin"
hive_pkg_source="$scratch/hive-pkg-source"
hive_pkg_root="$scratch/hive-pkg-installed"
hive_menu_installed="$hive_pkg_root/profile-menu.sh"
hive_profiles=(swift15u-q8 iq3_s-sc117-abliterated-ple-q8-2slot-v0146)
mkdir -p "$hive_fake_bin" "$hive_pkg_source/profiles" "$hive_pkg_root/profiles"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" >> "%s"\n' "$hive_menu_trace" > "$hive_pkg_source/profile-menu.sh"
chmod +x "$hive_pkg_source/profile-menu.sh"
printf '#!/usr/bin/env bash\nprintf "%%s\\n" "$*" >> "%s"\n[[ "${1:-}" == -- ]] && shift\nexec "$@"\n' "$hive_sudo_trace" > "$hive_fake_bin/sudo"
{
  printf '#!/usr/bin/env bash\nset -e\nprintf "updated\\n" >> "%s"\n' "$hive_install_trace"
  printf 'cp -- "%s/profile-menu.sh" "%s"\n' "$hive_pkg_source" "$hive_menu_installed"
  for hive_profile in "${hive_profiles[@]}"; do
    printf 'mkdir -p -- "%s/profiles/%s"\n' "$hive_pkg_root" "$hive_profile"
    for hive_file in h-manifest.conf h-config.sh h-run.sh h-stats.sh llm-hosting.conf; do
      printf 'cp -- "%s/profiles/%s/%s" "%s/profiles/%s/%s"\n' \
        "$hive_pkg_source" "$hive_profile" "$hive_file" "$hive_pkg_root" "$hive_profile" "$hive_file"
    done
  done
} > "$hive_fake_bin/install-hive-package"
chmod +x "$hive_fake_bin/sudo" "$hive_fake_bin/install-hive-package"
printf '#!/usr/bin/env bash\nprintf old\n' > "$hive_menu_installed"
chmod +x "$hive_menu_installed"
for hive_profile in "${hive_profiles[@]}"; do
  mkdir -p "$hive_pkg_source/profiles/$hive_profile" "$hive_pkg_root/profiles/$hive_profile"
  for hive_file in h-manifest.conf h-config.sh h-run.sh h-stats.sh llm-hosting.conf; do
    printf '%s\n' "$hive_profile/$hive_file source" > "$hive_pkg_source/profiles/$hive_profile/$hive_file"
    printf '%s\n' "$hive_profile/$hive_file stale" > "$hive_pkg_root/profiles/$hive_profile/$hive_file"
  done
done
(
  HIVE_PROFILE_SOURCE="$hive_pkg_source" HIVE_PROFILE_MENU="$hive_menu_installed"
  HIVE_PROFILE_ROOT="$hive_pkg_root/profiles" HIVE_PROFILE_INSTALLER="$hive_fake_bin/install-hive-package"
  PATH="$hive_fake_bin:$PATH"
  export HIVE_PROFILE_SOURCE HIVE_PROFILE_MENU HIVE_PROFILE_ROOT HIVE_PROFILE_INSTALLER PATH
  set_next_hive_profile() { apply_next_hive_profile "$@"; }
  # The real semantic cloud parser is covered by Python tests; this inert
  # package fixture validates byte comparisons/install-once without live config.
  hive_profile_package_is_current() {
    local f
    cmp -s "$HIVE_PROFILE_SOURCE/profile-menu.sh" "$HIVE_PROFILE_MENU" || return 1
    for f in h-manifest.conf h-config.sh h-run.sh h-stats.sh llm-hosting.conf; do
      cmp -s "$HIVE_PROFILE_SOURCE/profiles/$1/$f" "$HIVE_PROFILE_ROOT/$1/$f" || return 1
    done
  }
  detect_engine() { echo none; }
  main < <(printf '%s\n' 12 18 11) > /dev/null
)
grep -qx -- '--profile swift15u-q8' "$hive_menu_trace"
grep -qx -- '--profile iq3_s-sc117-abliterated-ple-q8-2slot-v0146' "$hive_menu_trace"
[[ "$(wc -l < "$hive_menu_trace")" -eq 2 ]]
[[ "$(wc -l < "$hive_install_trace")" -eq 1 ]]
if [[ "$EUID" -eq 0 ]]; then
  [[ ! -e "$hive_sudo_trace" ]]
else
  [[ "$(wc -l < "$hive_sudo_trace")" -eq 3 ]]
  grep -Fq -- '-- ' "$hive_sudo_trace"
fi
# An unprepared historical explicit Q4 request must use its readiness gate, before any service/engine mutation.
ready_trace="$scratch/readiness.trace"
export ready_trace
(
  SCRIPT_DIR="$scratch/unprepared-menu"
  mkdir -p "$SCRIPT_DIR"
  printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "$ready_trace"\nexit 1\n' > "$SCRIPT_DIR/v1strata.sh"
  chmod +x "$SCRIPT_DIR/v1strata.sh"
  hosting() { echo 'unexpected-pause' >> "$ready_trace"; }
  stop_owned_engines() { echo 'unexpected-stop' >> "$ready_trace"; }
  if run_selected v1strata.sh --quickstart --profile orca-q4_k_s; then exit 1; fi
)
grep -qx -- '--check-ready --profile orca-q4_k_s' "$ready_trace"
[[ "$(wc -l < "$ready_trace")" -eq 1 ]]
# STRATA_RUNTIME=.41 remains explicit through HostLLM's pre-pause readiness check.
(
  SCRIPT_DIR="$scratch/unprepared-menu"
  STRATA_RUNTIME=0.1.41
  export STRATA_RUNTIME
  if run_selected v1strata.sh --quickstart --profile orca-q4_k_s --runtime 0.1.41; then exit 1; fi
)
grep -qx -- '--check-ready --profile orca-q4_k_s --runtime 0.1.41' "$ready_trace"
[[ "$(wc -l < "$ready_trace")" -eq 2 ]]
# Explicit loopback is allowed for the candidate's isolated validation path.
(
  SCRIPT_DIR="$scratch/unprepared-menu"
  STRATA_HOST=127.0.0.1
  if run_selected v1strata.sh --quickstart --profile orca-q4_k_s --runtime 0.1.41; then exit 1; fi
)
grep -qx -- '--check-ready --profile orca-q4_k_s --runtime 0.1.41' "$ready_trace"
[[ "$(wc -l < "$ready_trace")" -eq 3 ]]
# .45 checks readiness before a lease and strips inherited tuning/Python overrides.
candidate_ready="$scratch/candidate-readiness.trace"
candidate_env="$scratch/candidate-environment.trace"
(
  SCRIPT_DIR="$scratch/candidate-menu"
  mkdir -p "$SCRIPT_DIR"
  printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "%s"\nprintf "%%s|%%s|%%s|%%s\\n" "${PYTHONPATH-unset}" "${STRATA_STAGE_PIN-unset}" "${STRATA_PREFILL_CPU_SHARE-unset}" "${STRATA_API_KEY-unset}" >> "%s"\nexit 1\n' "$candidate_ready" "$candidate_env" > "$SCRIPT_DIR/v1strata.sh"
  chmod +x "$SCRIPT_DIR/v1strata.sh"
  PYTHONPATH=/hostile STRATA_STAGE_PIN=1 STRATA_PREFILL_CPU_SHARE=0
  export PYTHONPATH STRATA_STAGE_PIN STRATA_PREFILL_CPU_SHARE
  if run_selected v1strata.sh --quickstart --profile orca-q4_k_s --runtime 0.1.45 --parallel 1 --batch-groups 1; then exit 1; fi
)
grep -qx -- '--check-ready --profile orca-q4_k_s --runtime 0.1.45 --parallel 1 --batch-groups 1' "$candidate_ready"
grep -qx 'unset|unset|unset|unset' "$candidate_env"
[[ "$(wc -l < "$ready_trace")" -eq 3 ]]
# The candidate consumer rejects readiness with a prefix, suffix, or duplicate READY CONFIG line.
strict_ready_root="$scratch/strict-readiness"
mkdir -p "$strict_ready_root"
bad_readiness_case="$scratch/readiness-case"
cat > "$strict_ready_root/v1strata.sh" <<EOF
#!/usr/bin/env bash
set -euo pipefail
readiness='READY CONFIG: pinned Q4_K_S Strata 0.1.45; future profile context=262144; CPU vision; single-slot; prefill auto; split 14,24,36; trimmed stage weights; conversation cache=8192 MiB / 4 cache slots; pipeline-windows 2 omitted (decode gain unconfirmed).'
if [[ "\${1:-}" == --check-ready ]]; then
  case "\$(cat '$bad_readiness_case')" in
    prefix) printf 'prefix %s\\n' "\$readiness" ;;
    suffix) printf '%s contradictory\\n' "\$readiness" ;;
    duplicate) printf '%s\\n%s\\n' "\$readiness" "\$readiness" ;;
  esac
  exit 0
fi
printf 'unexpected candidate launch\\n'
EOF
chmod +x "$strict_ready_root/v1strata.sh"
for bad_readiness in prefix suffix duplicate; do
  bad_trace="$scratch/$bad_readiness-lease.trace"
  printf '%s\n' "$bad_readiness" > "$bad_readiness_case"
  (
    SCRIPT_DIR="$strict_ready_root" HOST_TRACE="$bad_trace"
    export SCRIPT_DIR HOST_TRACE
    hosting() { echo "$*" >> "$HOST_TRACE"; }
    if run_selected v1strata.sh --quickstart --profile orca-q4_k_s --runtime 0.1.45 --parallel 1 --batch-groups 1; then exit 1; fi
  )
  [[ ! -e "$bad_trace" ]]
done
# Invalid .41 binds fail before the launcher readiness check or any service pause.
(
  SCRIPT_DIR="$scratch/unprepared-menu"
  STRATA_HOST=192.168.1.69
  if run_selected v1strata.sh --quickstart --profile orca-q4_k_s --runtime 0.1.41; then exit 1; fi
)
[[ "$(wc -l < "$ready_trace")" -eq 3 ]]
# A unique lease and inherited exclusive lock span HostLLM launch until the child records identity.
launch_root="$scratch/launch-reservation"
mkdir -p "$launch_root/state"
: > "$launch_root/state/lifecycle.lock"
printf '#!/usr/bin/env bash\nset -euo pipefail\n[[ "$HOSTLLM_LAUNCH_LEASE_ID" =~ ^[a-f0-9]{64}$ ]]\npython3 - <<\047PY\047\nimport fcntl, os\nfd = int(os.environ["HOSTLLM_LAUNCH_LOCK_FD"])\npath = os.path.join(os.environ["HOSTLLM_STATE_ROOT"], "lifecycle.lock")\nother = os.open(path, os.O_RDONLY)\ntry:\n try:\n  fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)\n except BlockingIOError:\n  pass\n else:\n  raise SystemExit("exclusive release unexpectedly crossed launch reservation")\nfinally:\n os.close(other)\nfcntl.flock(fd, fcntl.LOCK_UN)\nPY\nprintf "identity-recorded\n" >> "$HOSTLLM_STATE_ROOT/../trace"\n' > "$launch_root/v1qwen38.sh"
chmod +x "$launch_root/v1qwen38.sh"
(
  SCRIPT_DIR="$launch_root" HOSTLLM_STATE_ROOT="$launch_root/state" QWEN38_PORT=18199
  export SCRIPT_DIR HOSTLLM_STATE_ROOT QWEN38_PORT
  hosting() { printf '%s\n' "$*" >> "$launch_root/host"; }
  run_selected v1qwen38.sh --quickstart --profile swift15u-q8
)
grep -qx 'identity-recorded' "$launch_root/trace"
lease_id="$(awk '$1 == "begin" {print $4}' "$launch_root/host")"
[[ "$lease_id" =~ ^[a-f0-9]{64}$ ]]
grep -qx "begin --require-new-lease --lease-id $lease_id --port 18199" "$launch_root/host"
grep -qx "verify-lease --lease-id $lease_id" "$launch_root/host"
grep -qx "release --lease-id $lease_id" "$launch_root/host"
# The .45 route carries a clean environment and the inherited exclusive launch reservation.
candidate_launch_root="$scratch/candidate-launch-reservation"
mkdir -p "$candidate_launch_root/state"
: > "$candidate_launch_root/state/lifecycle.lock"
cat > "$candidate_launch_root/v1strata.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
readiness='READY CONFIG: pinned Q4_K_S Strata 0.1.45; future profile context=262144; CPU vision; single-slot; prefill auto; split 14,24,36; trimmed stage weights; conversation cache=8192 MiB / 4 cache slots; pipeline-windows 2 omitted (decode gain unconfirmed).'
if [[ "${1:-}" == --check-ready ]]; then printf '%s\n' "$readiness"; exit 0; fi
[[ "$HOSTLLM_LAUNCH_LEASE_ID" =~ ^[a-f0-9]{64}$ ]]
[[ "${PYTHONPATH-unset}" == unset && "${STRATA_STAGE_PIN-unset}" == unset ]]
python3 - <<'PY'
import fcntl, os
fd = int(os.environ['HOSTLLM_LAUNCH_LOCK_FD'])
path = os.path.join(os.environ['HOSTLLM_STATE_ROOT'], 'lifecycle.lock')
other = os.open(path, os.O_RDONLY)
try:
    try:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        pass
    else:
        raise SystemExit('candidate launch reservation was not inherited')
finally:
    os.close(other)
PY
printf 'candidate-lock-reserved\n'
printf 'candidate-start-ok|%s|%s|%s\n' "${PYTHONPATH-unset}" "${STRATA_PREFILL_CPU_SHARE-unset}" "${STRATA_API_KEY-unset}"
EOF
chmod +x "$candidate_launch_root/v1strata.sh"
(
  SCRIPT_DIR="$candidate_launch_root" HOSTLLM_STATE_ROOT="$candidate_launch_root/state"
  STRATA_API_KEY=secret PYTHONPATH=/hostile STRATA_STAGE_PIN=1 STRATA_PREFILL_CPU_SHARE=auto STRATA_HOST=127.0.0.1
  export SCRIPT_DIR HOSTLLM_STATE_ROOT STRATA_API_KEY PYTHONPATH STRATA_STAGE_PIN STRATA_PREFILL_CPU_SHARE STRATA_HOST
  hosting() { printf '%s\n' "$*" >> "$candidate_launch_root/host"; }
  candidate_output="$(run_selected v1strata.sh --quickstart --profile orca-q4_k_s --runtime 0.1.45 --parallel 1 --batch-groups 1)"
  printf '%s\n' "$candidate_output" | grep -Fq 'candidate-lock-reserved'
  printf '%s\n' "$candidate_output" | grep -Fq 'candidate-start-ok|unset|unset|unset'
)
candidate_lease="$(awk '$1 == "begin" {print $4}' "$candidate_launch_root/host")"
[[ "$candidate_lease" =~ ^[a-f0-9]{64}$ ]]
grep -qx "verify-lease --lease-id $candidate_lease" "$candidate_launch_root/host"
grep -qx "release --lease-id $candidate_lease" "$candidate_launch_root/host"
# Runtime/slot/group readiness is also validated before pausing, not only the model profile.
(
  SCRIPT_DIR="$scratch/unprepared-menu"
  hosting() { echo 'unexpected-pause' >> "$ready_trace"; }
  if run_selected v1strata.sh --quickstart --profile iq3_s --runtime 0.1.39 --parallel 2 --batch-groups 2; then exit 1; fi
)
grep -qx -- '--check-ready --profile iq3_s --runtime 0.1.39 --parallel 2 --batch-groups 2' "$ready_trace"
[[ "$(wc -l < "$ready_trace")" -eq 4 ]]
# IQ3_XXS remains an explicit CLI rollback, never the new [4]/[5] route.
(
  SCRIPT_DIR="$scratch/xxs-cli"
  mkdir -p "$SCRIPT_DIR"
  printf '#!/bin/bash\nprintf "%%s\\n" "$*" >> "$ready_trace"\nexit 1\n' > "$SCRIPT_DIR/v1strata.sh"
  chmod +x "$SCRIPT_DIR/v1strata.sh"
  if run_selected v1strata.sh --quickstart --profile orca-iq3_xxs; then exit 1; fi
)
grep -qx -- '--check-ready --profile orca-iq3_xxs' "$ready_trace"
[[ "$(wc -l < "$ready_trace")" -eq 5 ]]
echo 'Hive-only HostLLM: seven profile mappings, inactive retired keys, explicit CLI lease and preflight checks: PASS'
