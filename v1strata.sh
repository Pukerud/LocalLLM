#!/usr/bin/env bash
# Prepared Strata profiles. Never stops a miner, rental, or osn.service.
set -Eeuo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [[ "${1:-}" == --prepare ]]; then
    [[ "$#" == 1 ]] || { echo '--prepare takes no extra flags' >&2; exit 1; }
    exec nice -n 19 ionice -c 2 -n 7 python3 "$root/scripts/run.py" prepare
fi
if [[ "${1:-}" == --prepare-orca ]]; then
    [[ "$#" == 1 ]] || { echo '--prepare-orca takes no extra flags' >&2; exit 1; }
    exec nice -n 19 ionice -c 3 python3 "$root/scripts/run.py" prepare-orca
fi
if [[ "${1:-}" == --prepare-orca-q4ks ]]; then
    shift
    exec nice -n 19 ionice -c 3 python3 "$root/scripts/run.py" prepare-orca-q4ks "$@"
fi
if [[ "${1:-}" == --prepare-orca-q4ks-141 ]]; then
    [[ "$#" == 1 ]] || { echo '--prepare-orca-q4ks-141 takes no extra flags' >&2; exit 1; }
    exec nice -n 19 ionice -c 3 python3 "$root/scripts/run.py" prepare-orca-q4ks-141
fi
if [[ "${1:-}" == --verify-orca-q4ks-141-parity ]]; then
    [[ "$#" == 5 && "$2" == --lease-id && "$4" == --port && "$3" =~ ^[a-f0-9]{64}$ ]] || {
        echo 'Q4 .41 parity is HostLLM-only: provide its one-time lease ID and port.' >&2; exit 1;
    }
    exec python3 "$root/scripts/run.py" prepare-orca-q4ks-141 --verify-parity --lease-id "$3" --port "$5"
fi
if [[ "${1:-}" == --verify-orca-q4ks-parity ]]; then
    [[ "$#" == 5 && "$2" == --lease-id && "$4" == --port && "$3" =~ ^[a-f0-9]{64}$ ]] || {
        echo 'Q4 parity is HostLLM-only: provide its one-time lease ID and port.' >&2; exit 1;
    }
    exec python3 "$root/scripts/run.py" prepare-orca-q4ks --verify-parity --lease-id "$3" --port "$5"
fi
if [[ "${1:-}" == --validate-orca-q4ks-141-32k ]]; then
    [[ "$#" == 1 ]] || { echo '--validate-orca-q4ks-141-32k takes no extra flags' >&2; exit 1; }
    exec python3 "$root/strata_launcher.py" --validate-q4ks141-32k --profile orca-q4_k_s
fi
if [[ "${1:-}" == --validate-orca-q4ks-141-native ]]; then
    [[ "$#" == 1 ]] || { echo '--validate-orca-q4ks-141-native takes no extra flags' >&2; exit 1; }
    exec python3 "$root/scripts/run.py" orca-q4ks-native-validation
fi
if [[ "${1:-}" == --prepare-ple-q8 ]]; then
    shift
    exec nice -n 19 ionice -c 3 python3 "$root/scripts/run.py" prepare-ple-q8 "$@"
fi
if [[ "${1:-}" == --prepare-heretic ]]; then
    echo 'Heretic routes/assets retired by operator request on 2026-11-06; no download attempted.' >&2
    exit 2
fi
if [[ "${1:-}" == --prepare-deepseek41 ]]; then
    shift
    exec nice -n 19 ionice -c 3 python3 "$root/scripts/run.py" prepare-deepseek41 "$@"
fi
if [[ "${1:-}" == --prepare-runtime ]]; then
    shift
    exec nice -n 19 ionice -c 3 python3 "$root/scripts/run.py" prepare-runtime "$@"
fi
exec python3 "$root/strata_launcher.py" "$@"
