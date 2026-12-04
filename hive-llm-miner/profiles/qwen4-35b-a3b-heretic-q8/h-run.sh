#!/usr/bin/env bash
# This shell stays as the Hive wrapper; UID1000 performs model inference.
set -Eeuo pipefail
set +x
unset BASH_ENV ENV LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONHOME STRATA_API_KEY HIVE_STRATA_API_KEY
/usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B /home/user/LocalLLM/qwen4_hive_supervisor.py
