#!/usr/bin/env bash
# Do not exec: the root bash wrapper remains part of the stock Hive ownership proof.
set -Eeuo pipefail
set +x
unset BASH_ENV ENV CDPATH LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONHOME STRATA_API_KEY HIVE_STRATA_API_KEY
cd /home/user/LocalLLM
/usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/sbin:/usr/bin:/sbin:/bin \
    PYTHONDONTWRITEBYTECODE=1 /usr/bin/python3 -B -m localllm.models.glimmer.supervisor
