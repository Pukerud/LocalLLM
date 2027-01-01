#!/usr/bin/env bash
# Keep this stock Hive parent alive. No standalone launch, credentials or service unit.
set -Eeuo pipefail
set +x
unset BASH_ENV ENV CDPATH LD_PRELOAD LD_LIBRARY_PATH PYTHONPATH PYTHONHOME STRATA_API_KEY HIVE_STRATA_API_KEY
cd /opt/hostllm-ajax1
ulimit -c 0
/usr/bin/env -i HOME=/home/user USER=root LOGNAME=root PATH=/usr/sbin:/usr/bin:/sbin:/bin \
    /usr/bin/python3.10 -ISB -X pycache_prefix=/dev/null /opt/hostllm-ajax1/scripts/ajax.py supervise
