#!/usr/bin/env python3
"""Publish only the inactive Qwen4 bundle and revised selector (no start/stop, no deletion)."""
import argparse
import fcntl
import json
import os
import stat

import engine_safety as E
import hive_profile_switch as S
import hosting_lifecycle as H
import install_ple_q8_profiles as U
import install_retained_profiles as R
import qwen4_heretic_profile as P
import strata_v0213_activation as A


def publish():
    if os.geteuid()!=0:raise E.SafetyError('Root package administration only')
    U.trusted_layout()
    with H.launch_reservation():
        fd=os.open(U.LOCK,os.O_CREAT|os.O_RDWR|os.O_NOFOLLOW,0o600)
        with os.fdopen(fd,'r+') as lock:
            st=os.fstat(lock.fileno())
            if not stat.S_ISREG(st.st_mode) or st.st_uid!=0 or stat.S_IMODE(st.st_mode)!=0o600 or st.st_nlink!=1:
                raise E.SafetyError('Unsafe Hive package lock')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if H.read_lease() is not None or S.JOURNAL.exists() or S.JOURNAL.is_symlink() or not S.flight_sheet_current():
                raise E.SafetyError('Hive flight sheet or lease/journal changed; no publication')
            A.hardware()
            owned=S.inspect_owned_workload()
            before=R.stable();old={p['pid']:S.teardown_identity(p) for p in owned.values()}
            if before['current']!='profiles/'+S.v3166.HIVE_PROFILE:
                raise E.SafetyError('Only publication beside the existing [24] package is in this task scope')
            S.preflight_profile(S.v3166.HIVE_PROFILE)
            target=U.ROOT/'profiles'/P.HIVE_PROFILE
            added=U.install_inactive_profile(U.SOURCE/'profiles'/P.HIVE_PROFILE,target)
            E.docker_empty()
            if R.stable()!=before or {p['pid']:S.teardown_identity(p) for p in S.owned_wrappers().values()}!=old:
                raise E.SafetyError('Live state changed before selector publication; selection preserved')
            changed=U.publish_menu(U.SOURCE/'profile-menu.sh',U.ROOT/'profile-menu.sh')
            if R.stable()!=before:
                raise E.SafetyError('Operator state changed externally during publication; did not restore any old data')
            return {'inactive_qwen4_bundle_added':added,'updated_selector':changed,'retired_high':[21,22,23],
                    'retired_low':[9,10,11],'retired_files_removed':False,'active_selection_unchanged':True,
                    'cloud_and_service_unchanged':True,'lifecycle_actions':[]}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--add-inactive-and-retire-menu-only',action='store_true',required=True)
    ap.parse_args()
    try:print(json.dumps(publish(),indent=2))
    except (OSError,E.SafetyError,ValueError) as exc:ap.exit(1,f'BLOCKED: {exc}\n')
