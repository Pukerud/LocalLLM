#!/usr/bin/env python3
"""HostLLM storage picker. Only a foreground TTY confirmation can start a data operation."""
import argparse
import http.client
import os
from pathlib import Path
import subprocess
import sys
from urllib.error import HTTPError

if __name__ == '__main__':
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from localllm.core.engine_safety import SafetyError
from localllm.hive import hostllm_menu as menu, model_library as lib, model_storage as storage


def delete_column(row, selected):
    if row.model.key == selected:
        return 'selected'
    if row.invalid:
        return 'check'
    if not row.downloaded:
        return '-'
    if not row.deletable:
        if any(part for _, part in row.missing):
            return 'partial'
        return 'review' if any(a.removable for a, _ in row.present) else 'shared'
    return 'review' if removal_block(row, selected) else lib.size(row.delete_size)


def summary(rows, selected, free):
    available = None if free is None else max(0, free - lib.FLOOR)
    print(f'\n  MODEL STORAGE    {lib.size(free)} free    {lib.size(available)} for downloads')
    print('  128 GiB reserve + 1 GiB staging margin. Sizes include partial downloads.\n')
    print(f'  {"MODEL":<40} {"ON DISK":>10}  {"TO FETCH":>10}  {"DELETE":>10}')
    for row in lib.ordered(rows):
        remove = delete_column(row, selected)
        fetch = '-' if not row.missing else lib.size(row.remaining)
        if row.invalid:
            fetch = 'check'
        elif row.missing and row.model.manual:
            fetch = 'retired' if row.model.manual == 'RETIRED' else 'build'
        name = f'[{row.model.number}] {row.model.title}'
        if len(name) > 40:
            name = name.replace('220B ', '')
        print(f'  {name:<40} {lib.size(row.downloaded):>10}  {fetch:>10}  {remove:>10}')
    print('\n  DELETE shows removable weights, not shared files, runtimes, packs or caches.')
    if os.path.lexists(menu.H.RUN):
        if selected == menu.QWEN4:
            print('  Qwen4 selected. Other models can be deleted while Qwen4 is idle.')
            print('  Close clients first. Downloads are preview only while Hive is running.')
        else:
            print('  Hive RUN present. Preview only. Changes require inactive, rental-free Hive.')


def preview(item):
    print(f'\n  [{item.model.number}] {item.model.title}  /  {item.group}')
    print('  ' + item.model.guidance)
    for asset, stamp in item.present:
        what = 'ON DISK' if (asset, stamp) in item.deletable else 'KEEP'
        print(f'  {what:<10} {lib.size(asset.length):>10}  {asset.path.name}')
    for asset, part in item.missing:
        left = asset.length - (part[2] if part else 0)
        what = 'VERIFY' if not left else ('RESUME' if part else 'MISSING')
        print(f'  {what:<10} {lib.size(left):>10}  {asset.path.name}')
    for paths, label in ((item.invalid, 'CHECK'), (item.setup, 'SETUP')):
        for path in paths:
            name = path.relative_to(lib.SHARE) if path.is_relative_to(lib.SHARE) else path
            print(f'  {label:<10} {name}')


def removal_block(item, selected):
    if not selected:
        return 'Cannot verify the Hive selection.'
    if selected == item.model.key:
        return 'Selected in Hive. Select another model first.'
    if item.invalid:
        return 'Check unexpected files first.'
    if not item.deletable:
        return 'No dedicated, owner-held weights to delete.'
    try:
        lib.deletion_records(item.model)
    except SafetyError as exc:
        return str(exc)
    return ''


def choose(item, selected, free, *, manage):
    preview(item)
    if item.invalid:
        print('  Unexpected type, link, size or access. Review the indicated paths; no automatic repair.')
        return
    options = {}
    if item.model.manual:
        if not manage:
            if item.deletable:
                print('  Use [s] Storage / delete to review removable files.')
            return
        if item.missing:
            print('  No automatic download for this model.')
    elif item.missing:
        print(f'\n  Download remaining: {lib.size(item.remaining)}   Free now: {lib.size(free)}')
        if free is None:
            print('  Cannot verify disk capacity.')
        elif free < item.remaining + lib.FLOOR:
            print(f'  Need {lib.size(item.remaining + lib.FLOOR - free)} more free to keep the disk reserve.')
            print('  Use [s] Storage / delete to review removable weights.')
        else:
            print(f'  Free after download: {lib.size(free - item.remaining)}. Public, pinned sources only.')
            options['g'] = 'download'
    if not selected:
        print('  Cannot verify the installed Hive selection. Storage is read-only.')
        return
    if manage:
        reason = removal_block(item, selected)
        if reason:
            print('  Delete unavailable: ' + reason)
        else:
            print(f'  Removable: {lib.size(item.delete_size)}. Shared files, runtime and state stay.')
            options['x'] = 'delete'
    if not options:
        if not manage and not item.missing and not item.setup:
            print('  No download needed. Check the profile approval before switching.')
        return
    if not sys.stdin.isatty() or not sys.stdout.isatty():
        print('  Confirmation requires an interactive terminal. Nothing changed.')
        return
    running = os.path.lexists(menu.H.RUN)
    online = running and selected == menu.QWEN4 and 'x' in options
    if online:
        print('  Qwen4 stays online. Close clients and wait for idle. No rentals allowed.')
    elif running:
        print('  Hive RUN present. Preview only until Hive is inactive and rental-free.')
    else:
        print('  Requires inactive Hive, no clients or rentals and an administrator safety check.')
    print('  No automatic stop, switch, setup, approval or launch.')
    if manage:
        labels = {'g': 'Download' if item.remaining else 'Verify', 'x': 'Delete'}
        if running:
            labels = {'g': 'Preview download', 'x': 'Delete' if online else 'Preview files (no deletion)'}
        prompt = '  '.join(f'[{key}] {labels[key]}' for key in options)
        action = options.get(input(f'  {prompt}  [Enter] Back: ').strip().lower())
        if not action:
            return
    else:
        action = 'download'
    records = None
    if action == 'delete':
        records = lib.deletion_records(item.model)
        print(f'\n  Files to remove if confirmed ({lib.size(item.delete_size)}):')
        for asset, _ in item.deletable:
            print(f'    {asset.path}  ({lib.size(asset.length)})')
        print('  Deletion is permanent. Using this model again requires restoring its files.')
        if records:
            print('  Approval records stay on disk. Restored files may require new approval.')
        if item.model.manual:
            print('  HostLLM cannot re-download this build.')
    proof = None
    if online and action == 'delete':
        print('  Checking Hive ownership, idle Qwen4 and unused files...', flush=True)
        try:
            proof = storage.review_online(item.model, selected)
        except (SafetyError, OSError, subprocess.SubprocessError) as exc:
            print(f'  [{item.model.number}] NOT DELETED. {exc}')
            return
    elif running or os.path.lexists(menu.H.RUN):
        if action == 'delete':
            print(f'\n  [{item.model.number}] NOT DELETED. Hive RUN blocked deletion. No files were removed.')
        print('  Return during inactive maintenance. Nothing changed or queued.')
        return
    if action == 'delete':
        phrase = f'DELETE {item.model.number}'
        confirmed = input(f'  Type {phrase} to confirm: ') == phrase
    else:
        question = 'Download and verify missing files now?' if item.remaining else 'Verify and publish staged files now?'
        confirmed = input(f'  {question} [y/N] ').strip().lower() in ('y', 'yes')
    if not confirmed:
        print('  Cancelled. Nothing changed.')
        return
    storage.execute(item, action, selected, reviewed=records, online=proof)
    if action == 'delete':
        fresh = lib.scan(item.model)
        missing = {asset for asset, _ in fresh.missing}
        if fresh.invalid or any(asset not in missing for asset, _ in item.deletable):
            raise SafetyError('Cannot confirm removal of every listed file. Inspect storage before retrying.')
        method = f' / {item.model.manual}' if item.model.manual else ''
        print(f'  [{item.model.number}] {fresh.group}{method}. Listed files on disk: {lib.size(fresh.downloaded)}.')
    print(f'  Completed. {lib.size(lib.free_space())} free. Hive selection unchanged.')
    if action == 'download':
        print('  ' + item.model.guidance)
        print('  Check setup and approvals, then select the model again when ready.')


def route(item, selected, glimmer):
    """Early UX routing only. Never replace the real switch preflight with this test."""
    key = item.model.key
    if item.group != 'ON DISK' or item.setup:
        return 'inspect'
    if key == selected:
        return 'switch'  # existing read-only API check
    checks = {menu.AJAX: menu.ajax_authorized, menu.QWEN4: menu.qwen4_authorized, menu.NATIVE66: menu.native66_authorized,
              menu.NANO95: lambda: menu.nano95_authorized() is not None, menu.GLIMMER: lambda: glimmer,
              menu.HY41: lambda: menu.hy41_strata() or menu.llama_authorized(menu.Hy41) == menu.Hy41.CASE}
    return 'inspect' if key in checks and not checks[key]() else 'switch'


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--list', action='store_true')
    mode.add_argument('--manage', action='store_true')
    mode.add_argument('--get', choices=menu.status.CHOICES)
    mode.add_argument('--route', choices=menu.status.CHOICES)
    args = parser.parse_args()
    glimmer = menu.glimmer_authorized() if (args.route or args.get) in (None, menu.GLIMMER) else None
    rows = lib.inventory(glimmer)
    selected = menu.selected_profile()
    if selected not in menu.status.CHOICES:
        selected = None
    if args.route:
        print(route(rows[args.route], selected, glimmer))
        return
    free = lib.free_space()
    if args.get:
        item = rows[args.get]
    else:
        summary(rows.values(), selected, free)
        if args.list or not sys.stdin.isatty() or not sys.stdout.isatty():
            return
        key = input('\n  Model number to inspect, download or delete [Enter to go back]: ').strip()
        item = next((row for row in rows.values() if str(row.model.number) == key), None)
        if not item:
            if key:
                print('  Not a HostLLM model number.')
            return
    choose(item, selected, free, manage=args.manage)


if __name__ == '__main__':
    try:
        os.umask(0o077)
        main()
    except (EOFError, KeyboardInterrupt):
        sys.exit('\n[Storage] Cancelled. Review storage for partial work.')
    except SafetyError as error:
        sys.exit(f'[Storage] {error}')
    except HTTPError as error:
        sys.exit(f'[Storage] Publisher returned HTTP {error.code}. No automatic retry.')
    except (OSError, ValueError, http.client.HTTPException, subprocess.SubprocessError) as error:
        sys.exit(f'[Storage] Stopped ({type(error).__name__}). Review files before continuing.')
