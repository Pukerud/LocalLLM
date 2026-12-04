"""Repository paths shared by the worker modules; no machine or service changes."""
from pathlib import Path
import stat

REPO = Path(__file__).resolve().parents[1]


def source_hashes(paths, digest, *, repo=REPO):
    """Bind the exact source paths, never a symlink or arbitrary external file."""
    records = {}
    for name in ('localllm/__init__.py', 'localllm/layout.py', *paths):
        rel = Path(name)
        if rel.is_absolute() or '..' in rel.parts or name in records:
            raise ValueError('Invalid or duplicate policy source: ' + name)
        path = repo / rel
        if path.resolve() != path or not stat.S_ISREG(path.lstat().st_mode):
            raise ValueError('Policy source must be a real file in the checkout: ' + name)
        records[name] = digest(path)
    return records
