"""Atomic, losslessly deflated PyTorch archives for large exploratory runs."""
import os
from pathlib import Path
import shutil
import tempfile
import zipfile

import torch


def _storage_bytes(value, seen=None):
    seen = set() if seen is None else seen
    if torch.is_tensor(value):
        storage = value.untyped_storage()
        identity = (str(value.device), storage.data_ptr(), storage.nbytes())
        if identity in seen:
            return 0
        seen.add(identity)
        return storage.nbytes()
    if isinstance(value, dict):
        return sum(_storage_bytes(v, seen) for v in value.values())
    if isinstance(value, (list, tuple)):
        return sum(_storage_bytes(v, seen) for v in value)
    return 0


def save_deflated_checkpoint(path, payload):
    """Keep normal torch.load compatibility and replace only a complete archive.

    The temporary uncompressed archive can live in RAM-backed scratch space;
    the completed checkpoint is always written to the requested durable path.
    No tensor values, dtypes, optimizer counters or storage views are changed.
    """
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    scratch = Path('/dev/shm')
    required = _storage_bytes(payload) + 1024**3
    scratch_root = str(scratch) if scratch.is_dir() and shutil.disk_usage(scratch).free > required else None
    try:
        with tempfile.TemporaryDirectory(prefix=f'fed_beach_checkpoint_{os.getpid()}_', dir=scratch_root) as directory:
            raw = Path(directory) / 'checkpoint.pth'
            torch.save(payload, raw)
            with zipfile.ZipFile(raw, 'r') as source, zipfile.ZipFile(
                    temporary, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as target:
                for entry in source.infolist():
                    with source.open(entry, 'r') as reader, target.open(entry.filename, 'w', force_zip64=True) as writer:
                        shutil.copyfileobj(reader, writer, length=4*1024**2)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
