"""Stable seed derivations; preserve the two existing serialization contracts."""
import hashlib
import json


def json_seed_for(seed,*parts):
    """CLIP and historical VQA data order: UTF-8 JSON, little-endian digest."""
    value=json.dumps([seed,*parts],ensure_ascii=False).encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8],'little') % (2**63-1)


def repr_seed_for(*parts):
    """Native VLM: tuple repr, first 16 hexadecimal digest digits."""
    return int(hashlib.sha256(repr(parts).encode()).hexdigest()[:16],16) % (2**63-1)
