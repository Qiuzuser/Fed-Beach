"""Official FP16 + zlib FAM wire format, preserving every masked-layer key."""
import io
import struct
import zlib

import numpy as np
import torch


def pack_fam(state):
    stream = io.BytesIO()
    for name, tensor in state.items():
        data = tensor.detach().float().cpu().numpy().astype(np.float16)
        if not np.isfinite(data).all():
            raise FloatingPointError(f'non-finite FP16 FAM payload: {name}')
        encoded = name.encode('utf-8')
        stream.write(struct.pack('>I', len(encoded)))
        stream.write(encoded)
        stream.write(struct.pack('>I', data.ndim))
        for dimension in data.shape:
            stream.write(struct.pack('>I', dimension))
        stream.write(data.tobytes())
    return zlib.compress(stream.getvalue())


def unpack_fam(packet, template):
    stream = io.BytesIO(zlib.decompress(packet))
    result = {}

    def read(count):
        value = stream.read(count)
        if len(value) != count:
            raise ValueError('truncated FedMedCLIP FAM packet')
        return value

    def integer():
        return struct.unpack('>I', read(4))[0]

    while stream.tell() < len(stream.getbuffer()):
        name = read(integer()).decode('utf-8')
        if name not in template or name in result:
            raise ValueError(f'unknown or duplicate FAM key: {name}')
        ndim = integer()
        if ndim != template[name].ndim:
            raise ValueError(f'FAM dimension mismatch: {name}')
        shape = tuple(integer() for _ in range(ndim))
        if shape != tuple(template[name].shape):
            raise ValueError(f'FAM shape mismatch: {name}')
        data = np.frombuffer(read(template[name].numel() * 2), dtype=np.float16)
        tensor = torch.from_numpy(data.astype(np.float32).reshape(shape))
        if not torch.isfinite(tensor).all():
            raise ValueError(f'non-finite FAM payload: {name}')
        result[name] = tensor
    if set(result) != set(template):
        raise ValueError('missing FAM parameters, including mask thresholds')
    return result
