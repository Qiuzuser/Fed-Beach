"""Legacy non-Adapter registry; native Adapters use util.vlm.adapter_protocol."""

from alg.VLM.fedavg_vlm import fedavg_vlm
from alg.VLM.fedavglora_vlm import fedavglora_vlm
from alg.VLM.fedsalora_vlm import fedsalora_vlm
from alg.VLM.fedpego_vlm import fedpego_vlm
from alg.VLM.promptfl_vlm import promptfl_vlm
from alg.VLM.fedpgp_vlm import fedpgp_vlm
from alg.VLM.trip_vlm import trip_vlm
from alg.VLM.selectivelayer_vlm import selectivelayer_vlm
from alg.VLM.spider_vlm import spider_vlm

VLM_ALGORITHMS = [
    'fedavg_vlm',
    'fedavglora_vlm',
    'fedsalora_vlm',
    'fedpego_vlm',
    'promptfl_vlm',
    'fedpgp_vlm',
    'trip_vlm',
    'selectivelayer_vlm',
    'spider_vlm',
]

_REGISTRY = {
    'fedavg_vlm':      fedavg_vlm,
    'fedavglora_vlm':  fedavglora_vlm,
    'fedsalora_vlm':   fedsalora_vlm,
    'fedpego_vlm':     fedpego_vlm,
    'promptfl_vlm':    promptfl_vlm,
    'fedpgp_vlm':      fedpgp_vlm,
    'trip_vlm':        trip_vlm,
    'selectivelayer_vlm': selectivelayer_vlm,
    'spider_vlm':         spider_vlm,
}


def get_vlm_algorithm(name: str):
    if name not in _REGISTRY:
        raise NotImplementedError(f'VLM algorithm not found: {name}. '
                                  f'Available: {VLM_ALGORITHMS}')
    return _REGISTRY[name]
