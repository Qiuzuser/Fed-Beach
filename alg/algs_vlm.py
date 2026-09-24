"""Algorithm registry for VLM federated experiments."""

from alg.fedavg_vlm import fedavg_vlm
from alg.fedavglora_vlm import fedavglora_vlm
from alg.fedsalora_vlm import fedsalora_vlm
from alg.fedpego_vlm import fedpego_vlm
from alg.promptfl_vlm import promptfl_vlm
from alg.fedpgp_vlm import fedpgp_vlm
from alg.trip_vlm import trip_vlm
from alg.feddat_vlm import feddat_vlm
from alg.c2a_vlm import c2a_vlm
from alg.fedsdaf_vlm import fedsdaf_vlm
from alg.selectivelayer_vlm import selectivelayer_vlm
from alg.subflot_vlm import subflot_vlm
from alg.spider_vlm import spider_vlm

VLM_ALGORITHMS = [
    'fedavg_vlm',
    'fedavglora_vlm',
    'fedsalora_vlm',
    'fedpego_vlm',
    'promptfl_vlm',
    'fedpgp_vlm',
    'trip_vlm',
    'feddat_vlm',
    'c2a_vlm',
    'fedsdaf_vlm',
    'selectivelayer_vlm',
    'subflot_vlm',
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
    'feddat_vlm':      feddat_vlm,
    'c2a_vlm':         c2a_vlm,
    'fedsdaf_vlm':     fedsdaf_vlm,
    'selectivelayer_vlm': selectivelayer_vlm,
    'subflot_vlm':        subflot_vlm,
    'spider_vlm':         spider_vlm,
}


def get_vlm_algorithm(name: str):
    if name not in _REGISTRY:
        raise NotImplementedError(f'VLM algorithm not found: {name}. '
                                  f'Available: {VLM_ALGORITHMS}')
    return _REGISTRY[name]
