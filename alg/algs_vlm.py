"""Algorithm registry for VLM federated experiments."""

from alg.zeroshot_vlm import zeroshot_vlm
from alg.fedavg_vlm import fedavg_vlm
from alg.fedavglora_vlm import fedavglora_vlm
from alg.fedsalora_vlm import fedsalora_vlm
from alg.ffalora_vlm import ffalora_vlm
from alg.promptfl_vlm import promptfl_vlm
from alg.fedpeptao_vlm import fedpeptao_vlm
from alg.bitfit_vlm import bitfit_vlm
from alg.llmadapter_vlm import llmadapter_vlm
from alg.feddat_vlm import feddat_vlm
from alg.surgicalft_vlm import surgicalft_vlm
from alg.fedselect_vlm import fedselect_vlm

VLM_ALGORITHMS = [
    'zeroshot_vlm',
    'fedavg_vlm',
    'fedavglora_vlm',
    'fedsalora_vlm',
    'ffalora_vlm',
    'promptfl_vlm',
    'fedpeptao_vlm',
    'bitfit_vlm',
    'llmadapter_vlm',
    'feddat_vlm',
    'surgicalft_vlm',
    'fedselect_vlm',
]

_REGISTRY = {
    'zeroshot_vlm':    zeroshot_vlm,
    'fedavg_vlm':      fedavg_vlm,
    'fedavglora_vlm':  fedavglora_vlm,
    'fedsalora_vlm':   fedsalora_vlm,
    'ffalora_vlm':     ffalora_vlm,
    'promptfl_vlm':    promptfl_vlm,
    'fedpeptao_vlm':   fedpeptao_vlm,
    'bitfit_vlm':      bitfit_vlm,
    'llmadapter_vlm':  llmadapter_vlm,
    'feddat_vlm':      feddat_vlm,
    'surgicalft_vlm':  surgicalft_vlm,
    'fedselect_vlm':   fedselect_vlm,
}


def get_vlm_algorithm(name: str):
    if name not in _REGISTRY:
        raise NotImplementedError(f'VLM algorithm not found: {name}. '
                                  f'Available: {VLM_ALGORITHMS}')
    return _REGISTRY[name]
