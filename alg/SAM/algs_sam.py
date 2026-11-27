from alg.SAM.fedavg_sam import FedAvgSAM
from alg.SAM.fedavgadapter_sam import FedAvgAdapterSAM
from alg.SAM.fedavglora_sam import FedAvgLoRASAM
from alg.SAM.fedpego_sam import FedPEGOSAM
from alg.SAM.fedpgp_sam import FedPGPSAM
from alg.SAM.fedsalora_sam import FedSALoRASAM
from alg.SAM.fedvpt_sam import FedVPTSAM
from alg.SAM.trip_sam import TRIPSAM
from alg.SAM.ditto_sam import DittoAdapterSAM
from alg.SAM.ditto_prompt_sam import DittoPromptSAM
from alg.SAM.feddgga_sam import FedDGGASAM
from alg.SAM.fedsdaf_sam import FedSDAFSAM
from alg.SAM.fedsav2_sam import FedSAv2SAM
from alg.SAM.fedavglateft_sam import FedAvgLateFTSAM
from alg.SAM.fedlastk_sam import FedLastKSAM
from alg.SAM.fedcac_sam import FedCACLateFTSAM
from alg.SAM.fedomg_sam import FedOMGLateFTSAM
from alg.SAM.fedspu_sam import FedSPUSAM
from alg.SAM.fedspider_sam import FedSPIDERSAM
from alg.SAM.fedavggps_sam import FedAvgGPSSAM

ALGORITHMS = {
    'fedavg_sam': FedAvgSAM,
    'fedavglora_sam': FedAvgLoRASAM,
    'fedsalora_sam': FedSALoRASAM,
    'fedpego_sam': FedPEGOSAM,
    'fedvpt_sam': FedVPTSAM,
    'ditto_prompt_sam': DittoPromptSAM,
    'trip_sam': TRIPSAM,
    'fedavgadapter_sam': FedAvgAdapterSAM,
    'ditto_sam': DittoAdapterSAM,
    'fedsdaf_sam': FedSDAFSAM,
    'fedlastk_sam': FedLastKSAM,
    'fedspu_sam': FedSPUSAM,
    'fedspider_sam': FedSPIDERSAM,
}

# Kept for explicit comparisons; current Prompt/Selective use Ditto/FedLastK.
COMPARISON_ALGORITHMS = {'fedpgp_sam': FedPGPSAM, 'fedavglateft_sam': FedAvgLateFTSAM,
                         'fedavggps_sam': FedAvgGPSSAM, 'feddgga_sam': FedDGGASAM}

# Explicit historical reruns remain loadable; these are not current methods.
LEGACY_ALGORITHMS = {
    'FedSAv2': FedSAv2SAM,
    'fedcac_sam': FedCACLateFTSAM,
    'fedomg_sam': FedOMGLateFTSAM,
}


def get_algorithm_class(name):
    registry = {**ALGORITHMS, **COMPARISON_ALGORITHMS, **LEGACY_ALGORITHMS}
    if name not in registry:
        raise NotImplementedError(f'SAM algorithm not found: {name}')
    return registry[name]
