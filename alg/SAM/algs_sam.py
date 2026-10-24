from alg.SAM.fedavg_sam import FedAvgSAM
from alg.SAM.fedavgadapter_sam import FedAvgAdapterSAM
from alg.SAM.fedavglora_sam import FedAvgLoRASAM
from alg.SAM.fedpego_sam import FedPEGOSAM
from alg.SAM.fedpgp_sam import FedPGPSAM
from alg.SAM.fedsalora_sam import FedSALoRASAM
from alg.SAM.fedvpt_sam import FedVPTSAM
from alg.SAM.trip_sam import TRIPSAM
from alg.SAM.ditto_sam import DittoAdapterSAM
from alg.SAM.feddgga_sam import FedDGGASAM
from alg.SAM.fedsav2_sam import FedSAv2SAM
from alg.SAM.fedavglateft_sam import FedAvgLateFTSAM
from alg.SAM.fedcac_sam import FedCACLateFTSAM
from alg.SAM.fedomg_sam import FedOMGLateFTSAM
from alg.SAM.fedspu_sam import FedSPUSAM
from alg.SAM.fedavggps_sam import FedAvgGPSSAM

ALGORITHMS = {
    'fedavg_sam': FedAvgSAM,
    'fedavglora_sam': FedAvgLoRASAM,
    'fedsalora_sam': FedSALoRASAM,
    'fedpego_sam': FedPEGOSAM,
    'fedvpt_sam': FedVPTSAM,
    'fedpgp_sam': FedPGPSAM,
    'trip_sam': TRIPSAM,
    'fedavgadapter_sam': FedAvgAdapterSAM,
    'ditto_sam': DittoAdapterSAM,
    'feddgga_sam': FedDGGASAM,
    'fedavglateft_sam': FedAvgLateFTSAM,
    'fedspu_sam': FedSPUSAM,
    'fedavggps_sam': FedAvgGPSSAM,
}

# Explicit historical reruns remain loadable; these are not current methods.
LEGACY_ALGORITHMS = {
    'FedSAv2': FedSAv2SAM,
    'fedcac_sam': FedCACLateFTSAM,
    'fedomg_sam': FedOMGLateFTSAM,
}


def get_algorithm_class(name):
    registry = {**ALGORITHMS, **LEGACY_ALGORITHMS}
    if name not in registry:
        raise NotImplementedError(f'SAM algorithm not found: {name}')
    return registry[name]
