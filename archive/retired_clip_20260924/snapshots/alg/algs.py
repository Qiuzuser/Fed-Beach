from alg.fedavg import fedavg
from alg.fedprox import fedprox
from alg.fedbn import fedbn
from alg.base import base
from alg.fedap import fedap
from alg.metafed import metafed
from alg.fedavglora import fedavglora, fedavglora_r16
from alg.fedsalora import fedsalora
from alg.fedpego import fedpego
from alg.ffalora import ffalora
from alg.promptfl import promptfl
from alg.fedotp import fedotp
from alg.fedapt import fedapt
from alg.fedclip import fedclip
from alg.facmic import facmic
from alg.clipadapter import clipadapter
from alg.faaclip import faaclip
from alg.lppp import lppp
from alg.bitfit import bitfit
from alg.lastkblocks import lastkblocks
from alg.zeroshot import zeroshot
from alg.fedpgp import fedpgp
from alg.fedmedclip import fedmedclip, fedmedclip_full, fedmedclip_fam_only
from alg.fedselect import fedselect
from alg.surgicalft import surgicalft
from alg.fedtpg import fedtpg
from alg.tripclip import tripclip
from alg.clipast import clipast

ALGORITHMS = [
    'fedavg',
    'fedprox',
    'fedbn',
    'base',
    'fedap',
    'metafed',
    'fedavglora',
    'fedavglora_r16',
    'fedsalora',
    'fedpego',
    'ffalora',
    'promptfl',
    'fedotp',
    'fedapt',
    'fedclip',
    'facmic',
    'clipadapter',
    'faaclip',
    'lppp',
    'bitfit',
    'lastkblocks',
    'zeroshot',
    'fedpgp',
    'fedmedclip',
    'fedmedclip_full',
    'fedmedclip_fam_only',
    'fedselect',
    'surgicalft',
    'fedtpg',
    'tripclip',
    'clipast',
]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError(
            "Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]
