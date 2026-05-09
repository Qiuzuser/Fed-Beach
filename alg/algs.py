from alg.fedavg import fedavg
from alg.fedprox import fedprox
from alg.fedbn import fedbn
from alg.base import base
from alg.fedap import fedap
from alg.metafed import metafed
from alg.fedavglora import fedavglora
from alg.fedsalora import fedsalora
from alg.ffalora import ffalora
from alg.promptfl import promptfl
from alg.fedotp import fedotp
from alg.fedapt import fedapt
from alg.fedclip import fedclip
from alg.facmic import facmic
from alg.clipadapter import clipadapter
from alg.lppp import lppp
from alg.bitfit import bitfit
from alg.lastkblocks import lastkblocks

ALGORITHMS = [
    'fedavg',
    'fedprox',
    'fedbn',
    'base',
    'fedap',
    'metafed',
    'fedavglora',
    'fedsalora',
    'ffalora',
    'promptfl',
    'fedotp',
    'fedapt',
    'fedclip',
    'facmic',
    'clipadapter',
    'lppp',
    'bitfit',
    'lastkblocks',
]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in globals():
        raise NotImplementedError(
            "Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]
