from alg.fedavg import fedavg
from alg.fedavglora import fedavglora
from alg.fedsalora import fedsalora
from alg.fedpego import fedpego
from alg.promptfl import promptfl
from alg.fedclip import fedclip
from alg.clipadapter import clipadapter
from alg.lastkblocks import lastkblocks
from alg.fedpgp import fedpgp
from alg.fedmedclip import fedmedclip
from alg.fedselect import fedselect
from alg.tripclip import tripclip
from alg.clipast import clipast

from util.clip_methods import CLIP_METHODS

ALGORITHMS = [row[0] for row in CLIP_METHODS]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in ALGORITHMS:
        raise NotImplementedError(
            "Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]
