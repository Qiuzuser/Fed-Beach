from alg.CLIP.fedavg import fedavg
from alg.CLIP.fedavglora import fedavglora
from alg.CLIP.fedsalora import fedsalora
from alg.CLIP.fedpego import fedpego
from alg.CLIP.promptfl import promptfl
from alg.CLIP.fedclip import fedclip
from alg.CLIP.fedclipga import fedclipga
from alg.CLIP.lastkblocks import lastkblocks
from alg.CLIP.fedpgp import fedpgp
from alg.CLIP.fedmedclip import fedmedclip
from alg.CLIP.fedspu import fedspu
from alg.CLIP.tripclip import tripclip
from alg.CLIP.clipast import clipast

from util.clip.methods import CLIP_METHODS

ALGORITHMS = [row[0] for row in CLIP_METHODS]


def get_algorithm_class(algorithm_name):
    """Return the algorithm class with the given name."""
    if algorithm_name not in ALGORITHMS:
        raise NotImplementedError(
            "Algorithm not found: {}".format(algorithm_name))
    return globals()[algorithm_name]
