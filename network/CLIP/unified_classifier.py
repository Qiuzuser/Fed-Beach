"""Shared image classifier and equal-probability fusion for the CLIP benchmark."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from util.clip.protocol import CLASSIFIER_METHODS, seed_for


def dual_classification_loss(image_text_logits, classifier_logits, labels):
    """Two supervised class CEs, each with coefficient one (not BxB CLIP loss)."""
    image_text_ce = F.cross_entropy(image_text_logits, labels, weight=None,
                                   reduction='mean', label_smoothing=0.)
    classifier_ce = F.cross_entropy(classifier_logits, labels, weight=None,
                                   reduction='mean', label_smoothing=0.)
    total = image_text_ce + classifier_ce
    return total, dict(image_text_ce=image_text_ce, classifier_ce=classifier_ce, total=total)


class SharedClassifierMixin:
    def init_classifier(self, enabled, seed, backbone_name, dataset, width=None):
        self.classifier_head = None
        self.classifier_summary = None
        if not enabled:
            return
        if self.method not in CLASSIFIER_METHODS:
            raise ValueError(f'Shared classifier is not supported for {self.method}')
        # One independent stream aligns heads across all methods on a given
        # backbone/dataset without changing method or data initialization.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed_for(seed, 'classifier_head', backbone_name, dataset))
            if width is None:
                with torch.no_grad():
                    width = self.backbone.encode_text(self.class_tokens[:1], normalize=True).shape[-1]
            self.classifier_head = nn.Linear(width, self.num_classes).float()
        self.classifier_summary = {
            'type': 'Linear', 'input_features': width, 'classes': self.num_classes,
            'bias': True, 'input': 'L2_normalized_projected_image_features',
            'parameters': (width + 1) * self.num_classes,
            'trainable': True, 'ownership': 'shared_sample_weighted_FedAvg',
            'initialization': 'torch_Linear_default_independent_seed_stream',
            'image_text_loss_weight': 1., 'classifier_loss_weight': 1.,
            'prediction': 'equal_mean_of_branch_softmax_probabilities',
        }

    def classification_output(self, image_text_logits, image_features, return_branches=False):
        if self.classifier_head is None:
            if return_branches:
                raise ValueError('Separate branch logits require --classifier_head')
            return image_text_logits
        classifier_logits = self.classifier_head(image_features)
        if return_branches:
            return image_text_logits, classifier_logits
        # Native temperature and linear logits have different scales. Fuse
        # probabilities; log probabilities retain evaluator CE/argmax support.
        return torch.logaddexp(F.log_softmax(image_text_logits, dim=-1),
                               F.log_softmax(classifier_logits, dim=-1)) - math.log(2.)
