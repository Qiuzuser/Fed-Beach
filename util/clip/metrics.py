"""ACC/BACC and macro OvR AUC from FP32 predictions on complete client sets."""
import math
import numpy as np
from sklearn.metrics import roc_auc_score
import torch
from torch.nn import functional as F
from util.clip.protocol import EVALUATION_METRICS, evaluation_metric


def macro_ovr_auc(labels, probabilities):
    """Equal mean of per-class ROC AUCs; undefined classes are reported explicitly."""
    labels, probabilities = np.asarray(labels), np.asarray(probabilities)
    if (labels.ndim != 1 or probabilities.ndim != 2 or not len(labels)
            or probabilities.shape[0] != len(labels) or probabilities.shape[1] < 2):
        raise ValueError('AUC requires labels and an N-by-C class probability matrix')
    classes = probabilities.shape[1]
    if (not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or (probabilities > 1).any() or not np.allclose(probabilities.sum(1), 1., atol=1e-6)
            or not np.issubdtype(labels.dtype, np.integer)
            or (labels < 0).any() or (labels >= classes).any()):
        raise ValueError('AUC requires finite normalized probabilities and valid integer labels')
    support = np.bincount(labels, minlength=classes)
    valid = (support > 0) & (support < len(labels))
    per_class = [float(roc_auc_score(labels == c, probabilities[:, c])) if valid[c] else None
                 for c in range(classes)]
    return {'auc': float(np.mean([v for v in per_class if v is not None])) if valid.any() else None,
            'per_class_auc': per_class,
            'auc_valid_classes': np.flatnonzero(valid).tolist(),
            'auc_undefined_classes': np.flatnonzero(~valid).tolist()}


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    classes = getattr(model, 'num_classes', 8)
    confusion = torch.zeros(classes,classes,dtype=torch.int64)
    loss_sum, samples = 0., 0
    auc_labels, auc_probabilities = [], []
    for images, labels in loader:
        images, labels = images.to(device, dtype=torch.float32), labels.to(device, dtype=torch.long)
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            logits = model(images)
            if logits.shape != (len(labels),classes) or not torch.isfinite(logits).all():
                raise ValueError('Evaluation needs finite logits for all dataset candidates')
            if (labels < 0).any() or (labels >= classes).any():
                raise ValueError('Evaluation labels outside dataset class range')
            loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
            auc_probabilities.append(logits.float().softmax(-1).cpu())
            auc_labels.append(labels.cpu())
        predictions = logits.argmax(-1)
        confusion += torch.bincount((labels*classes+predictions).cpu(), minlength=classes*classes).reshape(classes,classes)
        samples += len(labels)
    if not samples:
        raise ValueError('Evaluation requires a non-empty evaluation set')
    support = confusion.sum(1)
    present = support > 0
    recall = confusion.diag().double()/support.clamp_min(1)
    auc = macro_ovr_auc(torch.cat(auc_labels).numpy(), torch.cat(auc_probabilities).numpy())
    return {**auc, 'acc': float(confusion.diag().sum())/samples,
            'bacc': float(recall[present].mean()), 'loss': loss_sum/samples, 'images': samples,
            'support': support.tolist(), 'per_class_recall': [float(recall[i]) if present[i] else None for i in range(classes)],
            'confusion': confusion.tolist()}


def macro(scores, metric='bacc'):
    if not scores:
        raise ValueError('Client macro averaging requires visible clients')
    if metric not in EVALUATION_METRICS:
        raise ValueError(f'Unknown CLIP evaluation metric: {metric}')
    values = [s[metric] for s in scores.values()]
    if any(v is None or not math.isfinite(v) for v in values):
        raise ValueError(f'Cannot aggregate undefined {metric}; AUC requires at least two observed classes per client')
    return sum(values)/len(values)


def validate(method, loaders):
    metric = evaluation_metric(getattr(method, 'args', None))
    global_model = method.global_model()
    global_scores = {c:evaluate(global_model, loader, method.device) for c,loader in loaders.items()}
    personal = ({c:evaluate(method.personal_model(c), loader, method.device) for c,loader in loaders.items()}
                if method.has_private else global_scores)
    return {'evaluation_metric': metric,
            'G_val': macro(global_scores, metric), 'P_val': macro(personal, metric),
            'details': {'G_val': global_scores, 'P_val': personal}}


def test_capabilities(method, visible_test, unseen_test):
    metric = evaluation_metric(getattr(method, 'args', None))
    global_model = method.global_model()
    global_scores = {c:evaluate(global_model, loader, method.device) for c,loader in visible_test.items()}
    unseen = evaluate(global_model, unseen_test, method.device)
    personal = ({c:evaluate(method.personal_model(c), loader, method.device) for c,loader in visible_test.items()}
                if method.has_private else global_scores)
    g,p,u = macro(global_scores, metric),macro(personal, metric),macro({'unseen': unseen}, metric)
    return {'evaluation_metric':metric,'G':g,'P':p,'U':u,'O':(g+p+u)/3,
            'details':{'G_test':global_scores,'P_test':personal,'U':unseen}}
