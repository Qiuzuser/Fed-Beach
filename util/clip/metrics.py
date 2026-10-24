"""FP32, eight-candidate BACC with explicit class supports."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    confusion = torch.zeros(8,8,dtype=torch.int64)
    loss_sum, samples = 0., 0
    for images, labels in loader:
        images, labels = images.to(device, dtype=torch.float32), labels.to(device, dtype=torch.long)
        with torch.autocast(device_type=torch.device(device).type, enabled=False):
            logits = model(images)
            if logits.shape != (len(labels),8) or not torch.isfinite(logits).all():
                raise ValueError('Evaluation needs finite logits for all eight candidates')
            loss_sum += F.cross_entropy(logits, labels, reduction='sum').item()
        predictions = logits.argmax(-1)
        confusion += torch.bincount((labels*8+predictions).cpu(), minlength=64).reshape(8,8)
        samples += len(labels)
    if not samples:
        raise ValueError('BACC requires a non-empty evaluation set')
    support = confusion.sum(1)
    present = support > 0
    recall = confusion.diag().double()/support.clamp_min(1)
    return {'bacc': float(recall[present].mean()), 'loss': loss_sum/samples, 'images': samples,
            'support': support.tolist(), 'per_class_recall': [float(recall[i]) if present[i] else None for i in range(8)],
            'confusion': confusion.tolist()}


def macro(scores):
    if not scores:
        raise ValueError('Client macro averaging requires visible clients')
    return sum(s['bacc'] for s in scores.values())/len(scores)


def validate(method, loaders):
    global_model = method.global_model()
    global_scores = {c:evaluate(global_model, loader, method.device) for c,loader in loaders.items()}
    personal = ({c:evaluate(method.personal_model(c), loader, method.device) for c,loader in loaders.items()}
                if method.has_private else global_scores)
    return {'G_val': macro(global_scores), 'P_val': macro(personal),
            'details': {'G_val': global_scores, 'P_val': personal}}


def test_capabilities(method, visible_test, unseen_test):
    global_model = method.global_model()
    global_scores = {c:evaluate(global_model, loader, method.device) for c,loader in visible_test.items()}
    unseen = evaluate(global_model, unseen_test, method.device)
    personal = ({c:evaluate(method.personal_model(c), loader, method.device) for c,loader in visible_test.items()}
                if method.has_private else global_scores)
    g,p,u = macro(global_scores),macro(personal),unseen['bacc']
    return {'G':g,'P':p,'U':u,'O':(g+p+u)/3,
            'details':{'G_test':global_scores,'P_test':personal,'U':unseen}}
