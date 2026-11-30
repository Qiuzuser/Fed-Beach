"""
Training and evaluation functions for VLM federated experiments.

train_vlm  : one epoch of supervised VQA training (returns loss, acc)
eval_vlm   : evaluation with Open Recall / Closed Acc / QA-weighted All
"""

import torch
from util.vlm.answer_metrics import score_answer


# ─────────────────────── training ───────────────────────

def train_vlm(model, data_loader, optimizer, device, max_grad_norm: float = 1.0,
              max_steps: int = None, scheduler=None, error_if_nonfinite=False):
    """One pass through data_loader with gradient update.

    Parameters
    ----------
    model       : LLaVAMedModel (must be on `device` or use device_map)
    data_loader : yields (images, questions, answers) batches
    optimizer   : torch optimizer over trainable params
    device      : 'cuda' or 'cpu'

    Returns
    -------
    (mean_loss, 0.0)  – accuracy placeholder (computed separately in eval)
    """
    if getattr(model, 'mode', None) == 'prompt':
        model.set_prompt_training_mode()
    else:
        model.hf_model.train()
    total_loss = 0.0
    n_batches = 0

    for step, (images, questions, answers) in enumerate(data_loader):
        if max_steps is not None and step >= max_steps:
            break   # wk_iters = local steps per round
        optimizer.zero_grad()
        loss = model.forward_loss(images, questions, answers, device)
        if error_if_nonfinite and (loss is None or not torch.isfinite(loss).all()):
            raise FloatingPointError('Non-finite VLM training loss; round cannot be aggregated')
        if loss is None or (hasattr(loss, 'isnan') and loss.isnan()):
            continue
        loss.backward()
        # Gradient clipping (use model.parameters() to cover prompt_embeddings too)
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_grad_norm,
            error_if_nonfinite=error_if_nonfinite,
        )
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
        n_batches += 1

    mean_loss = total_loss / max(n_batches, 1)
    return mean_loss, 0.0   # acc placeholder – compute in eval_vlm


def eval_vlm(model, data_loader, device, max_new_tokens: int = 32,
             max_samples: int = None):
    """Generate answers and average the shared, type-specific VQA scores.

    Evaluation batches must carry (images, questions, answers, answer_types).
    Source labels include non-yes/no Closed questions and must be preserved.

    Returns
    -------
    (mean_loss, accuracy)
      mean_loss : average generation loss (perplexity proxy) – may be 0 if
                  computing full loss is too slow; use accuracy as main metric
      accuracy  : QA-weighted All score (Open Recall + Closed substring Acc)
    """
    model.hf_model.eval()
    score_sum = 0.
    total = 0
    total_loss = 0.0
    n_loss_batches = 0

    seen = 0
    with torch.no_grad():
        for batch in data_loader:
            if len(batch) != 4:
                raise ValueError('VLM evaluation requires answer_type metadata; use the typed evaluation loader')
            images, questions, answers, answer_types = batch
            if not (len(images) == len(questions) == len(answers) == len(answer_types)):
                raise ValueError('Inconsistent VLM evaluation batch lengths')
            if max_samples is not None and seen >= max_samples:
                break
            seen += len(images)
            # Compute loss (teacher-forcing)
            try:
                loss = model.forward_loss(images, questions, answers, device)
                if loss is not None and not loss.isnan():
                    total_loss += loss.item()
                    n_loss_batches += 1
            except Exception:
                pass

            # Generate and compare
            preds = model.generate_answers(images, questions, device,
                                           max_new_tokens=max_new_tokens)
            if len(preds) != len(answers):
                raise ValueError('VLM generation returned a different number of answers')
            for pred, gold, kind in zip(preds, answers, answer_types):
                score_sum += score_answer(pred, str(gold), kind)
                total += 1

    mean_loss = total_loss / max(n_loss_batches, 1)
    acc = score_sum / max(total, 1)
    return mean_loss, acc
