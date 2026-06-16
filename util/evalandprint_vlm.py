"""
VLM evaluation, CSV logging, and checkpoint management.

Mirrors util/evalandprint.py but adapted for:
  - 6 SLAKE clients all participating (no leave-one-out)
  - VQA-RAD as fixed unseen test set (A_U)
  - Adapter-based checkpointing (only trainable params saved)
"""

import csv
import os
import numpy as np
import torch

from util.train_vlm import eval_vlm

# Cap per-client val samples used for the early-stopping signal (keeps eval fast).
# A_G / A_P / A_U are still computed on the FULL test sets.
_VAL_EVAL_CAP = 60


def _last_ckpt(save_path: str) -> str:
    base = save_path[:-4] if save_path.endswith('.pth') else save_path
    return base + '_last.pth'


def _csv_path(save_path: str) -> str:
    base = save_path[:-4] if save_path.endswith('.pth') else save_path
    return base + '_metrics.csv'


def save_vlm_checkpoint(algclass, save_path: str, extra: dict = None):
    """Save adapter states of all client models and server model."""
    state = {
        'server_adapter': algclass.server_adapter_state(),
        'client_adapters': [algclass.client_adapter_state(i)
                            for i in range(algclass.args.n_clients)],
    }
    if extra:
        state.update(extra)
    torch.save(state, save_path)


def load_vlm_checkpoint(algclass, save_path: str):
    """Restore adapter states from checkpoint."""
    if not os.path.exists(save_path):
        return None
    ckpt = torch.load(save_path, map_location='cpu', weights_only=False)
    if 'server_adapter' in ckpt:
        algclass.load_server_adapter(ckpt['server_adapter'])
    if 'client_adapters' in ckpt:
        for i, ad in enumerate(ckpt['client_adapters']):
            algclass.load_client_adapter(i, ad)
    return ckpt


def evalandprint_vlm(args, algclass, train_loaders, val_loaders, test_loaders,
                     save_path, best_val_mean, best_tacc, a_iter, best_changed,
                     best_no_improve=0):
    """
    Evaluate all clients + VQA-RAD unseen set. Log CSV. Save checkpoints.

    Returns
    -------
    best_val_mean, best_tacc, best_changed, best_no_improve, best_val_mean, should_stop
    """
    device = args.device
    n_clients = args.n_clients

    # ── val evaluation ──
    val_accs = []
    for cid in range(n_clients):
        if val_loaders[cid] is None:
            continue
        val_loss, val_acc = algclass.client_eval(cid, val_loaders[cid],
                                                 max_samples=_VAL_EVAL_CAP)
        val_accs.append(val_acc)
        print(f' C{cid:02d} | Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f}')

    cur_val_mean = float(np.mean(val_accs)) if val_accs else 0.0

    min_delta = float(getattr(args, 'min_delta', 0.0) or 0.0)
    improved = cur_val_mean > (best_val_mean or 0.0) + min_delta
    if improved:
        best_val_mean = cur_val_mean
        best_no_improve = 0
        best_changed = True
    else:
        best_no_improve += 1

    ag = ap = au = o_bar = None

    if best_changed:
        best_changed = False

        # A_G: server model on all clients' test sets
        server_accs = []
        for cid in range(n_clients):
            if test_loaders[cid] is None:
                continue
            _, s_acc = algclass.server_eval(test_loaders[cid])
            server_accs.append(s_acc)
        ag = float(np.mean(server_accs))
        print(f' A_G (server on SLAKE test): {ag:.4f}')

        # A_P: per-client model on own test set
        client_accs = []
        for cid in range(n_clients):
            if test_loaders[cid] is None:
                continue
            _, c_acc = algclass.client_eval(cid, test_loaders[cid])
            client_accs.append(c_acc)
            best_tacc[cid] = c_acc
        ap = float(np.mean(client_accs))
        print(f' A_P (per-client avg): {ap:.4f}')

        # A_U: server model on VQA-RAD
        au = None
        unseen = getattr(args, 'unseen_data', None)
        if unseen is not None:
            _, au = algclass.server_eval(unseen)
            print(f' A_U (server on VQA-RAD): {au:.4f}')

        if au is not None:
            o_bar = float(np.mean([ag, ap, au]))
        else:
            o_bar = float(np.mean([ag, ap]))
        print(f' O_bar: {o_bar:.4f}')

        # Save best checkpoint
        extra = {
            'best_epoch': a_iter, 'A_G': ag, 'A_P': ap,
            'A_U': au, 'O_bar': o_bar,
        }
        save_vlm_checkpoint(algclass, save_path, extra=extra)
        print(f' Saved best checkpoint → {save_path}')

    # ── always save last checkpoint (for resume) ──
    last = _last_ckpt(save_path)
    last_extra = {
        'current_round': a_iter,
        'best_val_mean': best_val_mean,
        'best_no_improve': best_no_improve,
        'best_tacc': best_tacc,
    }
    save_vlm_checkpoint(algclass, last, extra=last_extra)

    # ── CSV logging ──
    csv_p = _csv_path(save_path)
    write_header = not os.path.exists(csv_p)
    try:
        with open(csv_p, 'a', newline='') as f:
            w = csv.writer(f)
            if write_header:
                w.writerow(['round', 'val_acc_mean', 'is_best',
                             'A_G', 'A_P', 'A_U', 'O_bar'])
            w.writerow([
                a_iter,
                f'{cur_val_mean:.6f}',
                int(ag is not None),
                f'{ag:.6f}' if ag is not None else '',
                f'{ap:.6f}' if ap is not None else '',
                f'{au:.6f}' if au is not None else '',
                f'{o_bar:.6f}' if o_bar is not None else '',
            ])
    except Exception as e:
        print(f' [csv] warn: {e}')

    # ── early stopping ──
    patience = int(getattr(args, 'patience', 0) or 0)
    should_stop = patience > 0 and best_no_improve >= patience
    if should_stop:
        print(f' [early-stop] no improvement for {best_no_improve} evals '
              f'(patience={patience})')

    return best_val_mean, best_tacc, best_changed, best_no_improve, best_val_mean, should_stop


def load_vlm_resume(algclass, save_path: str):
    """Try to resume from last checkpoint. Returns dict or None."""
    last = _last_ckpt(save_path)
    if not os.path.exists(last):
        return None
    ckpt = torch.load(last, map_location='cpu', weights_only=False)
    if 'server_adapter' in ckpt:
        algclass.load_server_adapter(ckpt['server_adapter'])
    if 'client_adapters' in ckpt:
        for i, ad in enumerate(ckpt['client_adapters']):
            algclass.load_client_adapter(i, ad)
    return {
        'start_iter': int(ckpt.get('current_round', -1)) + 1,
        'best_val_mean': ckpt.get('best_val_mean', None),
        'best_no_improve': int(ckpt.get('best_no_improve', 0)),
        'best_tacc': ckpt.get('best_tacc', {}),
    }
