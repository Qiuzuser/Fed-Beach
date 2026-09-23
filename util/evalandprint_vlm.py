"""
VLM evaluation, CSV logging, and checkpoint management.

Mirrors util/evalandprint.py but adapted for:
  - 6 SLAKE clients all participating (no leave-one-out)
  - VQA-RAD as fixed unseen test set (A_U)
  - Adapter-based checkpointing (only trainable params saved)
  - Full validation G/P evaluation for checkpoint selection
"""

import csv
import hashlib
import json
import os
import numpy as np
import torch
from util.benchmark_protocol import PROTOCOL_VERSION, update_selection


def _fingerprint(args):
    fields = ('alg', 'model_name', 'root_dir', 'n_clients', 'seed', 'batch',
              'local_epochs', 'wk_iters', 'lr', 'weight_decay', 'lora_r',
              'lora_alpha', 'n_prompt', 'n_prefix_tokens', 'prompt_layer_list',
              'adapter_size', 'dat_alpha', 'dat_beta', 'fedselect_frac',
              'fedselect_probe', 'surgical_n_layers', 'eval_every', 'patience',
              'min_train_rounds', 'min_delta', 'fp16', 'gradient_checkpointing',
              'max_new_tokens')
    metadata = {key: getattr(args, key, None) for key in fields}
    metadata['slake_languages'] = 'all'
    encoded = json.dumps(metadata, sort_keys=True, allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _last_ckpt(save_path: str) -> str:
    base = save_path[:-4] if save_path.endswith('.pth') else save_path
    return base + '_last.pth'


def _csv_path(save_path: str) -> str:
    base = save_path[:-4] if save_path.endswith('.pth') else save_path
    return base + '_metrics.csv'


def save_vlm_checkpoint(algclass, save_path: str, extra: dict = None):
    """Save adapter states of all client models and server model."""
    state = {
        'protocol_version': PROTOCOL_VERSION,
        'experiment_fingerprint': _fingerprint(algclass.args),
        'early_stop_ref': getattr(algclass, 'early_stop_ref', None),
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
    """Evaluate validation X, checkpoint improvements, and log metrics."""
    n_clients = args.n_clients
    round_num = a_iter + 1

    prepare = getattr(algclass, 'prepare_global_evaluation', None)
    if prepare is not None:
        prepare()

    global_val_accs = []
    personal_val_accs = []
    for cid in range(n_clients):
        if val_loaders[cid] is None:
            continue
        global_val_loss, global_val_acc = algclass.server_eval(val_loaders[cid])
        personal_val_loss, personal_val_acc = algclass.client_eval(
            cid, val_loaders[cid])
        global_val_accs.append(global_val_acc)
        personal_val_accs.append(personal_val_acc)
        print(f' C{cid:02d} | G_Val Loss: {global_val_loss:.4f} '
              f'| G_Val Acc: {global_val_acc:.4f} '
              f'| P_Val Loss: {personal_val_loss:.4f} '
              f'| P_Val Acc: {personal_val_acc:.4f}')

    if len(global_val_accs) != n_clients:
        raise ValueError('X requires validation scores for every visible client')
    g_val = float(np.mean(global_val_accs))
    p_val = float(np.mean(personal_val_accs))
    x_val = (g_val + p_val) / 2.0
    print(f' G_Val={g_val:.4f}  P_Val={p_val:.4f}  X_Val={x_val:.4f}')

    min_delta = float(getattr(args, 'min_delta', 0.0) or 0.0)
    best_val_mean, algclass.early_stop_ref, best_no_improve, improved = (
        update_selection(x_val, best_val_mean,
                         getattr(algclass, 'early_stop_ref', None),
                         best_no_improve, min_delta))

    ag = ap = au = o_bar = None

    if improved:
        server_accs = []
        for cid in range(n_clients):
            if test_loaders[cid] is None:
                continue
            _, s_acc = algclass.server_eval(test_loaders[cid])
            server_accs.append(s_acc)
        ag = float(np.mean(server_accs))
        print(f' A_G (server on SLAKE test): {ag:.4f}')

        client_accs = []
        for cid in range(n_clients):
            if test_loaders[cid] is None:
                continue
            _, c_acc = algclass.client_eval(cid, test_loaders[cid])
            client_accs.append(c_acc)
            best_tacc[cid] = c_acc
        ap = float(np.mean(client_accs))
        print(f' A_P (per-client avg): {ap:.4f}')

        unseen = getattr(args, 'unseen_data', None)
        if unseen is not None:
            _, au = algclass.server_eval(unseen)
            print(f' A_U (server on VQA-RAD): {au:.4f}')

        if au is not None:
            o_bar = float(np.mean([ag, ap, au]))
        else:
            o_bar = float(np.mean([ag, ap]))
        print(f' O_bar: {o_bar:.4f}')

        extra = {
            'best_round': round_num,
            'round_index_base': 1,
            'G_val': g_val,
            'P_val': p_val,
            'X_val': x_val,
            'best_val_mean': best_val_mean,
            'A_G': ag,
            'A_P': ap,
            'A_U': au,
            'O_bar': o_bar,
            'efficiency': algclass.efficiency_snapshot(),
        }
        save_vlm_checkpoint(algclass, save_path, extra=extra)
        print(f' Saved best checkpoint → {save_path}')

    last = _last_ckpt(save_path)
    efficiency = algclass.efficiency_snapshot()
    last_extra = {
        'completed_round': round_num,
        'round_index_base': 1,
        'G_val': g_val,
        'P_val': p_val,
        'X_val': x_val,
        'best_val_mean': best_val_mean,
        'best_x_val': best_val_mean,
        'best_no_improve': best_no_improve,
        'early_stop_ref': algclass.early_stop_ref,
        'best_tacc': best_tacc,
        'efficiency': efficiency,
    }
    save_vlm_checkpoint(algclass, last, extra=last_extra)

    csv_p = _csv_path(save_path)
    write_header = not os.path.exists(csv_p)
    client_peaks = efficiency['client_peak_memory_bytes']
    peak_columns = [f'peak_memory_C{cid}_bytes'
                    for cid in range(len(client_peaks))]
    try:
        with open(csv_p, 'a', newline='') as f:
            w = csv.writer(f)
            if write_header:
                w.writerow([
                    'round', 'G_val', 'P_val', 'X_val', 'val_acc_mean',
                    'is_best', 'A_G', 'A_P', 'A_U', 'O_bar',
                    'early_stop_ref', 'bad_evaluations',
                    'trainable_params', 'trainable_percentage',
                    'total_params', 'global_params', 'private_params',
                    'upload_bytes', 'download_bytes', 'communication_bytes',
                    'peak_memory_bytes', *peak_columns,
                ])
            w.writerow([
                round_num,
                f'{g_val:.6f}',
                f'{p_val:.6f}',
                f'{x_val:.6f}',
                f'{x_val:.6f}',
                int(improved),
                f'{ag:.6f}' if ag is not None else '',
                f'{ap:.6f}' if ap is not None else '',
                f'{au:.6f}' if au is not None else '',
                f'{o_bar:.6f}' if o_bar is not None else '',
                f'{algclass.early_stop_ref:.8f}', best_no_improve,
                efficiency['trainable_params'],
                f'{efficiency["trainable_percentage"]:.8f}',
                efficiency['total_params'],
                efficiency['global_params'],
                efficiency['private_params'],
                efficiency['upload_bytes'],
                efficiency['download_bytes'],
                efficiency['communication_bytes'],
                efficiency['peak_memory_bytes'],
                *client_peaks,
            ])
    except Exception as e:
        print(f' [csv] warn: {e}')

    patience = int(getattr(args, 'patience', 0) or 0)
    min_train_rounds = int(getattr(args, 'min_train_rounds', 0) or 0)
    should_stop = (patience > 0
                   and best_no_improve >= patience
                   and round_num >= min_train_rounds)
    if should_stop:
        print(f' [early-stop] no improvement for {best_no_improve} evals '
              f'(patience={patience}, completed_rounds={round_num})')

    return (best_val_mean, best_tacc, False, best_no_improve,
            best_val_mean, should_stop)


def load_vlm_resume(algclass, save_path: str):
    """Try to resume from last checkpoint. Returns dict or None."""
    last = _last_ckpt(save_path)
    if not os.path.exists(last):
        return None
    ckpt = torch.load(last, map_location='cpu', weights_only=False)
    if (ckpt.get('protocol_version') != PROTOCOL_VERSION
            or ckpt.get('experiment_fingerprint') != _fingerprint(algclass.args)
            or 'early_stop_ref' not in ckpt):
        raise ValueError('incompatible VLM resume checkpoint; use a new output directory')
    if 'server_adapter' in ckpt:
        algclass.load_server_adapter(ckpt['server_adapter'])
    if 'client_adapters' in ckpt:
        for i, ad in enumerate(ckpt['client_adapters']):
            algclass.load_client_adapter(i, ad)
    algclass.load_efficiency_state_dict(ckpt.get('efficiency'))
    algclass.early_stop_ref = ckpt['early_stop_ref']
    if 'completed_round' in ckpt:
        start_iter = int(ckpt['completed_round'])
    else:
        start_iter = int(ckpt.get('current_round', -1)) + 1
    return {
        'start_iter': start_iter,
        'best_val_mean': ckpt.get(
            'best_x_val', ckpt.get('best_val_mean', None)),
        'best_no_improve': int(ckpt.get('best_no_improve', 0)),
        'best_tacc': ckpt.get('best_tacc', {}),
    }
