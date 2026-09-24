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
    # checkpoint_every changes disk I/O only; exclude it to allow existing resumes.
    fields = ('alg', 'model_name', 'root_dir', 'n_clients', 'seed', 'batch',
              'local_epochs', 'wk_iters', 'lr', 'weight_decay', 'lora_r',
              'lora_alpha', 'n_prompt', 'adapter_size', 'dat_alpha', 'dat_beta',
              'eval_every', 'patience',
              'min_train_rounds', 'min_delta', 'fp16', 'gradient_checkpointing',
              'max_new_tokens')
    metadata = {key: getattr(args, key, None) for key in fields}
    # These unused fields existed in every current method's saved fingerprint.
    # Keep their historical defaults ONLY here for checkpoint compatibility;
    # the retired algorithms/options are no longer exposed by the CLI/model.
    for key, default in {'n_prefix_tokens': 20, 'prompt_layer_list': None,
                         'fedselect_frac': .25, 'fedselect_probe': 2,
                         'surgical_n_layers': 8}.items():
        metadata[key] = getattr(args, key, default)
    metadata['slake_languages'] = 'all'
    if getattr(args, 'alg', None) == 'fedavg_vlm':
        from alg.fedavg_vlm import fullft_config
        metadata['fullft_recipe'] = fullft_config(args)
    if getattr(args, 'alg', None) == 'fedavglora_vlm':
        from alg.fedavglora_vlm import fedlora_config
        metadata['fedlora_recipe'] = fedlora_config(args)
    if getattr(args, 'alg', None) == 'fedsalora_vlm':
        from alg.fedsalora_vlm import fedsa_config
        metadata['fedsa_recipe'] = fedsa_config(args)
    if getattr(args, 'alg', None) == 'fedpego_vlm':
        from alg.fedpego_vlm import pego_config
        metadata['pego_recipe'] = pego_config(args)
    if getattr(args, 'alg', None) == 'promptfl_vlm':
        from alg.promptfl_vlm import promptfl_config
        metadata['promptfl_recipe'] = promptfl_config(args)
    if getattr(args, 'alg', None) == 'fedpgp_vlm':
        from alg.fedpgp_vlm import fedpgp_config
        metadata['fedpgp_recipe'] = fedpgp_config(args)
    if getattr(args, 'alg', None) == 'trip_vlm':
        from alg.trip_vlm import trip_config
        metadata['trip_recipe'] = trip_config(args)
    if getattr(args, 'alg', None) == 'feddat_vlm':
        from alg.feddat_vlm import feddat_config
        metadata['feddat_recipe'] = feddat_config(args)
    if getattr(args, 'alg', None) == 'c2a_vlm':
        from alg.c2a_vlm import c2a_config
        metadata['c2a_recipe'] = c2a_config(args)
    if getattr(args, 'alg', None) == 'fedsdaf_vlm':
        from alg.fedsdaf_vlm import fedsdaf_config
        metadata['fedsdaf_recipe'] = fedsdaf_config(args)
    if getattr(args, 'alg', None) == 'selectivelayer_vlm':
        from alg.selectivelayer_vlm import selective_config
        metadata['selective_recipe'] = selective_config(args)
    if getattr(args, 'alg', None) == 'subflot_vlm':
        from alg.subflot_vlm import subflot_config
        metadata['subflot_recipe'] = subflot_config(args)
    if getattr(args, 'alg', None) == 'spider_vlm':
        from alg.spider_vlm import spider_config
        metadata['spider_recipe'] = spider_config(args)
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
    if getattr(algclass.args, 'alg', None) == 'fedavg_vlm':
        from alg.fedavg_vlm import fullft_config
        state['fullft_recipe'] = fullft_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'fedavglora_vlm':
        from alg.fedavglora_vlm import fedlora_config
        state['fedlora_recipe'] = fedlora_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'fedsalora_vlm':
        from alg.fedsalora_vlm import fedsa_config
        state['fedsa_recipe'] = fedsa_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'fedpego_vlm':
        from alg.fedpego_vlm import pego_config
        state['pego_recipe'] = pego_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'promptfl_vlm':
        from alg.promptfl_vlm import promptfl_config
        state['promptfl_recipe'] = promptfl_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'fedpgp_vlm':
        from alg.fedpgp_vlm import fedpgp_config
        state['fedpgp_recipe'] = fedpgp_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'trip_vlm':
        from alg.trip_vlm import trip_config
        state['trip_recipe'] = trip_config(algclass.args)
        state['trip_router_state'] = algclass.router_state_dict()
    if getattr(algclass.args, 'alg', None) == 'feddat_vlm':
        from alg.feddat_vlm import feddat_config
        state['feddat_recipe'] = feddat_config(algclass.args)
        state['feddat_frozen_adapters'] = algclass.frozen_state_dict()
    if getattr(algclass.args, 'alg', None) == 'c2a_vlm':
        from alg.c2a_vlm import c2a_config
        state['c2a_recipe'] = c2a_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'fedsdaf_vlm':
        from alg.fedsdaf_vlm import fedsdaf_config
        state['fedsdaf_recipe'] = fedsdaf_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'selectivelayer_vlm':
        from alg.selectivelayer_vlm import selective_config
        state['selective_recipe'] = selective_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'subflot_vlm':
        from alg.subflot_vlm import subflot_config
        state['subflot_recipe'] = subflot_config(algclass.args)
    if getattr(algclass.args, 'alg', None) == 'spider_vlm':
        from alg.spider_vlm import spider_config
        state['spider_recipe'] = spider_config(algclass.args)
    training_state = getattr(algclass, 'training_state_dict', None)
    if training_state is not None:
        state['training_state'] = training_state()
    torch.save(state, save_path)


def load_vlm_checkpoint(algclass, save_path: str):
    """Restore adapter states from checkpoint."""
    if not os.path.exists(save_path):
        return None
    ckpt = torch.load(save_path, map_location='cpu', weights_only=False)
    if (getattr(algclass.args, 'alg', None) in ('fedavglora_vlm', 'fedsalora_vlm', 'fedpego_vlm', 'promptfl_vlm', 'fedpgp_vlm', 'trip_vlm', 'feddat_vlm', 'c2a_vlm', 'fedsdaf_vlm', 'selectivelayer_vlm', 'subflot_vlm', 'spider_vlm')
            and ckpt.get('experiment_fingerprint') != _fingerprint(algclass.args)):
        raise ValueError('incompatible VLM checkpoint recipe')
    if getattr(algclass.args, 'alg', None) == 'trip_vlm':
        algclass.load_router_state_dict(ckpt.get('trip_router_state'))
    if getattr(algclass.args, 'alg', None) == 'feddat_vlm':
        algclass.load_frozen_state_dict(ckpt.get('feddat_frozen_adapters'))
    if 'server_adapter' in ckpt:
        algclass.load_server_adapter(ckpt['server_adapter'])
    if 'client_adapters' in ckpt:
        for i, ad in enumerate(ckpt['client_adapters']):
            algclass.load_client_adapter(i, ad)
    return ckpt


def save_vlm_last_checkpoint(algclass, save_path, completed_round, best_val_mean,
                             best_tacc, best_no_improve, val_metrics=None):
    """Save resumable state even on rounds without validation.

    Current validation metrics are omitted on non-evaluation rounds; best score,
    patience, efficiency and method-specific training state remain recoverable.
    """
    extra = {
        'completed_round': completed_round,
        'round_index_base': 1,
        'best_val_mean': best_val_mean,
        'best_x_val': best_val_mean,
        'best_no_improve': best_no_improve,
        'early_stop_ref': getattr(algclass, 'early_stop_ref', None),
        'best_tacc': best_tacc,
        'efficiency': algclass.efficiency_snapshot(),
    }
    if val_metrics is not None:
        extra.update(val_metrics)
    save_vlm_checkpoint(algclass, _last_ckpt(save_path), extra=extra)


def evalandprint_vlm(args, algclass, train_loaders, val_loaders, test_loaders,
                     save_path, best_val_mean, best_tacc, a_iter, best_changed,
                     best_no_improve=0, save_latest=None):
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

    efficiency = algclass.efficiency_snapshot()
    patience = int(getattr(args, 'patience', 0) or 0)
    min_train_rounds = int(getattr(args, 'min_train_rounds', 0) or 0)
    should_stop = (patience > 0
                   and best_no_improve >= patience
                   and round_num >= min_train_rounds)
    if save_latest is None:
        save_latest = round_num % getattr(args, 'checkpoint_every', 10) == 0
    if save_latest or should_stop or round_num == getattr(args, 'iters', None):
        save_vlm_last_checkpoint(
            algclass, save_path, round_num, best_val_mean, best_tacc,
            best_no_improve, val_metrics={'G_val': g_val, 'P_val': p_val, 'X_val': x_val},
        )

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
    validate_training = getattr(algclass, 'validate_training_state', None)
    if validate_training is not None:
        validate_training(ckpt.get('training_state'))
    if getattr(algclass.args, 'alg', None) == 'trip_vlm':
        algclass.load_router_state_dict(ckpt.get('trip_router_state'))
    if getattr(algclass.args, 'alg', None) == 'feddat_vlm':
        algclass.load_frozen_state_dict(ckpt.get('feddat_frozen_adapters'))
    if 'server_adapter' in ckpt:
        algclass.load_server_adapter(ckpt['server_adapter'])
    if 'client_adapters' in ckpt:
        for i, ad in enumerate(ckpt['client_adapters']):
            algclass.load_client_adapter(i, ad)
    algclass.load_efficiency_state_dict(ckpt.get('efficiency'))
    restore_training = getattr(algclass, 'load_training_state_dict', None)
    if restore_training is not None:
        restore_training(ckpt['training_state'])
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
