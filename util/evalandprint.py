import csv
import os
import numpy as np
import torch


def _swap_text_features(model, client_label_names, client_idx, device):
    """Temporarily set server model's text_features to match a client's label space."""
    from util.modelsel import _build_text_features
    labels = client_label_names[client_idx]
    tf = _build_text_features(labels, device)
    old_tf = None
    if hasattr(model, 'text_features'):
        old_tf = model.text_features.clone()
        model.text_features = tf
    elif hasattr(model, 'text_weights'):
        old_tf = model.text_weights.clone()
        model.text_weights = tf.t()
    return old_tf


def _restore_text_features(model, old_tf):
    """Restore server model's original text_features."""
    if old_tf is None:
        return
    if hasattr(model, 'text_features'):
        model.text_features = old_tf
    elif hasattr(model, 'text_weights'):
        model.text_weights = old_tf


def _last_ckpt_path(SAVE_PATH):
    """Sibling path that always stores the latest round (resume anchor)."""
    if SAVE_PATH.endswith('.pth'):
        return SAVE_PATH[:-4] + '_last.pth'
    return SAVE_PATH + '_last.pth'


def _csv_path(SAVE_PATH):
    if SAVE_PATH.endswith('.pth'):
        return SAVE_PATH[:-4] + '_metrics.csv'
    return SAVE_PATH + '_metrics.csv'


def _collect_state(algclass, a_iter, best_acc, best_tacc, best_no_improve,
                   best_val_mean, extra=None):
    """Bundle full training state into a dict suitable for torch.save.

    Includes per-client model weights, server model, optimizer states, RNG
    states, current round, and book-keeping for early-stopping/resume.
    """
    state = {
        'current_round': a_iter,
        'best_acc': best_acc,
        'best_tacc_per_client': best_tacc,
        'best_no_improve': best_no_improve,
        'best_val_mean': best_val_mean,
        'rng_state': torch.get_rng_state(),
        'np_rng_state': np.random.get_state(),
    }
    if torch.cuda.is_available():
        state['cuda_rng_state'] = torch.cuda.get_rng_state_all()
    for i, tmodel in enumerate(algclass.client_model):
        state['client_model_' + str(i)] = tmodel.state_dict()
    state['server_model'] = algclass.server_model.state_dict()
    opts = getattr(algclass, 'optimizers', None)
    if opts is not None:
        state['optimizer_state_list'] = [
            (o.state_dict() if o is not None else None) for o in opts
        ]
    if extra:
        state.update(extra)
    return state


def load_resume(algclass, SAVE_PATH):
    """Load the *_last.pth checkpoint (if present) and restore full state.

    Returns a dict the training loop can use to continue, or None if no
    resumable checkpoint exists.
    """
    last_path = _last_ckpt_path(SAVE_PATH)
    if not os.path.exists(last_path):
        return None

    ckpt = torch.load(last_path, map_location='cpu', weights_only=False)

    # Model weights
    for i, tmodel in enumerate(algclass.client_model):
        key = 'client_model_' + str(i)
        if key in ckpt:
            tmodel.load_state_dict(ckpt[key])
    if 'server_model' in ckpt:
        algclass.server_model.load_state_dict(ckpt['server_model'])

    # Optimizer states
    opts = getattr(algclass, 'optimizers', None)
    opt_states = ckpt.get('optimizer_state_list')
    if opts is not None and opt_states is not None:
        for o, s in zip(opts, opt_states):
            if o is not None and s is not None:
                try:
                    o.load_state_dict(s)
                except Exception as e:
                    print(f' [resume] warn: optimizer load failed: {e}')

    # RNG
    try:
        if 'rng_state' in ckpt:
            torch.set_rng_state(ckpt['rng_state'])
        if 'np_rng_state' in ckpt:
            np.random.set_state(ckpt['np_rng_state'])
        if 'cuda_rng_state' in ckpt and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt['cuda_rng_state'])
    except Exception as e:
        print(f' [resume] warn: RNG restore failed: {e}')

    return {
        'start_iter': int(ckpt.get('current_round', -1)) + 1,
        'best_acc': ckpt.get('best_acc'),
        'best_tacc': ckpt.get('best_tacc_per_client'),
        'best_no_improve': int(ckpt.get('best_no_improve', 0)),
        'best_val_mean': ckpt.get('best_val_mean'),
    }


def evalandprint(args, algclass, train_loaders, val_loaders, test_loaders,
                 SAVE_PATH, best_acc, best_tacc, a_iter, best_changed,
                 best_no_improve=0, best_val_mean=None):
    """Evaluate, log a CSV row, save best/last checkpoints, and return
    early-stopping signal.

    Returns
    -------
    best_acc, best_tacc, best_changed : as before
    best_no_improve : int
        Number of consecutive evaluation calls without val improvement.
    best_val_mean : float
        Current running best mean val acc across trained clients.
    should_stop : bool
        True iff early stopping triggered (patience exceeded).
    """
    unseen_client = getattr(args, 'unseen_client', -1)
    trained_clients = [i for i in range(args.n_clients) if i != unseen_client]

    # ---- evaluation on training data ----
    train_losses, train_accs = [], []
    for client_idx in trained_clients:
        train_loss, train_acc = algclass.client_eval(
            client_idx, train_loaders[client_idx])
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        print(
            f' Site-{client_idx:02d} | Train Loss: {train_loss:.4f} | Train BAcc: {train_acc:.4f}')

    # ---- evaluation on valid data (only trained clients) ----
    val_acc_list = [None] * args.n_clients
    val_losses, val_accs = [], []
    for client_idx in trained_clients:
        val_loss, val_acc = algclass.client_eval(
            client_idx, val_loaders[client_idx])
        val_acc_list[client_idx] = val_acc
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        print(
            f' Site-{client_idx:02d} | Val Loss: {val_loss:.4f} | Val BAcc: {val_acc:.4f}')

    best_epoch = a_iter
    trained_val = [val_acc_list[i] for i in trained_clients]
    cur_val_mean = float(np.mean(trained_val))

    if best_val_mean is None:
        best_val_mean = float(np.mean([best_acc[i] for i in trained_clients]))

    if cur_val_mean > best_val_mean:
        for client_idx in trained_clients:
            best_acc[client_idx] = val_acc_list[client_idx]
        best_val_mean = cur_val_mean
        best_changed = True
        best_no_improve = 0
    else:
        best_no_improve += 1

    is_best_round = best_changed
    ag = ap = au = o_bar = None

    if best_changed:
        best_changed = False
        # A_P: per-client model test accuracy on trained clients
        for client_idx in trained_clients:
            _, test_acc = algclass.client_eval(
                client_idx, test_loaders[client_idx])
            print(
                f' Test site-{client_idx:02d} | Epoch:{best_epoch} | Test BAcc (A_P): {test_acc:.4f}')
            best_tacc[client_idx] = test_acc

        # A_G: server model on all trained clients' test sets
        server_acc_list = []
        client_label_names = getattr(args, 'client_label_names', None)
        for client_idx in trained_clients:
            if client_label_names is not None:
                old_tf = _swap_text_features(
                    algclass.server_model, client_label_names, client_idx, args.device)
            _, s_acc = algclass.server_eval(test_loaders[client_idx])
            if client_label_names is not None:
                _restore_text_features(algclass.server_model, old_tf)
            server_acc_list.append(s_acc)
        ag = float(np.mean(server_acc_list))
        print(f' A_G (server model avg over trained clients): {ag:.4f}')

        # A_U: server model on unseen client's ALL data
        au = None
        if unseen_client >= 0 and hasattr(args, 'unseen_data') and args.unseen_data is not None:
            if client_label_names is not None:
                old_tf = _swap_text_features(
                    algclass.server_model, client_label_names, unseen_client, args.device)
            _, au = algclass.server_eval(args.unseen_data)
            if client_label_names is not None:
                _restore_text_features(algclass.server_model, old_tf)
            print(f' A_U (server model on unseen client-{unseen_client:02d} ALL data): {au:.4f}')

        ap = float(np.mean([best_tacc[i] for i in trained_clients]))

        if au is not None:
            o_bar = float(np.mean([ag, ap, au]))
            print(f' O_bar (mean of A_G, A_P, A_U): {o_bar:.4f}')
        else:
            o_bar = float(np.mean([ag, ap]))
            print(f' O_bar (mean of A_G, A_P): {o_bar:.4f}')

        print(f' Saving the best checkpoint to {SAVE_PATH}')
        best_extra = {
            'best_epoch': best_epoch,
            'best_tacc': float(np.mean([best_tacc[i] for i in trained_clients])),
            'A_G': ag,
            'A_P': ap,
            'A_U': au,
            'O_bar': o_bar,
        }
        best_state = _collect_state(
            algclass, a_iter, best_acc, best_tacc,
            best_no_improve, best_val_mean, extra=best_extra,
        )
        torch.save(best_state, SAVE_PATH)

    # ---- always save a `_last.pth` resume anchor ----
    last_path = _last_ckpt_path(SAVE_PATH)
    last_state = _collect_state(
        algclass, a_iter, best_acc, best_tacc,
        best_no_improve, best_val_mean,
    )
    try:
        torch.save(last_state, last_path)
    except Exception as e:
        print(f' [resume] warn: failed to save last ckpt: {e}')

    # ---- append CSV row ----
    try:
        csv_path = _csv_path(SAVE_PATH)
        write_header = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='') as fcsv:
            writer = csv.writer(fcsv)
            if write_header:
                writer.writerow([
                    'round', 'train_loss_mean', 'train_acc_mean',
                    'val_loss_mean', 'val_acc_mean', 'is_best',
                    'A_G', 'A_P', 'A_U', 'O_bar',
                ])
            writer.writerow([
                a_iter,
                f'{np.mean(train_losses):.6f}' if train_losses else '',
                f'{np.mean(train_accs):.6f}' if train_accs else '',
                f'{np.mean(val_losses):.6f}' if val_losses else '',
                f'{np.mean(val_accs):.6f}' if val_accs else '',
                int(is_best_round),
                f'{ag:.6f}' if ag is not None else '',
                f'{ap:.6f}' if ap is not None else '',
                f'{au:.6f}' if au is not None else '',
                f'{o_bar:.6f}' if o_bar is not None else '',
            ])
    except Exception as e:
        print(f' [metrics-csv] warn: failed to log: {e}')

    # ---- early-stopping decision ----
    patience = int(getattr(args, 'patience', 0) or 0)
    should_stop = patience > 0 and best_no_improve >= patience
    if should_stop:
        print(f' [early-stop] no improvement for {best_no_improve} eval rounds '
              f'(patience={patience}); stopping at round {a_iter}.')

    return best_acc, best_tacc, best_changed, best_no_improve, best_val_mean, should_stop
