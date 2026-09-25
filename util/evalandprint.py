import copy
import csv
import hashlib
import json
import os
import random
from collections.abc import Mapping

import numpy as np
import torch


from util.benchmark_protocol import PROTOCOL_VERSION, update_selection
_DUAL_TOWER_STRUCTURE_VERSION = 2
_DUAL_TOWER_MODELS = {
    'biomedclip', 'biomedclip_lora', 'biomedclip_pego',
}
_SELECTION_ATTRIBUTES = (
    'client_masks',
    'client_masks_for_agg',
    'client_sd_prev',
    'selected_clients',
    'selection_state',
    'csort',
)
_MODEL_HYPERPARAMETERS = (
    'lora_r', 'lora_alpha', 'last_k', 'n_ctx', 'n_ctx_local', 'ctx_init',
    'lam_ot', 'ot_eps', 'ot_iters', 'apt_heads', 'd_ctx', 'prompt_depth',
    'bottleneck', 'fedpgp_mu', 'fedpgp_temp', 'tune_option', 'n_blocks',
    'auto_tune', 'n_auto_batches',
)
_ALGORITHM_HYPERPARAMETERS = (
    'la_epochs', 'prune_percent', 'prune_target', 'lth_epoch_iters',
)
_OPTIMIZER_HYPERPARAMETERS = (
    'lr', 'weight_decay', 'lr_mlp', 'momentum', 'beta1', 'beta2', 'eps',
)


def _experiment_metadata(args):
    """Return the deterministic configuration bound to a resume checkpoint."""
    def values(names):
        # Retired, unused CLI flags remain in the v3 fingerprint at their old
        # defaults so cleanup alone does not invalidate retained-method runs.
        legacy_defaults = dict(n_ctx_local=8, lam_ot=.1, ot_eps=.1, ot_iters=50,
                               apt_heads=4, d_ctx=1, prompt_depth=0,
                               tune_option='last_n', n_blocks=4, auto_tune='none', n_auto_batches=5)
        return {name: getattr(args, name, legacy_defaults.get(name)) for name in names}

    model_name = getattr(args, 'model', None)
    identity = {
        'algorithm': getattr(args, 'alg', None),
        'model': model_name,
        'dataset': getattr(args, 'dataset', None),
        'unseen_client': getattr(args, 'unseen_client', None),
        'seed': getattr(args, 'seed', None),
        'n_clients': getattr(args, 'n_clients', None),
        'num_classes': getattr(args, 'num_classes', None),
    }
    if model_name in _DUAL_TOWER_MODELS:
        identity['model_structure_version'] = _DUAL_TOWER_STRUCTURE_VERSION
    split_protocol = getattr(args, 'dataset_split_protocol', None)
    if split_protocol is not None:
        identity['dataset_split_protocol'] = split_protocol
    split_fingerprint = getattr(args, 'dataset_split_fingerprint', None)
    if split_fingerprint is not None:
        identity['dataset_split_fingerprint'] = split_fingerprint
    if getattr(args, 'dataset', None) == 'fed_covidxr':
        identity['covidxr_labels'] = getattr(args, 'client_label_names', None)
        identity['covidxr_global_labels'] = getattr(args, 'global_label_names', None)
        identity['covidxr_allow_qu_unidentified'] = getattr(args, 'covidxr_allow_qu_unidentified', False)
    if (getattr(args, 'dataset', None) == 'fed_isic2019'
            and getattr(args, 'label_names', None) is not None):
        identity['label_names'] = list(args.label_names)
    if getattr(args, 'record_details', False):
        identity['test_every_evaluation'] = True
    if getattr(args, 'alg', None) == 'fedavglora':
        # Prevent old SGD / alpha-r / uniform-weight runs from resuming as the
        # official CLIP-LoRA recipe, even if tensor shapes happen to match.
        identity['clip_lora_recipe'] = {
            'version': 1, 'optimizer': 'AdamW', 'betas': [0.9, 0.999],
            'eps': 1e-8, 'scaling': 'alpha/sqrt(r)',
            'dropout': getattr(args, 'lora_dropout', 0.25),
            'logit_multiplier': 100.0, 'aggregation': 'train_sample_weighted_A_B',
            'scheduler': 'cosine_per_local_optimizer_step',
            'eta_min': getattr(args, 'lora_eta_min', 1e-6),
            'schedule_rounds': getattr(args, 'iters', None),
            'train_transform': 'official_clip_lora_random_resized_crop_224_v1',
        }
    if getattr(args, 'alg', None) == 'clipadapter':
        identity['clip_adapter_recipe'] = {
            'version': 1, 'source': 'gaopengcuhk/CLIP-Adapter@08d07f8',
            'recipe_source': 'paper_arxiv_2110.04544v2_LR_plus_referenced_CoOp_RN50_config',
            'trainable': 'visual_output_two_bias_free_matrices_with_two_ReLUs',
            'ratio': getattr(args, 'adapter_ratio', .2),
            'reduction': getattr(args, 'adapter_reduction', 4),
            'blend': 'raw_image_features_then_L2_normalize',
            'classifier': 'cached_frozen_eval_text_a_photo_of_a_name',
            'backbone_mode': 'eval', 'logit_scale': 'frozen_pretrained',
            'loss': 'class_cross_entropy', 'optimizer': 'SGD',
            'momentum': .9, 'dampening': 0., 'nesterov': False,
            'optimizer_state': 'per_client_persistent',
            'scheduler': 'one_constant_warmup_local_epoch_then_cosine_recount',
            'warmup_lr': 1e-5, 'eta_min': 0., 'schedule_rounds': getattr(args, 'iters', None),
            'aggregation': 'visible_train_sample_weighted_adapter_only',
            'communication': 'FP32_adapter_matrices_upload_and_download',
            'train_sample_counts': getattr(args, 'clipadapter_train_sample_counts', None),
            'train_transform': 'CoOp_random_resized_crop_224_bicubic_flip_CLIP_normalize',
            'eval_transform': 'CoOp_short_edge_resize_224_bicubic_center_crop_CLIP_normalize',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
        }
    if getattr(args, 'alg', None) == 'clipast':
        identity['clip_ast_recipe'] = {
            'version': 1, 'source': 'uyzhang/CLIP-AST@7c73f39',
            'scope': 'both_towers_original_transformer_parameters_16_tensors_per_block',
            'selection': 'mean_inverse_sqrt_uncorrected_AdamW_second_moment_plus_1e-4',
            'score_aggregation': 'visible_train_sample_weighted_scalar_scores',
            'top_k': args.ast_top_k, 'search_epochs': args.ast_search_epochs,
            'reset_after_search': 'pretrained_weights_and_fresh_optimizer',
            'stage2_seed': 'reset_to_run_seed_after_search',
            'optimizer': 'AdamW', 'betas': [.9, .999], 'eps': 1e-4,
            'optimizer_state': 'per_client_persistent_after_search',
            'scheduler': 'cosine_per_local_optimizer_step', 'eta_min': 0.,
            'schedule_rounds': args.iters, 'logit_multiplier': 100.,
            'image_weight': args.ast_image_weight, 'text_weight': args.ast_text_weight,
            'logit_weight': args.ast_logit_weight, 'KL_reduction': 'sum_divided_by_B_times_C',
            'train_sample_counts': getattr(args, 'ast_train_sample_counts', None),
            'loader_lengths': getattr(args, 'ast_loader_lengths', None),
            'teacher': 'frozen_pretrained_eval', 'student_mode': 'train',
            'train_transform': 'random_resized_crop_224_scale_0.5_1_bicubic_flip_CLIP_normalize',
            'eval_transform': 'short_edge_resize_224_bicubic_center_crop_CLIP_normalize',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
        }
    if getattr(args, 'alg', None) == 'tripclip':
        identity['clip_trip_recipe'] = {
            'version': 1, 'optimizer': 'AdamW_reset_each_round', 'betas': [.9, .98], 'eps': 1e-7,
            'lr_gamma': args.trip_gamma, 'warmup': None,
            'experts': args.trip_experts, 'n_ctx_per_expert': args.n_ctx,
            'capacity_train': args.trip_capacity_train, 'capacity_infer': args.trip_capacity_infer,
            'cluster_iters': args.trip_cluster_iters, 'cluster_eta': 1e-4, 'cluster_tol': 1e-4,
            'text_chunk': args.trip_text_chunk, 'route_cache_size': args.trip_route_cache,
            'cpu_thread_limit': args.trip_cpu_threads,
            'routing': 'deterministic_per_image_cls_and_patch_pre_norm_tokens_fp32_v1',
            'keys': 'fixed_orthogonal_seeded', 'backbone_mode': 'eval',
            'teacher': 'official_60_raw_template_features_mean_then_normalize',
            'anchor': args.trip_anchor, 'temperature': 1.,
            'loss': 'classification_CE_plus_teacher_to_student_soft_CE',
            'aggregation': 'visible_train_sample_weighted_each_expert', 'evaluation_model': 'raw_broadcast',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
            'all_split_transform': 'official_clip_resize_center_crop_224_v1',
        }
    if getattr(args, 'alg', None) == 'fedclip':
        # Tensor shapes did not change, but old class-CE/stochastic-text runs
        # must not resume under the corrected contrastive training recipe.
        identity['clip_fedclip_recipe'] = {
            'version': 1, 'loss': 'symmetric_batch_image_text_CE_with_duplicate_texts',
            'singleton_batches': 'skip', 'optimizer': 'Adam_reset_each_round',
            'betas': [.9, .98], 'eps': 1e-6,
            'weight_decay': getattr(args, 'weight_decay', .2), 'scheduler': None,
            'text_features': 'cached_frozen_eval', 'visual_mode': 'eval',
            'aggregation': 'uniform_visible_clients_image_adapter',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
        }
    if getattr(args, 'alg', None) == 'fedselect':
        identity['clip_fedselect_recipe'] = {
            'version': 1, 'source': 'lapisrocks/fedselect@0949f8a',
            'trainable': 'original_visual_blocks_all_parameters_including_block_norms',
            'classifier': 'cached_frozen_eval_text_a_photo_of_a_name',
            'optimizer': 'MaskLocalAltSGD', 'momentum': 0., 'weight_decay': 0.,
            'optimizer_reset': 'each_round_start_private', 'scheduler': None,
            'local_alt': 'full_private_pass_then_full_shared_pass',
            'actual_data_passes_per_round': 2 * getattr(args, 'la_epochs', 1),
            'gradient_clipping': 3.5 if getattr(args, 'fedselect_clip_grad', False) else None,
            'selection': 'per_weight_numpy_percentile_ties_included_pre_update_soft_bound',
            'bias_masks': 'always_shared', 'mask_schedule': 'zero_based_nonzero_round_mod_interval',
            'aggregation_mask': 'pre_promotion', 'aggregation': 'uniform_per_shared_coordinate_visible_only',
            'global_unshared_fill': 'zero', 'final_round': 'aggregate_then_broadcast_then_evaluate',
            'mask_dtype': 'bool', 'delta_reference_storage': 'CPU_candidate_parameters_only',
            'communication': 'shared_FP32_values_bool_mask_upload_shared_values_download',
            'sample_counts': getattr(args, 'fedselect_train_sample_counts', None),
            'transform': 'clip_resize_center_crop_224_biomedclip_normalization',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
        }
    if getattr(args, 'alg', None) == 'lastkblocks':
        identity['clip_selective_layer_recipe'] = {
            'version': 1, 'source': 'hiyuchang/fed_sel_tune@66f07d3',
            'trainable': 'original_visual_transformer_blocks_only_including_block_norms',
            'classifier': 'frozen_class_text_a_photo_of_a_name',
            'optimizer': 'SGD', 'momentum': 0., 'weight_decay': 0.,
            'lr_decay': getattr(args, 'sel_lr_decay', 1.),
            'lr_decay_step': getattr(args, 'sel_lr_decay_step', 1),
            'selection': 'official_pro_binary_disagreement_MILP_budget_safe_completion',
            'scores': 'sum_independent_batch_squared_gradient_norms_fp32',
            'balance': getattr(args, 'sel_balance', 10.),
            'sel_gap': getattr(args, 'sel_gap', 1), 'sel_batch': getattr(args, 'sel_batch', -1),
            'client_budgets': getattr(args, 'sel_client_budgets', None),
            'sample_counts': getattr(args, 'sel_train_sample_counts', None),
            'aggregation': 'per_block_training_sample_weighted_selected_visible_clients',
            'broadcast': 'union_changed_blocks_to_all_visible_clients',
            'communication': 'FP32_block_payloads_FP32_scores_int64_selection_indices',
            'probe': 'training_only_no_parameter_updates_included_in_training_memory',
            'transform': 'clip_resize_center_crop_224_biomedclip_normalization',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
        }
    if getattr(args, 'alg', None) == 'fedmedclip':
        identity['clip_fedmedclip_recipe'] = {
            'version': 2, 'source_commit': 'cead82aa73c44a0c5d4a451203de7a41e2cae551',
            'private_mlp': True,
            'fam': 'masked_linear_instance_norm_relu_masked_linear_softmax',
            'mask': 'row_mean_abs_threshold_gt_0.01_ste_abs_le_1_unmasked_bias',
            'mask_recovery': 'current_parameters_train_only',
            'optimizer': 'AdamW_reset_each_round', 'betas': [.9, .98], 'eps': 1e-6,
            'lr_gamma': getattr(args, 'fedmedclip_gamma', .97),
            'loss': 'symmetric_batch_contrastive_CE_plus_private_CE_plus_0.04_classwise_symmetric_KL',
            'kl_temperature': 2., 'kl_direction_weights': [.5, .5],
            'fusion': 'inverse_Shannon_entropy',
            'singleton_batches': 'skip',
            'backbone_mode': 'eval', 'text_template': 'a picture of a {name}',
            'all_split_transform': 'official_resize_224_imagenet_normalization',
            'aggregation': 'uniform_visible_FAM_including_thresholds',
            'communication': 'FP16_zlib_upload_FP32_average_FP16_zlib_broadcast',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
        }
    if getattr(args, 'alg', None) == 'fedpgp':
        # Old equal-weight / global-label / stochastic frozen-encoder runs
        # cannot resume as the corrected method even if tensor shapes match.
        identity['clip_fedpgp_recipe'] = {
            'version': 1, 'aggregation': 'visible_train_sample_weighted_sigma',
            'private_parameters': ['U', 'V'], 'frozen_backbone_mode': 'eval',
            'class_prompt_buffers': 'per_client_labels_v1',
            'label_names': list(getattr(args, 'label_names', None) or []),
            'client_label_names': getattr(args, 'client_label_names', None),
        }
    if getattr(args, 'alg', None) == 'fedsalora':
        # Reject old equal-A / weighted-B / missing text dropout checkpoints.
        identity['clip_fedsa_lora_recipe'] = {
            'version': 1, 'optimizer': 'SGD', 'momentum': 0.0,
            'scheduler': None, 'gradient_clipping': None,
            'scaling': 'alpha/r', 'dropout': getattr(args, 'lora_dropout', 0.05),
            'targets': 'both_towers_all_attention_Q_K_V',
            'independent_projection_dropout': True,
            'logit_multiplier': 'frozen_pretrained',
            'aggregation': 'train_sample_weighted_A_only',
            'global_B': 'visible_client_arithmetic_mean_per_evaluation',
            'broadcast_B': False,
        }
    if getattr(args, 'alg', None) == 'fedpego':
        identity['clip_pego_recipe'] = {
            'version': 1, 'optimizer': 'Adam', 'betas': [.9, .999], 'eps': 1e-8,
            'scheduler': None, 'groups': getattr(args, 'pego_groups', 4),
            'lambda': getattr(args, 'pego_lambda', 1e-3),
            'targets': 'both_towers_all_attention_Q_K_V',
            'forward': 'W_plus_sum_Bg_Ag_unit_scaling_no_dropout',
            'preserve': 'sum_abs_W_delta_transpose',
            'diversify': 'sum_i_lt_j_abs_delta_i_delta_j_transpose',
            'regularization_precision': 'float32',
            'aggregation': 'train_sample_weighted_each_layer_projection_group_A_B',
            'logit_multiplier': 'frozen_pretrained',
            'train_transform': 'official_pego_augmentation_biomedclip_normalization_v1',
        }
    if getattr(args, 'alg', None) == 'promptfl':
        identity['clip_promptfl_recipe'] = {
            'version': 1, 'trainable': 'text_input_ctx_only', 'backbone_mode': 'eval',
            'class_specific_context': False, 'class_token_position': 'end',
            'label_names': getattr(args, 'label_names', None),
            'client_label_names': getattr(args, 'client_label_names', None),
            'optimizer': 'SGD', 'momentum': .9, 'dampening': 0, 'nesterov': False,
            'aggregation': 'uniform_visible_clients_ctx_only',
            'scheduler': 'one_constant_warmup_epoch_then_cosine_recount',
            'warmup_lr': getattr(args, 'prompt_warmup_lr', 1e-5),
            'schedule_rounds': getattr(args, 'iters', None), 'eta_min': 0.,
            'optimizer_state': 'per_client_persistent',
            'train_transform': 'official_promptfl_random_resized_crop_224_v1',
        }

    return {
        'identity': identity,
        'training': {
            'batch': getattr(args, 'batch', None),
            'wk_iters': getattr(args, 'wk_iters', None),
        },
        'optimizer': values(_OPTIMIZER_HYPERPARAMETERS),
        'model_hyperparameters': values(_MODEL_HYPERPARAMETERS),
        'algorithm_hyperparameters': values(_ALGORITHM_HYPERPARAMETERS),
        'evaluation': {
            'eval_every': getattr(args, 'eval_every', None),
            'patience': getattr(args, 'patience', None),
            'min_train_rounds': getattr(args, 'min_train_rounds', None),
            'min_delta': getattr(args, 'min_delta', None),
        },
    }


def _metadata_fingerprint(metadata):
    encoded = json.dumps(
        metadata, sort_keys=True, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(encoded.encode('utf-8')).hexdigest()


def _experiment_fingerprint(args):
    return _metadata_fingerprint(_experiment_metadata(args))


def _swap_text_features(model, client_label_names, client_idx, device):
    """Temporarily set a model's text state to a client's label space."""
    from util.modelsel import _build_class_tokens, _build_text_features

    labels = client_label_names[client_idx]
    if hasattr(model, 'set_class_labels'):
        old_state = ('prompt_labels', model.label_names)
        model.set_class_labels(labels)
        return old_state
    if hasattr(model, 'set_class_tokens'):
        old_state = ('class_tokens', model.class_tokens.clone())
        model.set_class_tokens(_build_class_tokens(labels, device))
        return old_state

    text_features = _build_text_features(labels, device)
    if hasattr(model, 'text_features'):
        old_state = ('text_features', model.text_features.clone())
        model.text_features = text_features
        return old_state
    if hasattr(model, 'text_weights'):
        old_state = ('text_weights', model.text_weights.clone())
        model.text_weights = text_features.t()
        return old_state
    if hasattr(model, 'class_text_features'):
        old_state = ('class_text_features', model.class_text_features.clone())
        model.class_text_features = text_features
        return old_state
    return None


def _restore_text_features(model, old_state):
    if old_state is None:
        return
    name, value = old_state
    if name == 'prompt_labels':
        model.set_class_labels(value)
    elif name == 'class_tokens':
        model.set_class_tokens(value)
    else:
        setattr(model, name, value)


def _server_eval_for_client(args, algclass, loader, client_idx):
    """Run server evaluation while always restoring COVID text features."""
    client_label_names = getattr(args, 'client_label_names', None)
    old_features = None
    try:
        if client_label_names is not None:
            old_features = _swap_text_features(
                algclass.server_model, client_label_names, client_idx,
                args.device,
            )
        return algclass.server_eval(loader)
    finally:
        if client_label_names is not None:
            _restore_text_features(algclass.server_model, old_features)


def _last_ckpt_path(save_path):
    if save_path.endswith('.pth'):
        return save_path[:-4] + '_last.pth'
    return save_path + '_last.pth'


def _csv_path(save_path):
    if save_path.endswith('.pth'):
        return save_path[:-4] + '_metrics.csv'
    return save_path + '_metrics.csv'


def _state_to_cpu(value):
    """Clone nested runtime state directly onto CPU for rollback storage."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, Mapping):
        return type(value)((key, _state_to_cpu(item))
                           for key, item in value.items())
    if isinstance(value, list):
        return [_state_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_state_to_cpu(item) for item in value)
    return copy.deepcopy(value)


def _selection_state(algclass, cpu=False):
    state = {}
    hook = getattr(algclass, 'clip_selection_state_dict', None)
    if hook is not None:
        state['hook'] = hook()
    for name in _SELECTION_ATTRIBUTES:
        if hasattr(algclass, name):
            state[name] = getattr(algclass, name)
    return _state_to_cpu(state) if cpu else copy.deepcopy(state)


def _algorithm_state(algclass, cpu=False):
    """Collect algorithm-private state through the generic checkpoint hook."""
    hook = getattr(algclass, 'clip_checkpoint_state_dict', None)
    if hook is None:
        return None
    state = hook()
    if not isinstance(state, Mapping):
        raise TypeError("clip_checkpoint_state_dict() must return a mapping")
    return _state_to_cpu(state) if cpu else copy.deepcopy(state)


def _validate_algorithm_state(algclass, checkpoint):
    save_hook = getattr(algclass, 'clip_checkpoint_state_dict', None)
    load_hook = getattr(algclass, 'load_clip_checkpoint_state_dict', None)
    if (save_hook is None) != (load_hook is None):
        return False, 'algorithm checkpoint hooks are incomplete'
    if save_hook is None:
        if 'algorithm_state' in checkpoint:
            return False, 'checkpoint has unsupported algorithm-private state'
        return True, None
    if 'algorithm_state' not in checkpoint:
        return False, 'missing algorithm-private state'
    state = checkpoint['algorithm_state']
    if not isinstance(state, Mapping):
        return False, 'invalid algorithm-private state'

    validator = getattr(algclass, 'validate_clip_checkpoint_state_dict', None)
    if validator is None:
        return True, None
    try:
        result = validator(copy.deepcopy(state))
    except Exception as error:
        return False, f'invalid algorithm-private state: {error}'
    if result is False:
        return False, 'invalid algorithm-private state'
    if (isinstance(result, tuple) and len(result) == 2
            and result[0] is False):
        return False, f'invalid algorithm-private state: {result[1]}'
    return True, None


def _restore_algorithm_state(algclass, state):
    hook = getattr(algclass, 'load_clip_checkpoint_state_dict', None)
    if hook is not None:
        hook(copy.deepcopy(state))


def _state_to_reference(value, reference):
    """Copy nested state while preserving the devices of live tensors."""
    if isinstance(value, torch.Tensor):
        if isinstance(reference, torch.Tensor):
            return value.detach().to(reference.device).clone()
        return value.detach().clone()
    if isinstance(value, dict):
        reference = reference if isinstance(reference, dict) else {}
        return type(value)(
            (key, _state_to_reference(item, reference.get(key)))
            for key, item in value.items()
        )
    if isinstance(value, list):
        reference = reference if isinstance(reference, list) else []
        return [
            _state_to_reference(
                item, reference[index] if index < len(reference) else None)
            for index, item in enumerate(value)
        ]
    if isinstance(value, tuple):
        reference = reference if isinstance(reference, tuple) else ()
        return tuple(
            _state_to_reference(
                item, reference[index] if index < len(reference) else None)
            for index, item in enumerate(value)
        )
    return copy.deepcopy(value)


def _restore_selection_state(algclass, state):
    hook = getattr(algclass, 'load_clip_selection_state_dict', None)
    if hook is not None and 'hook' in state:
        hook(copy.deepcopy(state['hook']))
    for name in _SELECTION_ATTRIBUTES:
        if name in state:
            current = getattr(algclass, name, None)
            setattr(algclass, name, _state_to_reference(state[name], current))

    # FedSelect's custom optimizer keeps masks outside Optimizer.state_dict().
    masks = getattr(algclass, 'client_masks', None)
    optimizers = getattr(algclass, 'optimizers', None)
    if masks is not None and optimizers is not None:
        for optimizer, mask in zip(optimizers, masks):
            if optimizer is not None and hasattr(optimizer, 'mask_list'):
                optimizer.mask_list = [value.to(dtype=torch.bool) for value in mask.values()]


def _rng_state(algclass):
    state = {
        'torch': torch.get_rng_state(),
        'numpy': np.random.get_state(),
        'python': random.getstate(),
    }
    if torch.cuda.is_available():
        state['cuda'] = torch.cuda.get_rng_state_all()
    random_state = getattr(getattr(algclass, 'args', None), 'random_state', None)
    if random_state is not None and hasattr(random_state, 'get_state'):
        state['selection_numpy'] = random_state.get_state()
    return state


def _restore_rng_state(algclass, state):
    torch.set_rng_state(state['torch'])
    np.random.set_state(state['numpy'])
    random.setstate(state['python'])
    if 'cuda' in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state['cuda'])
    random_state = getattr(getattr(algclass, 'args', None), 'random_state', None)
    if ('selection_numpy' in state and random_state is not None
            and hasattr(random_state, 'set_state')):
        random_state.set_state(state['selection_numpy'])


def _validate_rng_state(algclass, state):
    if not isinstance(state, Mapping):
        raise TypeError('RNG state must be a mapping')
    if not {'torch', 'numpy', 'python'} <= set(state):
        raise ValueError('incomplete RNG state')
    torch_state = state['torch']
    current_torch_state = torch.get_rng_state()
    if (not isinstance(torch_state, torch.Tensor)
            or torch_state.dtype != torch.uint8
            or torch_state.shape != current_torch_state.shape):
        raise ValueError('invalid torch RNG state')

    numpy_probe = np.random.RandomState()
    numpy_probe.set_state(state['numpy'])
    python_probe = random.Random()
    python_probe.setstate(state['python'])

    if 'cuda' in state and torch.cuda.is_available():
        cuda_state = state['cuda']
        current_cuda_state = torch.cuda.get_rng_state_all()
        if (not isinstance(cuda_state, (list, tuple))
                or len(cuda_state) != len(current_cuda_state)
                or any(not isinstance(saved, torch.Tensor)
                       or saved.dtype != torch.uint8
                       or saved.shape != current.shape
                       for saved, current in zip(cuda_state, current_cuda_state))):
            raise ValueError('invalid CUDA RNG state')

    random_state = getattr(getattr(algclass, 'args', None), 'random_state', None)
    if random_state is not None:
        if 'selection_numpy' not in state:
            raise ValueError('missing selection RNG state')
        selection_probe = np.random.RandomState()
        selection_probe.set_state(state['selection_numpy'])


def _optimizer_state(algclass, cpu=False):
    optimizers = getattr(algclass, 'optimizers', None)
    if optimizers is None:
        return {}
    state = {
        'optimizer_state_list': [
            optimizer.state_dict() if optimizer is not None else None
            for optimizer in optimizers
        ],
        'optimizer_aux_state': [
            {'toggle': getattr(optimizer, '_toggle', None)}
            if optimizer is not None else None
            for optimizer in optimizers
        ],
    }
    return _state_to_cpu(state) if cpu else copy.deepcopy(state)


def _restore_optimizer_state(algclass, state):
    optimizers = getattr(algclass, 'optimizers', None)
    if optimizers is None:
        return
    states = state['optimizer_state_list']
    auxiliary = state.get('optimizer_aux_state', [None] * len(optimizers))
    if len(states) != len(optimizers) or len(auxiliary) != len(optimizers):
        raise ValueError('optimizer count does not match')
    for optimizer, saved, aux in zip(optimizers, states, auxiliary):
        if optimizer is None:
            if saved is not None:
                raise ValueError('missing optimizer required by checkpoint')
            continue
        if saved is None:
            raise ValueError('checkpoint is missing an optimizer state')
        optimizer.load_state_dict(saved)
        if (aux is not None and aux.get('toggle') is not None
                and hasattr(optimizer, '_toggle')):
            optimizer._toggle = aux['toggle']


def _runtime_state(algclass, tracker):
    """Capture a CPU-backed rollback snapshot without duplicating GPU state."""
    state = {
        'server_model': _state_to_cpu(algclass.server_model.state_dict()),
        'client_models': [
            _state_to_cpu(model.state_dict()) for model in algclass.client_model
        ],
        'selection_state': _selection_state(algclass, cpu=True),
        'rng_state': _state_to_cpu(_rng_state(algclass)),
    }
    algorithm_state = _algorithm_state(algclass, cpu=True)
    if algorithm_state is not None:
        state['algorithm_state'] = algorithm_state
    state.update(_optimizer_state(algclass, cpu=True))
    if tracker is not None:
        state['efficiency_tracker'] = copy.deepcopy(tracker.state_dict())
    return state


def _restore_runtime_state(algclass, state, tracker):
    algclass.server_model.load_state_dict(state['server_model'])
    for model, saved in zip(algclass.client_model, state['client_models']):
        model.load_state_dict(saved)
    _restore_selection_state(algclass, state['selection_state'])
    if 'algorithm_state' in state:
        _restore_algorithm_state(algclass, state['algorithm_state'])
    _restore_optimizer_state(algclass, state)
    if tracker is not None:
        tracker.load_state_dict(state['efficiency_tracker'])
    _restore_rng_state(algclass, state['rng_state'])


def _checkpoint_runtime_state(algclass, checkpoint):
    return {
        'server_model': checkpoint['server_model'],
        'client_models': [
            checkpoint[f'client_model_{client_idx}']
            for client_idx in range(len(algclass.client_model))
        ],
        'selection_state': checkpoint['selection_state'],
        'rng_state': checkpoint['rng_state'],
        **({'algorithm_state': checkpoint['algorithm_state']}
           if 'algorithm_state' in checkpoint else {}),
        **({'optimizer_state_list': checkpoint['optimizer_state_list'],
            'optimizer_aux_state': checkpoint.get(
                'optimizer_aux_state',
                [None] * len(checkpoint['optimizer_state_list']))}
           if getattr(algclass, 'optimizers', None) is not None else {}),
        **({'efficiency_tracker': checkpoint['efficiency_tracker']}
           if 'efficiency_tracker' in checkpoint else {}),
    }


def _checkpoint_models(algclass):
    """Share identical tensor storage only inside the serialized snapshot.

    Federated clients often have identical backbones (or aggregated weights).
    torch.save writes shared storage once, while ordinary load_state_dict copies
    values into each model's independent parameters. Never mutate live models or
    assume that frozen/private client weights are equal.
    """
    models = [('server_model', algclass.server_model)] + [
        (f'client_model_{idx}', model)
        for idx, model in enumerate(algclass.client_model)]
    states, candidates = {}, {}
    for key, model in models:
        state = model.state_dict()
        for name, value in state.items():
            if not torch.is_tensor(value) or value.layout != torch.strided:
                continue
            signature = (name, value.shape, value.dtype, value.device)
            matches = candidates.setdefault(signature, [])
            for candidate in matches:
                if torch.equal(value, candidate):
                    state[name] = candidate
                    break
            else:
                matches.append(value)
        states[key] = state
    return states


def _collect_state(algclass, completed_round, best_acc, best_tacc,
                   best_no_improve, best_val_mean, tracker=None,
                   best_val_metrics=None, extra=None,
                   efficiency_snapshot=None):
    """Collect a complete protocol-v3 checkpoint state."""
    metrics = best_val_metrics or {}
    metadata = _experiment_metadata(algclass.args)
    state = {
        'protocol_version': PROTOCOL_VERSION,
        'experiment_metadata': metadata,
        'experiment_fingerprint': _metadata_fingerprint(metadata),
        'completed_round': int(completed_round),
        'round_index_base': 1,
        'best_acc': copy.deepcopy(best_acc),
        'best_tacc_per_client': copy.deepcopy(best_tacc),
        'best_no_improve': int(best_no_improve),
        'early_stop_ref': getattr(algclass, 'early_stop_ref', None),
        'best_val_mean': best_val_mean,
        'best_x_val': metrics.get('X_val', best_val_mean),
        'best_g_val': metrics.get('G_val'),
        'best_p_val': metrics.get('P_val'),
        'rng_state': _rng_state(algclass),
        'selection_state': _selection_state(algclass),
    }
    state.update(_checkpoint_models(algclass))

    algorithm_state = _algorithm_state(algclass, cpu=True)
    if algorithm_state is not None:
        state['algorithm_state'] = algorithm_state
    # Full-FT AdamW states can exceed the remaining GPU memory. Snapshot them
    # directly on CPU; never allocate a second optimizer-state copy on CUDA.
    state.update(_optimizer_state(algclass, cpu=True))

    if tracker is not None:
        state['efficiency_tracker'] = tracker.state_dict()
        state['efficiency'] = (
            efficiency_snapshot
            if efficiency_snapshot is not None
            else tracker.snapshot()
        )
    if extra:
        state.update(extra)
    return state


def save_last_checkpoint(algclass, save_path, completed_round, best_acc,
                         best_tacc, best_no_improve, best_val_mean,
                         tracker=None, best_val_metrics=None, extra=None,
                         efficiency_snapshot=None):
    """Save the resume anchor after one successfully completed round."""
    state = _collect_state(
        algclass, completed_round, best_acc, best_tacc, best_no_improve,
        best_val_mean, tracker=tracker, best_val_metrics=best_val_metrics,
        extra=extra, efficiency_snapshot=efficiency_snapshot,
    )
    torch.save(state, _last_ckpt_path(save_path))


def _valid_resume_shape(algclass, checkpoint, tracker):
    if not isinstance(checkpoint, Mapping):
        return False, 'checkpoint root is not a mapping'
    if checkpoint.get('protocol_version') != PROTOCOL_VERSION:
        return False, 'missing or unsupported protocol_version'
    required = {
        'experiment_metadata', 'experiment_fingerprint', 'completed_round',
        'round_index_base', 'server_model', 'rng_state', 'selection_state',
        'best_no_improve', 'best_val_mean', 'best_acc',
        'best_tacc_per_client', 'early_stop_ref',
    }
    missing = sorted(required.difference(checkpoint))
    if missing:
        return False, f'missing fields: {", ".join(missing)}'

    saved_metadata = checkpoint['experiment_metadata']
    if not isinstance(saved_metadata, Mapping):
        return False, 'invalid experiment metadata'
    try:
        saved_fingerprint = _metadata_fingerprint(saved_metadata)
        current_metadata = _experiment_metadata(algclass.args)
        current_fingerprint = _metadata_fingerprint(current_metadata)
    except (TypeError, ValueError) as error:
        return False, f'invalid experiment metadata: {error}'
    if checkpoint['experiment_fingerprint'] != saved_fingerprint:
        return False, 'experiment metadata fingerprint is corrupt'
    if (saved_metadata != current_metadata
            or saved_fingerprint != current_fingerprint):
        return False, 'experiment configuration fingerprint does not match'

    if checkpoint['round_index_base'] != 1:
        return False, 'checkpoint does not use one-based rounds'
    if (not isinstance(checkpoint['completed_round'], int)
            or checkpoint['completed_round'] < 0):
        return False, 'invalid completed_round'
    if not isinstance(checkpoint['selection_state'], dict):
        return False, 'invalid selection_state'

    expected_models = [algclass.server_model, *algclass.client_model]
    saved_models = [checkpoint['server_model']]
    for client_idx in range(len(algclass.client_model)):
        key = f'client_model_{client_idx}'
        if key not in checkpoint:
            return False, f'missing {key}'
        saved_models.append(checkpoint[key])
    for model, saved in zip(expected_models, saved_models):
        current = model.state_dict()
        if not isinstance(saved, Mapping) or set(saved) != set(current):
            return False, 'model state keys do not match'
        if any(not isinstance(saved[key], torch.Tensor)
               or saved[key].shape != current[key].shape
               for key in current):
            return False, 'model state shapes do not match'

    valid, reason = _validate_algorithm_state(algclass, checkpoint)
    if not valid:
        return valid, reason

    optimizers = getattr(algclass, 'optimizers', None)
    if optimizers is not None:
        states = checkpoint.get('optimizer_state_list')
        if not isinstance(states, list) or len(states) != len(optimizers):
            return False, 'optimizer states do not match'
        auxiliary = checkpoint.get('optimizer_aux_state')
        if (auxiliary is not None
                and (not isinstance(auxiliary, list)
                     or len(auxiliary) != len(optimizers))):
            return False, 'optimizer auxiliary states do not match'
        if any(state is not None and not isinstance(state, Mapping)
               for state in states):
            return False, 'invalid optimizer state'
        for optimizer, state in zip(optimizers, states):
            if state is None:
                if optimizer is not None:
                    return False, 'checkpoint is missing an optimizer state'
                continue
            groups = state.get('param_groups')
            saved_state = state.get('state')
            if not isinstance(groups, list) or not isinstance(saved_state, Mapping):
                return False, 'invalid optimizer state'
            if optimizer is not None:
                current_groups = optimizer.param_groups
                if (len(groups) != len(current_groups)
                        or any(len(saved.get('params', ()))
                               != len(current.get('params', ()))
                               for saved, current in zip(groups, current_groups))):
                    return False, 'optimizer parameter groups do not match'
        if auxiliary is not None and any(
                item is not None and not isinstance(item, Mapping)
                for item in auxiliary):
            return False, 'invalid optimizer auxiliary state'
    if tracker is not None:
        tracker_state = checkpoint.get('efficiency_tracker')
        if not isinstance(tracker_state, Mapping):
            return False, 'missing efficiency_tracker'
        try:
            tracker.validate_state_dict(tracker_state)
        except Exception as error:
            return False, f'invalid efficiency_tracker: {error}'
    try:
        _validate_rng_state(algclass, checkpoint['rng_state'])
    except Exception as error:
        return False, str(error)
    if tracker is not None:
        completed_rounds = checkpoint['efficiency_tracker'].get(
            'completed_rounds')
        if completed_rounds != checkpoint['completed_round']:
            return False, 'tracker round does not match completed_round'
    return True, None


def load_resume(algclass, save_path, tracker=None):
    """Restore a protocol-v3 ``*_last.pth`` checkpoint, or start fresh.

    Legacy or malformed checkpoints are rejected before model state is changed.
    """
    last_path = _last_ckpt_path(save_path)
    if not os.path.exists(last_path):
        return None
    try:
        checkpoint = torch.load(
            last_path, map_location='cpu', weights_only=False)
    except Exception as error:
        print(f' [resume] ignoring unreadable checkpoint: {error}')
        return None

    valid, reason = _valid_resume_shape(algclass, checkpoint, tracker)
    if not valid:
        print(f' [resume] ignoring incompatible checkpoint ({reason}); starting fresh')
        return None

    try:
        rollback_state = _runtime_state(algclass, tracker)
    except Exception as error:
        print(f' [resume] failed to snapshot current state: {error}; starting fresh')
        return None

    try:
        _restore_runtime_state(
            algclass, _checkpoint_runtime_state(algclass, checkpoint), tracker)
    except Exception as error:
        try:
            _restore_runtime_state(algclass, rollback_state, tracker)
        except Exception as rollback_error:
            print(f' [resume] failed to restore protocol-v3 checkpoint: {error}; '
                  f'rollback also failed: {rollback_error}')
            return None
        print(f' [resume] failed to restore protocol-v3 checkpoint: {error}; '
              'rolled back and starting fresh')
        return None

    algclass.early_stop_ref = checkpoint['early_stop_ref']
    return {
        'start_iter': int(checkpoint['completed_round']),
        'best_acc': checkpoint.get('best_acc'),
        'best_tacc': checkpoint.get('best_tacc_per_client'),
        'best_no_improve': int(checkpoint.get('best_no_improve', 0)),
        'best_val_mean': checkpoint.get(
            'best_x_val', checkpoint.get('best_val_mean')),
        'best_val_metrics': {
            'G_val': checkpoint.get('best_g_val'),
            'P_val': checkpoint.get('best_p_val'),
            'X_val': checkpoint.get(
                'best_x_val', checkpoint.get('best_val_mean')),
        },
    }


def _efficiency_columns(tracker, efficiency):
    if tracker is None or efficiency is None:
        return [], []
    headers = [
        'deployed_trainable_params', 'deployed_total_params',
        'deployed_trainable_percentage',
        'total_across_visible_trainable_params',
        'total_across_visible_total_params',
        'trainable_params', 'total_params', 'trainable_percentage',
        'cumulative_upload_bytes', 'cumulative_download_bytes',
        'cumulative_communication_bytes', 'upload_bytes', 'download_bytes',
        'communication_bytes', 'peak_memory_bytes',
        'reference_total_params', 'evaluation_upload_bytes', 'evaluation_download_bytes',
    ]
    overall = efficiency['overall']
    trainable = int(overall['deployed_trainable_params'])
    total = int(overall['deployed_total_params'])
    reference = int(overall.get('reference_total_params', total))
    percentage = 100.0 * trainable / reference if reference else 0.0
    total_across_visible_trainable = int(
        overall['total_across_visible_trainable_params'])
    total_across_visible = int(overall['total_across_visible_total_params'])
    upload = int(overall['cumulative_upload_bytes'])
    download = int(overall['cumulative_download_bytes'])
    communication = upload + download
    values = [
        trainable,
        total,
        f'{percentage:.8f}',
        total_across_visible_trainable,
        total_across_visible,
        trainable,
        total,
        f'{percentage:.8f}',
        upload,
        download,
        communication,
        upload,
        download,
        communication,
        int(overall['peak_cuda_bytes']),
        reference,
        int(overall.get('evaluation_upload_bytes', 0)),
        int(overall.get('evaluation_download_bytes', 0)),
    ]
    for client_idx in efficiency['visible_client_ids']:
        stats = efficiency['clients'][client_idx]
        client_trainable = int(stats['trainable_params'])
        client_total = int(stats['total_params'])
        headers.extend([
            f'trainable_params_C{client_idx}',
            f'total_params_C{client_idx}',
            f'trainable_percentage_C{client_idx}',
            f'peak_memory_C{client_idx}_bytes',
        ])
        values.extend([
            client_trainable,
            client_total,
            f'{(100.0 * client_trainable / reference if reference else 0.0):.8f}',
            int(stats['peak_cuda_bytes']),
        ])
    return headers, values


def _config_columns(args):
    names = [
        'protocol_version', 'experiment_fingerprint', 'algorithm', 'model',
        'dataset', 'unseen_client', 'seed', 'batch', 'iters', 'lr',
        'weight_decay', 'lr_mlp', 'wk_iters', 'eval_every', 'patience',
        'min_train_rounds', 'min_delta',
    ]
    values = [
        PROTOCOL_VERSION,
        _experiment_fingerprint(args),
        getattr(args, 'alg', ''),
        getattr(args, 'model', ''),
        getattr(args, 'dataset', ''),
        getattr(args, 'unseen_client', ''),
        getattr(args, 'seed', ''),
        getattr(args, 'batch', ''),
        getattr(args, 'iters', ''),
        getattr(args, 'lr', ''),
        getattr(args, 'weight_decay', ''),
        getattr(args, 'lr_mlp', ''),
        getattr(args, 'wk_iters', ''),
        getattr(args, 'eval_every', ''),
        getattr(args, 'patience', ''),
        getattr(args, 'min_train_rounds', ''),
        getattr(args, 'min_delta', ''),
    ]
    return names, values


def _early_stop_due(best_no_improve, round_num, patience, min_train_rounds):
    """Apply patience only after the configured number of completed rounds."""
    return (
        patience > 0
        and best_no_improve >= patience
        and round_num >= min_train_rounds
    )


def evalandprint(args, algclass, train_loaders, val_loaders, test_loaders,
                 save_path, best_acc, best_tacc, a_iter, best_changed,
                 best_no_improve=0, best_val_mean=None, tracker=None,
                 best_val_metrics=None, save_latest=True):
    """Select best by validation X; save latest on request or when stopping."""
    del best_changed  # Retained in the public signature for compatibility.
    unseen_client = getattr(args, 'unseen_client', -1)
    visible_clients = [
        client_idx for client_idx in range(args.n_clients)
        if client_idx != unseen_client
    ]
    round_num = a_iter + 1
    if best_val_metrics is None:
        best_val_metrics = {}

    if tracker is not None:
        tracker.record_evaluation()

    train_losses, train_accs = [], []
    detailed = {'round': round_num, 'train': {}, 'validation': {}, 'test': {}}
    for client_idx in visible_clients:
        train_loss, train_acc = algclass.client_eval(
            client_idx, train_loaders[client_idx])
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        detailed['train'][client_idx] = {'loss': train_loss, 'bacc': train_acc}
        print(f' Site-{client_idx:02d} | Train Loss: {train_loss:.4f} '
              f'| Train BAcc: {train_acc:.4f}')

    global_val_accs, personal_val_accs, val_losses = [], [], []
    personal_val_by_client = {}
    for client_idx in visible_clients:
        global_loss, global_acc = _server_eval_for_client(
            args, algclass, val_loaders[client_idx], client_idx)
        personal_loss, personal_acc = algclass.client_eval(
            client_idx, val_loaders[client_idx])
        global_val_accs.append(global_acc)
        personal_val_accs.append(personal_acc)
        personal_val_by_client[client_idx] = personal_acc
        val_losses.extend([global_loss, personal_loss])
        detailed['validation'][client_idx] = {
            'G_loss': global_loss, 'G_bacc': global_acc,
            'P_loss': personal_loss, 'P_bacc': personal_acc,
        }
        print(f' Site-{client_idx:02d} | G_Val Loss: {global_loss:.4f} '
              f'| G_Val BAcc: {global_acc:.4f} '
              f'| P_Val Loss: {personal_loss:.4f} '
              f'| P_Val BAcc: {personal_acc:.4f}')

    g_val = float(np.mean(global_val_accs)) if global_val_accs else 0.0
    p_val = float(np.mean(personal_val_accs)) if personal_val_accs else 0.0
    x_val = (g_val + p_val) / 2.0
    print(f' G_val={g_val:.4f} | P_val={p_val:.4f} | X_val={x_val:.4f}')

    min_delta = float(getattr(args, 'min_delta', 0.0) or 0.0)
    best_val_mean, algclass.early_stop_ref, best_no_improve, improved = (
        update_selection(x_val, best_val_mean,
                         getattr(algclass, 'early_stop_ref', None),
                         best_no_improve, min_delta))
    if improved:
        for client_idx in visible_clients:
            best_acc[client_idx] = personal_val_by_client[client_idx]
        best_val_mean = x_val
        best_val_metrics.update({
            'G_val': g_val,
            'P_val': p_val,
            'X_val': x_val,
        })

    patience = int(getattr(args, 'patience', 0) or 0)
    min_train_rounds = int(getattr(args, 'min_train_rounds', 0) or 0)
    should_stop = _early_stop_due(
        best_no_improve, round_num, patience, min_train_rounds)
    save_latest = (save_latest or should_stop
                   or round_num == getattr(args, 'iters', None))

    ag = ap = au = o_bar = None
    efficiency = tracker.snapshot() if tracker is not None else None
    if improved or getattr(args, 'record_details', False):
        server_test_accs = []
        personal_test_accs = []
        for client_idx in visible_clients:
            server_loss, server_acc = _server_eval_for_client(
                args, algclass, test_loaders[client_idx], client_idx)
            personal_loss, personal_acc = algclass.client_eval(
                client_idx, test_loaders[client_idx])
            server_test_accs.append(server_acc)
            personal_test_accs.append(personal_acc)
            detailed['test'][client_idx] = {
                'G_loss': server_loss, 'G_bacc': server_acc,
                'P_loss': personal_loss, 'P_bacc': personal_acc,
            }
            if improved:
                best_tacc[client_idx] = personal_acc
            print(f' Test site-{client_idx:02d} | Round:{round_num} '
                  f'| A_G: {server_acc:.4f} | A_P: {personal_acc:.4f}')

        ag = float(np.mean(server_test_accs)) if server_test_accs else 0.0
        ap = float(np.mean(personal_test_accs)) if personal_test_accs else 0.0
        unseen_data = getattr(args, 'unseen_data', None)
        if unseen_client >= 0 and unseen_data is not None:
            unseen_loss, au = _server_eval_for_client(
                args, algclass, unseen_data, unseen_client)
            detailed['unseen'] = {'client': unseen_client, 'loss': unseen_loss, 'bacc': au}
            print(f' A_U (server on unseen client-{unseen_client:02d}): {au:.4f}')
        o_bar = float(np.mean([ag, ap, au] if au is not None else [ag, ap]))
        print(f' A_G={ag:.4f} | A_P={ap:.4f} | O_bar={o_bar:.4f}')

    if improved:
        best_extra = {
            'best_round': round_num,
            'best_epoch': round_num,
            'G_val': g_val,
            'P_val': p_val,
            'X_val': x_val,
            'val_acc_mean': x_val,
            'best_tacc': ap,
            'A_G': ag,
            'A_P': ap,
            'A_U': au,
            'O_bar': o_bar,
            'best_efficiency': efficiency,
        }
        best_state = _collect_state(
            algclass, round_num, best_acc, best_tacc, best_no_improve,
            best_val_mean, tracker=tracker,
            best_val_metrics=best_val_metrics, extra=best_extra,
            efficiency_snapshot=efficiency,
        )
        torch.save(best_state, save_path)
        if save_latest:
            torch.save(best_state, _last_ckpt_path(save_path))
        print(f' Saving the best checkpoint to {save_path}')
    elif save_latest:
        save_last_checkpoint(
            algclass, save_path, round_num, best_acc, best_tacc,
            best_no_improve, best_val_mean, tracker=tracker,
            best_val_metrics=best_val_metrics,
            extra={
                'G_val': g_val,
                'P_val': p_val,
                'X_val': x_val,
                'val_acc_mean': x_val,
            },
            efficiency_snapshot=efficiency,
        )

    try:
        config_headers, config_values = _config_columns(args)
        efficiency_headers, efficiency_values = _efficiency_columns(
            tracker, efficiency)
        csv_path = _csv_path(save_path)
        write_header = not os.path.exists(csv_path)
        with open(csv_path, 'a', newline='') as csv_file:
            writer = csv.writer(csv_file)
            if write_header:
                writer.writerow([
                    *config_headers,
                    'round', 'train_loss_mean', 'train_acc_mean',
                    'val_loss_mean', 'G_val', 'P_val', 'X_val',
                    'val_acc_mean', 'best_G_val', 'best_P_val', 'best_X_val',
                    'is_best', 'A_G', 'A_P', 'A_U', 'O_bar',
                    'early_stop_ref', 'bad_evaluations',
                    *efficiency_headers,
                ])
            writer.writerow([
                *config_values,
                round_num,
                f'{np.mean(train_losses):.6f}' if train_losses else '',
                f'{np.mean(train_accs):.6f}' if train_accs else '',
                f'{np.mean(val_losses):.6f}' if val_losses else '',
                f'{g_val:.6f}',
                f'{p_val:.6f}',
                f'{x_val:.6f}',
                f'{x_val:.6f}',
                (f'{best_val_metrics["G_val"]:.6f}'
                 if best_val_metrics.get('G_val') is not None else ''),
                (f'{best_val_metrics["P_val"]:.6f}'
                 if best_val_metrics.get('P_val') is not None else ''),
                (f'{best_val_metrics["X_val"]:.6f}'
                 if best_val_metrics.get('X_val') is not None else ''),
                int(improved),
                f'{ag:.6f}' if ag is not None else '',
                f'{ap:.6f}' if ap is not None else '',
                f'{au:.6f}' if au is not None else '',
                f'{o_bar:.6f}' if o_bar is not None else '',
                f'{algclass.early_stop_ref:.8f}', best_no_improve,
                *efficiency_values,
            ])
    except Exception as error:
        if getattr(args, 'record_details', False):
            raise
        print(f' [metrics-csv] warn: failed to log: {error}')

    if getattr(args, 'record_details', False):
        from util.clip_recording import record_evaluation
        detailed.update({'G_val': g_val, 'P_val': p_val, 'X_val': x_val,
                         'G': ag, 'P': ap, 'U': au, 'O': o_bar,
                         'is_best': improved, 'best_X_val': best_val_mean,
                         'early_stop_ref': algclass.early_stop_ref,
                         'bad_evaluations': best_no_improve,
                         'efficiency': efficiency})
        record_evaluation(save_path, detailed)

    if should_stop:
        print(f' [early-stop] no improvement for {best_no_improve} evals '
              f'(patience={patience}); stopping after round {round_num}.')

    return (best_acc, best_tacc, False, best_no_improve,
            best_val_mean, should_stop)
