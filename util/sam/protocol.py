"""Explicit SAM experiment recipe and validation-only selection contracts."""
import math

import torch

UNIFIED_VERSION = 'sam_unified_v1'
COMMUNICATION_VERSION = 'sam_distributed_evaluation_comm_v2'
LORA_METHODS = ('fedavglora_sam', 'fedsalora_sam', 'fedpego_sam')
PROMPT_METHODS = ('fedvpt_sam', 'fedpgp_sam', 'trip_sam')
PROMPT_VERSION = 'sam_prompt_unified_v1'
ADAPTER_METHODS = ('fedavgadapter_sam', 'ditto_sam', 'feddgga_sam')
ADAPTER_VERSION = 'sam_adapter_unified_v2_ditto'
RETIRED_ADAPTER_METHODS = ('perada_sam',)
SELECTIVE_METHODS = ('fedavglateft_sam', 'fedspu_sam', 'fedavggps_sam')
SELECTIVE_VERSION = 'sam_selective_unified_v1'
RETIRED_SELECTIVE_METHODS = ('fedcac_sam', 'fedomg_sam')
OBJECTIVES = {
    'fedavg_sam': 'G', 'fedavglora_sam': 'G', 'fedsalora_sam': 'P', 'fedpego_sam': 'U',
    'fedvpt_sam': 'G', 'fedpgp_sam': 'P', 'trip_sam': 'U',
    'fedavgadapter_sam': 'G', 'ditto_sam': 'P', 'feddgga_sam': 'U',
    'fedavglateft_sam': 'G', 'fedcac_sam': 'P', 'fedspu_sam': 'P', 'fedomg_sam': 'U', 'FedSAv2': 'P',
    'fedavggps_sam': 'U',
}


def is_unified(args):
    return getattr(args, 'recipe', 'legacy') == 'unified'


def lora_defaults(algorithm):
    if algorithm not in LORA_METHODS:
        return {}
    values = {'lr': 1e-4, 'weight_decay': 0., 'lora_dropout': 0.,
              'warmup_ratio': 0., 'max_grad_norm': 0.}
    if algorithm == 'fedpego_sam':
        values.update(lora_r=4, pego_groups=4, pego_lambda=1e-3)
    else:
        values.update(lora_r=16, lora_alpha=16.)
    if algorithm == 'fedsalora_sam':
        values['fedsa_global_head'] = 'val_select'
    return values


def prompt_defaults(algorithm):
    if algorithm not in PROMPT_METHODS:
        return {}
    values = {'lr': 1e-4, 'weight_decay': 0., 'prompt_tokens': 8,
              'decoder_prompt_tokens': 8, 'prompt_dropout': 0.,
              'warmup_rounds': 0, 'max_grad_norm': 0.}
    if algorithm == 'fedpgp_sam':
        values.update(pgp_rank=4, pgp_mu=1., pgp_temp=.5)
    if algorithm == 'trip_sam':
        values.update(trip_experts=4, trip_alpha=1., trip_gamma=1.,
                      trip_capacity_train=1., trip_capacity_infer=2.)
    return values


def adapter_defaults(algorithm):
    if algorithm not in ADAPTER_METHODS:
        return {}
    values = {'lr': 1e-4, 'weight_decay': 0., 'adapter_mlp_ratio': .25,
              'adapter_scale': .5, 'adapter_pos_weight': 2., 'max_grad_norm': 0.}
    if algorithm == 'feddgga_sam':
        # Legacy SGD/StepLR flags are disabled in the unified local recipe.
        values.update(ga_momentum=0., ga_lr_decay_at=1., ga_lr_gamma=1.)
    return values


def selective_defaults(algorithm):
    if algorithm not in SELECTIVE_METHODS:
        return {}
    values = {'lr': 1e-4, 'weight_decay': 0., 'max_grad_norm': 0.}
    if algorithm == 'fedavglateft_sam':
        values.update(lateft_pos_weight=2.)
    return values


def selection_metric(args):
    policy = getattr(args, 'selection_policy', 'balanced')
    if policy == 'balanced':
        return 'balanced_val'
    if policy != 'objective':
        raise ValueError(f'Unknown selection policy: {policy}')
    return 'P_val' if OBJECTIVES[args.alg] == 'P' else 'G_val'


def apply_selection(metrics, args):
    """X is the selected validation score; the historical mean stays explicit.

No test capability appears in this function. Reapply at the training-loop
boundary so that diagnostic evaluators cannot accidentally select by test data.
"""
    result = dict(metrics)
    result['balanced_val'] = (float(result['G_val']) + float(result['P_val'])) / 2
    key = selection_metric(args)
    value = float(result[key])
    if not math.isfinite(value):
        raise ValueError('Selection validation score must be finite')
    result.update(selection_metric=key, selection_score=value, X_val=value)
    return result


def training_metadata(args):
    unified = is_unified(args)
    lora = unified and args.alg in LORA_METHODS
    prompt = unified and args.alg in PROMPT_METHODS
    adapter = unified and args.alg in ADAPTER_METHODS
    selective = unified and args.alg in SELECTIVE_METHODS
    lateft = selective and args.alg == 'fedavglateft_sam'
    fedspu = unified and args.alg == 'fedspu_sam'
    gps = unified and args.alg == 'fedavggps_sam'
    metadata = {
        'recipe': UNIFIED_VERSION if unified else 'legacy',
        'objective': OBJECTIVES[args.alg],
        'selection_policy': getattr(args, 'selection_policy', 'balanced'),
        'selection_metric': selection_metric(args),
        'X_definition': selection_metric(args),
        'base_loss': 'bce_with_logits' if unified else 'method_specific_legacy',
        'pos_weight': getattr(args, 'seg_pos_weight', 2.) if unified else None,
        'loss_reduction': 'mean',
        'optimizer': ({'name': 'Adam', 'lr': args.lr, 'betas': [.9, .999], 'eps': 1e-8,
                       'weight_decay': args.weight_decay, 'lifecycle': 'persistent_per_client',
                       'schedule': 'none', 'warmup': False, 'gradient_clipping': False,
                       'state_aggregation': False} if lora or prompt or adapter or selective else 'method_specific'),
        'lora_initialization': ('kaiming_uniform_a_sqrt5; B=0; paired rank16/groups4x4'
                                if lora else None),
    }
    if unified:
        metadata['communication'] = {
            'version': COMMUNICATION_VERSION, 'parameter_dtype': 'float32',
            'scope': 'training_upload_broadcast_and_extra_distributed_G_evaluation',
            'fedsa': 'upload_private_B_H; download_mean_B_and_other_candidate_heads',
            'fedspu': 'download_global_encoder_complement_of_partial_broadcast',
            'ga': 'two_float64_validation_scores_per_client_per_round',
            'excludes': ['initial_backbone_deployment', 'ordinary_reporting_metrics', 'checkpoint_IO'],
        }
    if prompt:
        metadata['prompt'] = {
            'version': PROMPT_VERSION, 'encoder_positions': 12, 'encoder_dim': 768,
            'decoder_positions': 1, 'decoder_dim': 256, 'effective_tokens': 8,
            'initialization': 'Normal(0,0.02); paired VPT/sigma; independent private factors and experts',
            'head': 'shared', 'dropout': 0.,
        }
        if args.alg == 'trip_sam':
            metadata['prompt'].update(experts=4, tokens_per_expert=8, cluster_iters=100,
                                      eta=1e-4, tol=1e-4, temperature=1.,
                                      teacher='matching frozen backbone; no learned prompts',
                                      debias='unweighted Bernoulli KL(teacher||student); soft BCE gradient equivalent')
    if adapter:
        metadata['adapter'] = {
            'version': ADAPTER_VERSION, 'encoder_positions': 24, 'decoder_positions': 6,
            'structure': 'Linear(d,d/4,bias=True)-GELU-Linear(d/4,d,bias=True)',
            'mlp_scale': .5, 'other_scale': 1., 'dropout': 0., 'extra_normalization': False,
            'initialization': 'nn.Linear defaults; independent positions; paired methods/backbones',
            'trainable_per_model': 7_299_456 + 5 * args.num_classes,
            'client_parameter_copies': 2 if args.alg == 'ditto_sam' else 1,
            'head': 'private and upload branches' if args.alg == 'ditto_sam' else 'shared',
            'aggregation': {'fedavgadapter_sam': 'sample_weighted', 'ditto_sam': 'sample_weighted_upload_branches',
                            'feddgga_sam': 'GA_feedback_next_round_weights'}[args.alg],
        }
        if args.alg == 'ditto_sam':
            metadata['optimizer']['lifecycle'] = 'persistent_per_client_per_branch'
            metadata['adapter'].update(
                personal_objective='BCE + lambda/2 * sum((personal - stopgrad(round_start_global))^2)',
                ditto_lambda=args.ditto_lambda, local_epochs_per_branch=1, branch_order=['upload', 'personal'],
                upload_initialization='current_global_every_round', private_initialization='previous_private_state',
                private_broadcast='retain_private_parameters_and_moments', server_distillation=False,
                additional_datasets=False, reference='ICML2021_Algorithm1; TensorFlow_squared_L2_gradient',
                G_U_model='global_adapter_and_head', P_model='persistent_private_adapter_and_head_after_broadcast')
        if args.alg == 'feddgga_sam':
            metadata['adapter'].update(ga_step_size=args.ga_step_size,
                ga_feedback='visible validation Dice before and after aggregation',
                ga_initial_weights='equal', ga_weight_schedule='d-(round_idx-1)*d/max_rounds')
    if lateft:
        metadata['optimizer'].update(implementation='torch.optim.Adam',
            step_policy='fixed_active_tensors; all_coordinates_share_actual_update_count')
        metadata['selective'] = {
            'version': 'sam_lateft_v1', 'last_k': args.lateft_last_k,
            'selection': 'fixed_last_k_complete_original_encoder_blocks',
            'mask_lifecycle': 'fixed_shared', 'aggregation': 'sample_weighted_FedAvg',
        }
    if fedspu:
        metadata['optimizer'].update(implementation='MaskedAdam', step_policy='per_coordinate_active_updates')
        metadata['selective'] = {
            'version': 'sam_fedspu_v1', 'mask_mapping': 'sam_fedspu_neuron_endpoints_v1',
            'encoder_candidates': 'blocks[0:12]', 'target_encoder_fraction': args.spu_target_fraction,
            'always_active': 'effective_mask_decoder_and_task_head',
            'aggregation': 'sample_weighted_over_active_contributors',
            'broadcast': 'next_round_mask_at_previous_round_end', 'client_exit_es': False,
        }
    if gps:
        metadata['optimizer'].update(implementation='FixedMaskAdam',
                                      step_policy='per_active_coordinate; inactive_implicit_zero')
        metadata['selective'] = {
            'version': 'sam_fedavg_gps_v1', 'encoder_candidates': 'blocks[0:12]', 'k': args.gps_k,
            'selection': 'per_neuron_topk_abs_signed_source_training_mean_gradient',
            'selection_epochs_per_client': 1, 'selection_updates': 0, 'mask_lifecycle': 'fixed_shared',
            'encoder_norm_and_position': 'frozen', 'encoder_linear_bias': 'dense',
            'always_active': 'effective_mask_decoder_and_task_head', 'aggregation': 'sample_weighted_FedAvg',
        }
    if selective:
        metadata['selective'].update(
            framework_version=SELECTIVE_VERSION, encoder_candidates='blocks[0:12]',
            encoder_candidate_parameters=85_147_136,
            always_active='effective_mask_decoder_and_task_head',
            always_active_parameters=3_925_728 + 5 * args.num_classes,
            decoder_selection=False, iou_token='trainable', iou_prediction_head='frozen',
            fixed_frozen=['patch_embedding', 'absolute_position_embedding', 'neck', 'prompt_encoder'],
            forward_graph='complete; gradients pass through frozen modules',
            new_trainable_modules='task_head_only',
            inactive_local_updates='parameters_moments_and_counts_unchanged',
            selection_data='visible_client_training_only',
            parameter_budget='method_specific; report_actual_active_coordinates')
    return metadata


def cpu_snapshot(value):
    """Independent CPU optimizer snapshots; keep other clients off the GPU."""
    if torch.is_tensor(value):
        return value.detach().to(device='cpu', copy=True)
    if isinstance(value, dict):
        return {k: cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_snapshot(v) for v in value)
    return value
