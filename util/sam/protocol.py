"""Explicit SAM experiment recipe and validation-only selection contracts."""
import math

import torch

from util.sam.metrics import segmentation_loss_contract
from util.sam.scheduling import MIN_LR, schedule_contract

UNIFIED_VERSION = 'sam_unified_mask0_adamw_cosine_v4'
BCE_POS2_ABLATION_VERSION = 'sam_unified_mask0_adamw_cosine_bce_pos2_ablation_v1'
FEDSPU_LR_SEARCH_VERSION = 'sam_unified_fedspu_lr_search_cosine_v1'
FEDSPU_LR_CANDIDATES = (1e-4, 5e-5, 5e-4, 1e-3)
FEDAVG_ADAPTER_LR_SEARCH_VERSION = 'sam_unified_fedavgadapter_lr_search_cosine_v1'
FEDAVG_ADAPTER_LR_CANDIDATES = (1e-4, 5e-4, 1e-3)
COMMUNICATION_VERSION = 'sam_distributed_evaluation_comm_v3_mask0'
OPTIMIZER_DEFAULTS = {'lr': 1e-4, 'weight_decay': 0.1}
LORA_METHODS = ('fedavglora_sam', 'fedsalora_sam', 'fedpego_sam')
PROMPT_METHODS = ('fedvpt_sam', 'ditto_prompt_sam', 'trip_sam')
PROMPT_COMPAT_METHODS = ('fedpgp_sam',)
ALL_PROMPT_METHODS = (*PROMPT_METHODS, *PROMPT_COMPAT_METHODS)
PROMPT_VERSION = 'sam_prompt_mask0_adamw_cosine_v4'
PROMPT_ADAM_VERSION = 'sam_prompt_mask0_adam_constant_v1'
ADAPTER_METHODS = ('fedavgadapter_sam', 'ditto_sam', 'fedsdaf_sam')
ADAPTER_COMPAT_METHODS = ('feddgga_sam',)
ALL_ADAPTER_METHODS = (*ADAPTER_METHODS, *ADAPTER_COMPAT_METHODS)
ADAPTER_VERSION = 'sam_adapter_mask0_adamw_cosine_v5'
RETIRED_ADAPTER_METHODS = ('perada_sam',)
SELECTIVE_METHODS = ('fedlastk_sam', 'fedspu_sam', 'fedspider_sam')
SELECTIVE_COMPAT_METHODS = ('fedavglateft_sam', 'fedavggps_sam')
ALL_SELECTIVE_METHODS = (*SELECTIVE_METHODS, *SELECTIVE_COMPAT_METHODS)
SELECTIVE_VERSION = 'sam_selective_mask0_adamw_cosine_v4'
RETIRED_SELECTIVE_METHODS = ('fedcac_sam', 'fedomg_sam')
OBJECTIVES = {
    'fedavg_sam': 'G', 'fedavglora_sam': 'G', 'fedsalora_sam': 'P', 'fedpego_sam': 'U',
    'fedvpt_sam': 'G', 'fedpgp_sam': 'P', 'ditto_prompt_sam': 'P', 'trip_sam': 'U',
    'fedavgadapter_sam': 'G', 'ditto_sam': 'P', 'feddgga_sam': 'U', 'fedsdaf_sam': 'U',
    'fedlastk_sam': 'G', 'fedavglateft_sam': 'G', 'fedcac_sam': 'P', 'fedspu_sam': 'P', 'fedomg_sam': 'U', 'FedSAv2': 'P',
    'fedavggps_sam': 'U', 'fedspider_sam': 'U',
}


def is_unified(args):
    return getattr(args, 'recipe', 'legacy') == 'unified'


def recipe_version(args):
    if not is_unified(args):
        return 'legacy'
    if getattr(args, 'fedspu_lr_search', False):
        return FEDSPU_LR_SEARCH_VERSION
    if getattr(args, 'fedavgadapter_lr_search', False):
        return FEDAVG_ADAPTER_LR_SEARCH_VERSION
    if prompt_uses_constant_adam(args):
        return 'sam_unified_prompt_mask0_adam_constant_v1'
    return (BCE_POS2_ABLATION_VERSION if getattr(args, 'loss_ablation', None) == 'bce_pos2'
            else UNIFIED_VERSION)


def prompt_uses_constant_adam(args):
    return (is_unified(args) and args.alg in ALL_PROMPT_METHODS
            and getattr(args, 'prompt_optimizer', None) == 'adam_constant')


def optimizer_defaults(args):
    values = {'lr': 1e-4, 'weight_decay': 0.} if prompt_uses_constant_adam(args) else dict(OPTIMIZER_DEFAULTS)
    if getattr(args, 'fedspu_lr_search', False) or getattr(args, 'fedavgadapter_lr_search', False):
        values['lr'] = getattr(args, 'lr', None) or 1e-4
    return values


def optimizer_schedule_contract(args):
    if prompt_uses_constant_adam(args):
        return {'name': 'constant', 'lr': args.lr, 'warmup': False, 'restart_each_round': False}
    return schedule_contract()


def lora_defaults(algorithm):
    if algorithm not in LORA_METHODS:
        return {}
    values = {**OPTIMIZER_DEFAULTS, 'lora_dropout': 0.,
              'warmup_ratio': 0., 'max_grad_norm': 0.}
    if algorithm == 'fedpego_sam':
        values.update(lora_r=4, pego_groups=4, pego_lambda=1e-3)
    else:
        values.update(lora_r=16, lora_alpha=16.)
    if algorithm == 'fedsalora_sam':
        values['fedsa_global_head'] = 'none'
    return values


def prompt_defaults(algorithm, optimizer='adamw_cosine'):
    if algorithm not in ALL_PROMPT_METHODS:
        return {}
    values = {**OPTIMIZER_DEFAULTS, 'prompt_tokens': 8,
              'decoder_prompt_tokens': 8, 'prompt_dropout': 0.,
              'warmup_rounds': 0, 'max_grad_norm': 0.}
    if optimizer == 'adam_constant':
        values['weight_decay'] = 0.
    if algorithm == 'ditto_prompt_sam':
        values['ditto_lambda'] = 1.
    if algorithm == 'fedpgp_sam':
        values.update(pgp_rank=4, pgp_mu=1., pgp_temp=.5)
    if algorithm == 'trip_sam':
        values.update(trip_experts=4, trip_alpha=1., trip_gamma=1.,
                      trip_capacity_train=1., trip_capacity_infer=2.)
    return values


def adapter_defaults(algorithm):
    if algorithm not in ALL_ADAPTER_METHODS:
        return {}
    values = {**OPTIMIZER_DEFAULTS, 'adapter_mlp_ratio': .25,
              'adapter_scale': .5, 'adapter_pos_weight': 1., 'max_grad_norm': 0.}
    if algorithm == 'feddgga_sam':
        # Legacy SGD/StepLR flags are disabled in the unified local recipe.
        values.update(ga_momentum=0., ga_lr_decay_at=1., ga_lr_gamma=1.)
    if algorithm == 'fedsdaf_sam':
        values.update(sdaf_kd_weight=1., sdaf_temperature=1., sdaf_heads=8)
    return values


def selective_defaults(algorithm):
    if algorithm not in ALL_SELECTIVE_METHODS:
        return {}
    values = {**OPTIMIZER_DEFAULTS, 'max_grad_norm': 0.}
    if algorithm in ('fedlastk_sam', 'fedspider_sam'):
        values.update(lastk_encoder_k=6, lastk_decoder_k=2)
    if algorithm == 'fedavglateft_sam':
        values.update(lateft_pos_weight=1.)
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
    loss_ablation = getattr(args, 'loss_ablation', None)
    lora = unified and args.alg in LORA_METHODS
    prompt = unified and args.alg in ALL_PROMPT_METHODS
    adapter = unified and args.alg in ALL_ADAPTER_METHODS
    selective = unified and args.alg in ALL_SELECTIVE_METHODS
    lastk = selective and args.alg == 'fedlastk_sam'
    lateft = selective and args.alg == 'fedavglateft_sam'
    fedspu = unified and args.alg == 'fedspu_sam'
    gps = unified and args.alg == 'fedavggps_sam'
    metadata = {
        'recipe': recipe_version(args),
        'objective': OBJECTIVES[args.alg],
        'selection_policy': getattr(args, 'selection_policy', 'balanced'),
        'selection_metric': selection_metric(args),
        'X_definition': selection_metric(args),
        'base_loss': ('bce_with_logits' if loss_ablation == 'bce_pos2' else
                      'bce_plus_soft_dice' if unified else 'method_specific_legacy'),
        'pos_weight': 2. if loss_ablation == 'bce_pos2' else None,
        'loss_reduction': 'mean',
        'optimizer': ({'name': 'AdamW', 'lr': args.lr, 'betas': [.9, .999], 'eps': 1e-8,
                       'weight_decay': args.weight_decay,
                       'weight_decay_rule': 'decoupled; active_parameters_only; includes_active_bias_and_norm',
                       'lifecycle': 'persistent_per_client',
                       'schedule': 'cosine', 'min_lr': MIN_LR, 'lr_schedule': schedule_contract(),
                       'warmup': False, 'gradient_clipping': False,
                       'state_aggregation': False} if unified else 'method_specific'),
        'lora_initialization': ('kaiming_uniform_a_sqrt5; B=0; paired rank16/groups4x4'
                                if lora else None),
    }
    if unified:
        metadata['loss'] = segmentation_loss_contract(loss_ablation)
        if getattr(args, 'fedspu_lr_search', False):
            metadata['lr_search'] = {
                'candidates': list(FEDSPU_LR_CANDIDATES), 'varied': 'initial_learning_rate_only',
                'selection': 'max_visible_P_val; require_all_candidates_finished_per_backbone',
                'tie_rule': 'earlier_configured_candidate', 'held_out_fold': int(args.unseen_client_id),
                'test_and_U_used_for_selection': False,
            }
        if getattr(args, 'fedavgadapter_lr_search', False):
            metadata['lr_search'] = {
                'candidates': list(FEDAVG_ADAPTER_LR_CANDIDATES), 'varied': 'initial_learning_rate_only',
                'selection': 'max_visible_G_val; require_all_candidates_finished',
                'tie_rule': 'earlier_configured_candidate', 'held_out_fold': int(args.unseen_client_id),
                'test_and_U_used_for_selection': False,
            }
        if getattr(args, 'fedspu_lr_search', False) or getattr(args, 'compact_checkpoints', False):
            metadata['checkpoint_storage'] = {
                'format': 'torch_zip_deflate_lossless_v1', 'last_best_state': 'sibling_complete_best_checkpoint',
                'tensor_precision': 'unchanged',
            }
        if loss_ablation:
            metadata['ablation'] = {'kind': 'base_segmentation_loss', 'name': loss_ablation,
                                    'baseline_recipe': UNIFIED_VERSION,
                                    'method_regularization': 'unchanged'}
        metadata['output'] = {'mode': 'mask0', 'mask_index': 0, 'task_head': False,
                              'unused_hypernetwork_mlps': '1..3 frozen',
                              'all_pretrained_mask_tokens': 'retained'}
        metadata['communication'] = {
            'version': COMMUNICATION_VERSION, 'parameter_dtype': 'float32',
            'scope': 'training_upload_broadcast_and_extra_distributed_G_evaluation',
            'fedsa': 'upload_private_B; download_temporary_equal_mean_B; no_head_selection',
            'fedspu': 'download_global_encoder_complement_of_partial_broadcast',
            'ga': 'two_float64_validation_scores_per_client_per_round',
            'excludes': ['initial_backbone_deployment', 'ordinary_reporting_metrics', 'checkpoint_IO'],
        }
    if prompt:
        if prompt_uses_constant_adam(args):
            metadata['optimizer'].update(name='Adam', schedule='none', min_lr=None,
                lr_schedule=optimizer_schedule_contract(args),
                weight_decay_rule='none')
        metadata['prompt'] = {
            'version': PROMPT_ADAM_VERSION if prompt_uses_constant_adam(args) else PROMPT_VERSION,
            'encoder_positions': 12, 'encoder_dim': 768,
            'decoder_positions': 1, 'decoder_dim': 256, 'effective_tokens': 8,
            'initialization': 'Normal(0,0.02); paired VPT/sigma; independent private factors and experts',
            'head': 'none_mask0', 'dropout': 0.,
        }
        if args.alg == 'ditto_prompt_sam':
            metadata['optimizer']['lifecycle'] = 'persistent_per_client_per_branch'
            metadata['prompt'].update(
                parameterization='two independent complete direct-prompt sets; never concatenate branches',
                initialization='FedVPT-paired Normal(0,0.02); identical values, independent storage',
                trainable_per_branch=75_776, client_parameter_copies=2,
                client_total_trainable=151_552, inference_trainable=75_776,
                ditto_lambda=args.ditto_lambda,
                personal_objective='BCE + soft_Dice + lambda/2 * sum((personal - stopgrad(round_start_global))^2)',
                proximal_scope='all encoder and decoder prompts only',
                local_epochs_per_branch=1, branch_order=['upload', 'personal'],
                upload_initialization='round_start_global', private_initialization='previous_private_state',
                aggregation='training_image_weighted_upload_branch_only',
                private_broadcast='retain_private_parameters_and_moments',
                G_U_model='global_prompt_mask0', P_model='private_prompt_mask0_after_broadcast',
                reference='ICML2021_Algorithm1; TensorFlow_squared_L2_gradient')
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
            'trainable_per_model': 7_299_456,
            'client_parameter_copies': 2 if args.alg == 'ditto_sam' else 1,
            'head': 'none_mask0',
            'aggregation': {'fedavgadapter_sam': 'sample_weighted', 'ditto_sam': 'sample_weighted_upload_branches',
                            'feddgga_sam': 'GA_feedback_next_round_weights',
                            'fedsdaf_sam': 'sample_weighted_shared_bottlenecks_only'}[args.alg],
        }
        if args.alg == 'ditto_sam':
            metadata['optimizer']['lifecycle'] = 'persistent_per_client_per_branch'
            metadata['adapter'].update(
                personal_objective='BCE + soft_Dice + lambda/2 * sum((personal - stopgrad(round_start_global))^2)',
                ditto_lambda=args.ditto_lambda, local_epochs_per_branch=1, branch_order=['upload', 'personal'],
                upload_initialization='current_global_every_round', private_initialization='previous_private_state',
                private_broadcast='retain_private_parameters_and_moments', server_distillation=False,
                additional_datasets=False, reference='ICML2021_Algorithm1; TensorFlow_squared_L2_gradient',
                G_U_model='global_adapter_mask0', P_model='persistent_private_adapter_mask0_after_broadcast')
        if args.alg == 'feddgga_sam':
            metadata['adapter'].update(ga_step_size=args.ga_step_size,
                ga_feedback='visible validation Dice before and after aggregation',
                ga_initial_weights='equal', ga_weight_schedule='d-(round_idx-1)*d/max_rounds')
        if args.alg == 'fedsdaf_sam':
            from alg.SAM.fedsdaf_sam import FED_SDAF_VERSION
            metadata['optimizer']['lifecycle'] = 'persistent_per_client_per_branch'
            metadata['adapter'].update(
                method_version=FED_SDAF_VERSION, bottlenecks=60, interactions=30,
                trainable_per_model=18_266_112, bottleneck_parameters=14_598_912,
                shared_parameters=7_299_456, private_parameters=10_966_656,
                interaction_parameters=3_667_200,
                extra_normalization='private interaction LayerNorm only',
                interaction='D_up(MHSA(LN([GELU(D_down(h)),D_down(h)]))[0]); per-position two-token axis',
                interaction_space='private_bottleneck',
                interaction_dimensions={'encoder': 192, 'decoder': 64},
                interaction_projection='reuse_private_bottleneck_down_and_up',
                interaction_heads=8, interaction_dropout=0.,
                private_scope='aware_bottlenecks_and_interaction_LN_QKV_output',
                global_delta='A_di(h)', personal_delta='0.5*A_di(h)+0.5*interaction(A_dw(h),h)',
                initialization='shared bottlenecks paired with FedAvg; private independent; clients identical',
                branch_order=['shared', 'personal'], local_epochs_per_branch=1,
                distillation='mean Bernoulli KL(detached teacher || student) on native mask0 logits',
                kd_weight=args.sdaf_kd_weight, temperature=args.sdaf_temperature,
                G_U_model='global_shared_only; no private state or target adaptation',
                P_model='post_broadcast_shared_plus_private_KIA',
                private_broadcast='retain private parameters and both branch optimizer states',
                additional_datasets=False, server_distillation=False,
                reference='FedSDAF arXiv:2505.02515v4 Fig2 Eq1-6; official d8c531a',
                adaptation='30 SAM slots; bottleneck-space pointwise interaction; mask0 BCE+Dice; Bernoulli BKD; unified AdamW/cosine; G_val selection')
    if lastk or args.alg == 'fedspider_sam':
        metadata['optimizer'].update(implementation='torch.optim.AdamW',
            step_policy='fixed_active_tensors; all_coordinates_share_actual_update_count')
        metadata['selective'] = {
            'version': 'sam_fedlastk_encoder6_decoder2_neck_v1',
            'encoder_last_k': args.lastk_encoder_k, 'decoder_last_k': args.lastk_decoder_k,
            'selection': 'fixed_last_complete_original_encoder_and_decoder_blocks_plus_full_neck',
            'encoder_blocks': list(range(12 - args.lastk_encoder_k, 12)),
            'decoder_blocks': list(range(2 - args.lastk_decoder_k, 2)),
            'connector': 'image_encoder.neck', 'connector_parameters': 787_456,
            'mask_lifecycle': 'fixed_shared', 'aggregation': 'sample_weighted_FedAvg',
            'evaluation': 'post_broadcast_global; P=G',
        }
    if lateft:
        metadata['optimizer'].update(implementation='torch.optim.AdamW',
            step_policy='fixed_active_tensors; all_coordinates_share_actual_update_count')
        metadata['selective'] = {
            'version': 'sam_lateft_v1', 'last_k': args.lateft_last_k,
            'selection': 'fixed_last_k_complete_original_encoder_blocks',
            'mask_lifecycle': 'fixed_shared', 'aggregation': 'sample_weighted_FedAvg',
        }
    if fedspu:
        metadata['optimizer'].update(implementation='MaskedAdamW', step_policy='per_coordinate_active_updates')
        metadata['selective'] = {
            'version': 'sam_fedspu_mask0_adamw_v2', 'mask_mapping': 'sam_fedspu_neuron_endpoints_v1',
            'encoder_candidates': 'blocks[0:12]', 'target_encoder_fraction': args.spu_target_fraction,
            'always_active': 'effective_mask0_decoder',
            'aggregation': 'sample_weighted_over_active_contributors',
            'broadcast': 'next_round_mask_at_previous_round_end', 'client_exit_es': False,
        }
    if gps:
        metadata['optimizer'].update(implementation='FixedMaskAdamW',
                                      step_policy='per_active_coordinate; inactive_implicit_zero')
        metadata['selective'] = {
            'version': 'sam_fedavg_gps_mask0_adamw_v2', 'encoder_candidates': 'blocks[0:12]', 'k': args.gps_k,
            'selection': 'per_neuron_topk_abs_signed_source_training_mean_gradient',
            'selection_epochs_per_client': 1, 'selection_updates': 0, 'mask_lifecycle': 'fixed_shared',
            'encoder_norm_and_position': 'frozen', 'encoder_linear_bias': 'dense',
            'always_active': 'effective_mask0_decoder', 'aggregation': 'sample_weighted_FedAvg',
        }
    if selective:
        metadata['selective'].update(
            framework_version=SELECTIVE_VERSION, encoder_candidates='blocks[0:12]',
            encoder_candidate_parameters=85_147_136,
            always_active='effective_mask0_decoder',
            always_active_parameters=3_506_304,
            decoder_selection=False, iou_token='trainable', iou_prediction_head='frozen',
            fixed_frozen=['patch_embedding', 'absolute_position_embedding', 'neck', 'prompt_encoder'],
            forward_graph='complete; gradients pass through frozen modules',
            new_trainable_modules='none',
            inactive_local_updates='parameters_moments_and_counts_unchanged',
            selection_data='visible_client_training_only',
            parameter_budget='method_specific; report_actual_active_coordinates')
        if lastk or args.alg == 'fedspider_sam':
            metadata['selective'].update(
                always_active='complete_pretrained_image_encoder_neck',
                always_active_parameters=787_456, decoder_selection=True,
                decoder_selected_parameters=3_159_040, iou_token='frozen', mask_tokens='frozen',
                fixed_frozen=['patch_embedding', 'absolute_position_embedding', 'encoder_blocks_0_to_5',
                              'prompt_encoder', 'decoder_final_attention', 'decoder_final_norm',
                              'decoder_output_tokens', 'decoder_output_upscaling',
                              'decoder_output_hypernetworks', 'iou_prediction_head'],
                selection_data='none; fixed architecture scope')
    if unified and args.alg == 'fedspider_sam':
        metadata['selective'].update(
            version='sam_fedspider_last6_decoder2_neck_v1',
            encoder_candidates='blocks[6:12]', encoder_candidate_parameters=42_573_568,
            selection='SPIDER_per_step_soft_importance_and_pretrained_anchor_mixing',
            anchor='fixed_pretrained; never_round_start_model',
            importance='abs_sample_standardize_sigmoid_per_parameter_tensor',
            constant_importance='all_zero=0; nonzero_constant_or_singleton=0.5',
            specialized_importance='signed_gradient_sum_reset_each_client_local_round',
            soft_mask='strict_G_gt_I; G/(G+I); normalize_by_positive_mean; clamp_max_1',
            update='AdamW_then_w=M*w_updated+(1-M)*w_pretrained_every_step',
            mask_lifecycle='recomputed_every_optimizer_step',
            aggregation='sample_weighted_all_candidates_including_anchor_restored_coordinates',
            inactive_local_updates='outside_candidates_frozen; candidate_moments_update_before_soft_mixing',
            selection_data='current_visible_client_training_gradients',
            reference='WenkeHuang/SPIDER@197c934/Code/train/SPIDER.py',
            adaptation='native_mask0_BCE_Dice; persistent_client_AdamW; no_gradient_clipping')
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
