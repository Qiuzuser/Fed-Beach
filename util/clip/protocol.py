"""Versioned dual-backbone ISIC protocol, independent of legacy runs."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from util.common.randomness import json_seed_for as seed_for

VERSION = 'clip_isic_dual_unified_v1'
LORA_METHODS = ('fedavglora', 'fedsalora', 'fedpego')
FULL_LORA_METHODS = ('fedavg', *LORA_METHODS)
PROMPT_METHODS = ('promptfl', 'fedpgp', 'tripclip')
ADAPTER_METHODS = ('fedclip','fedmedclip','fedclipga')
SELECTIVE_METHODS = ('lastkblocks', 'fedspu', 'clipast')
METHODS = (*FULL_LORA_METHODS, *PROMPT_METHODS, *ADAPTER_METHODS, *SELECTIVE_METHODS)
BACKBONES = ('biomedclip', 'openai_clip')
OBJECTIVES = {'fedavg': 'G', 'fedavglora': 'G', 'fedsalora': 'P', 'fedpego': 'U',
              'promptfl':'G', 'fedpgp':'P', 'tripclip':'U',
              'fedclip':'G','fedmedclip':'P','fedclipga':'U','lastkblocks':'G','fedspu':'P','clipast':'U'}
METHOD_NAMES = {'fedavg': 'FedAvg (Full FT)', 'fedavglora': 'FedAvg+LoRA',
                'fedsalora': 'FedSA-LoRA†', 'fedpego': 'FedAvg+PEGO-CLIP†',
                'promptfl':'PromptFL', 'fedpgp':'FedPGP', 'tripclip':'TRIP-CLIP',
                'fedclip':'FedCLIP','fedmedclip':'FedMedCLIP','fedclipga':'FedCLIP＋GA†',
                'lastkblocks':'Selective Layer FT†','fedspu':'FedSPU†','clipast':'FedAvg＋CLIP-AST†'}
CLIENTS = ('BCN', 'HAM_vidir_molemax', 'HAM_vidir_modern', 'HAM_rosendahl', 'MSK', 'HAM_vienna_dias')
CLASS_CODES = ('MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC')
CLASS_NAMES = ('Melanoma', 'Melanocytic nevi', 'Basal cell carcinoma', 'Actinic keratosis',
               'Benign keratosis', 'Dermatofibroma', 'Vascular lesions', 'Squamous cell carcinoma')
TEMPLATE = 'This is a dermoscopic image of {class_name}.'
MEAN = (.48145466, .4578275, .40821073)
STD = (.26862954, .26130258, .27577711)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT/'dataset/fed-isic2019'
DEFAULT_ASSETS = ROOT/'checkpoints/CLIP'
SOURCE_FILES = (
    'main_clip.py',
    'alg/CLIP/unified.py',
    'network/CLIP/unified.py',
    'network/CLIP/unified_lora.py',
    'network/common/pego.py',
    'datautil/clip/clip_unified.py',
    'datautil/clip/isic_split.py',
    'datautil/__init__.py',
    'datautil/clip/__init__.py',
    'util/clip/protocol.py',
    'util/clip/metrics.py',
    'util/clip/federated_efficiency.py',
    'util/common/benchmark_protocol.py',
    'network/CLIP/unified_prompt.py',
    'network/common/trip_routing.py',
    'network/CLIP/unified_adapter.py',
    'network/CLIP/fedmedclip_mlp.py',
    'util/clip/fedmedclip_codec.py',
    'util/common/generalization_adjustment.py',
    'network/CLIP/fedspu.py',
    'alg/CLIP/unified_fedspu.py',
    'util/clip/fedspu.py',
    'network/CLIP/unified_selective.py',
    'alg/CLIP/unified_selective.py',
    'util/common/layer_selection.py',
    'util/__init__.py',
    'util/clip/__init__.py',
    'util/common/__init__.py',
    'util/common/randomness.py',
)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    temporary.replace(path)


@lru_cache(maxsize=1)
def source_identity():
    files={name:sha256_file(ROOT/name) for name in SOURCE_FILES}
    return {'files_sha256':files,
            'sha256':hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()}




def selection_metric(method):
    return 'P_val' if OBJECTIVES[method] == 'P' else 'G_val'


def cpu_snapshot(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().to(device='cpu',copy=True)
    if isinstance(value,dict):return {k:cpu_snapshot(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_snapshot(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_snapshot(v) for v in value)
    return value


def recipe(args):
    full = args.alg == 'fedavg'
    prompt = args.alg in PROMPT_METHODS
    adapter = args.alg in ADAPTER_METHODS
    result = {
        'version': VERSION, 'method': args.alg, 'objective': OBJECTIVES[args.alg],
        'selection_metric': selection_metric(args.alg),
        'precision': {'parameters': 'fp32', 'forward_backward': 'fp32', 'optimizer': 'fp32',
                      'amp': False, 'tf32': False, 'quantized': False},
        'loss': {'classification': 'CrossEntropyLoss', 'weight': None, 'label_smoothing': 0.,
                 'reduction': 'mean', 'pego_lambda': args.pego_lambda if args.alg == 'fedpego' else 0.},
        'optimizer': {'name': 'AdamW', 'base_lr': args.lr, 'betas': [.9, .999], 'eps': 1e-8,
                      'weight_decay': args.weight_decay, 'lifecycle': 'persistent_per_client',
                      'weight_decay_scope': 'all_trainable_parameters', 'state_aggregation': False},
        'schedule': {'name': 'cosine', 'eta_min': args.eta_min, 'unit': 'client_optimizer_step',
                     'horizon': 'max_rounds * local_epochs * ceil(client_train_images/batch)',
                     'restart_at_round': False, 'warmup': False, 'gradient_clipping': False},
        'model_scope': ('all_original_dual_tower_parameters_including_logit_scale' if full else
                        'independent_Q_K_V_LoRA_on_all_12_layers_of_both_towers'),
        'lora': None if full else {'rank_budget': 16, 'groups': 4 if args.alg == 'fedpego' else 1,
                   'group_rank': 4 if args.alg == 'fedpego' else 16, 'scale': 1., 'dropout': 0.,
                   'A_init': 'Kaiming_uniform_a_sqrt5', 'B_init': 'zero', 'bias': 'frozen_original_only',
                   'initialization_alignment': 'rank16_A_split_by_rows_for_PEGO', 'targets': 72},
        'text': {'template': TEMPLATE, 'class_names': list(CLASS_NAMES),
                 'context_length': 256 if args.backbone == 'biomedclip' else 77,
                 'cache': False, 'native_pooling_mask_positions_projection': True},
        'logit_scale': 'train_pretrained_value' if full else 'freeze_pretrained_value',
        'head': 'native_normalized_image_text_similarity; no_new_classifier',
        'preprocessing': {'rgb': True, 'size': [224, 224], 'resize': 'bicubic_antialias',
                          'crop': False, 'mean': list(MEAN), 'std': list(STD), 'normalize_times': 1,
                          'train_hflip': .5, 'train_vflip': .5, 'train_rotate_degrees': 15.,
                          'rotation_interpolation': 'bilinear', 'rotation_expand': False,
                          'rotation_fill': [123,117,104], 'brightness': [.9,1.1], 'contrast': [.9,1.1],
                          'evaluation_random_augmentation': False},
        'randomness': 'independent_init_shuffle_augmentation_streams; augmentation_by_seed_round_client_image',
        'aggregation': 'sample_weighted_A_only_private_B' if args.alg == 'fedsalora' else 'sample_weighted_all_trainable',
        'fedsa_global': 'temporary_equal_mean_visible_B; no_private_overwrite' if args.alg == 'fedsalora' else None,
        'bacc': 'macro_recall_over_true_present_classes; retain_all_eight_prediction_candidates',
        'budget': {'rounds': args.rounds, 'batch': args.batch, 'local_epochs': args.local_epochs,
                   'evaluation_interval': args.eval_every, 'minimum_rounds': args.min_train_rounds,
                   'patience': args.patience, 'min_delta_stop_only': args.min_delta,
                   'checkpoint_every': args.checkpoint_every, 'keep_last_batch': True},
        'efficiency': {'auxiliary_state':'explicit_fixed_and_private_checkpoint_tensors',
                       'ga_feedback':'two_float64_validation_scores_per_source_per_round; included_once_in_total',
                       'global_validation_distribution':'FedSA: upload_private_B_and_download_temporary_mean_B; '
                           'FedSPU: download_complement_of_post_broadcast_mask; other_methods_reuse_broadcast',
                       'expert_parameters':'report_separately_as_subset_of_shared_trainable_parameters',
                       'initial_base_distribution':False,
                       'final_test':'offline_best_checkpoint_replay; no_repeated_model_transfer',
                       'transport_headers':False},
    }
    if args.alg in LORA_METHODS:
        result['lora'].update(factor_storage='explicit_A_B_in_training_checkpoints_and_communication',
            aggregation='matching_factors_and_group_indices; never_average_BA',
            original_dropout=False, original_parameters_frozen=True,
            inference='native_W0_plus_delta; original_weight_and_private_factors_unchanged')
        result['budget']['singleton_training_batch']='train_with_actual_size; classification_CE'
        if args.alg=='fedpego':
            result['loss']['pego']={'preserve':'sum_g sum_abs(W0 @ (B_g A_g).T)',
                'diversify':'sum_g<h sum_abs((B_g A_g) @ (B_h A_h).T)',
                'scope':'each_of_72_projections_independently; sum_over_all',
                'normalization':None,'precision':'fp32','activation_recomputation':'per_projection'}
    if prompt:
        result['lora'] = None
        result['model_scope'] = 'shallow_text_context_only; original_dual_tower_and_logit_scale_frozen'
        result['aggregation'] = ('equal_visible_clients_ctx' if args.alg == 'promptfl' else
                                 'sample_weighted_sigma_only_private_U_V' if args.alg == 'fedpgp' else
                                 'sample_weighted_matching_prompt_experts')
        result['schedule'].update(eta_min=args.eta_min, warmup=True,
            warmup_steps='ceil(client_train_images/batch); first_local_epoch_only',
            warmup_lr=args.prompt_warmup_lr, cosine_horizon='total_budget_steps_minus_warmup_steps')
        result['text'].update(template='[START] [learned_context] {class_name}. [END] [PAD]',
            frozen_reference_template=TEMPLATE, cache='only_frozen_reference; learned_text_reencoded_each_forward')
        result['prompt'] = {'tokens':args.prompt_tokens, 'width':768 if args.backbone == 'biomedclip' else 512,
            'position':'shallow_after_start_before_class', 'class_specific':False, 'dropout':0.,
            'init':'Normal(0,0.02); paired_direct_context_and_sigma; independent_experts',
            'original_dropout':False, 'native_positions_mask_pooling_projection':True,
            'pgp':{'rank':args.pgp_rank,'mu':args.pgp_mu,'temperature':args.pgp_temperature,
                   'private':['U','V'], 'global':'sigma_only',
                   'contrast':'CE([cos(reference,shared),cos(shared,personal)]/temperature,0)',
                   'reference':'frozen_common_class_template', 'classification_supervision':'personal_only'}
                  if args.alg == 'fedpgp' else None,
            'trip':{'experts':args.trip_experts,'effective_tokens':args.prompt_tokens,
                    'stored_vectors':args.trip_experts*args.prompt_tokens,'alpha':args.trip_alpha,'temperature':1.,
                    'route_tokens':'last_vision_block_before_final_norm_and_projection; CLS_and_patches',
                    'routing':'per_image_capacity_clustering_Hungarian_fixed_orthogonal_keys',
                    'capacity_train':args.trip_capacity_train,'capacity_infer':args.trip_capacity_infer,
                    'iterations':args.trip_cluster_iters,'eta':1e-4,'tol':1e-4,
                    'teacher':'frozen_same_backbone_common_class_template',
                    'loss':'soft_target_CE; log_KL(teacher||student)_separately',
                    'historical_model_average':False,'text_chunk':args.prompt_text_chunk,
                    'text_activation_checkpointing':True}
                   if args.alg == 'tripclip' else None}
        result['loss'].update(pgp_mu=args.pgp_mu if args.alg == 'fedpgp' else 0.,
                              trip_alpha=args.trip_alpha if args.alg == 'tripclip' else 0.)
    if adapter:
        result['lora']=None
        result['model_scope']='visual_output_FAM_and_method_private_classifier; all_original_dual_tower_parameters_frozen'
        result['text']['cache']='frozen_common_template_features'
        result['loss']['classification']=('private_CrossEntropyLoss' if args.alg=='fedmedclip' else None)
        result['loss']['native_contrastive']='symmetric_BxB_pair_CE; repeated_class_texts_retained; no_cross_client_negatives'
        result['loss']['fedmedclip_mutual_kl']=.04 if args.alg=='fedmedclip' else 0.
        result['schedule'].update(warmup=True,warmup_lr=args.adapter_warmup_lr,
            warmup_steps='first_local_epoch_eligible_batches',
            horizon='max_rounds * local_epochs * eligible_batches_per_epoch',
            cosine_horizon='total_budget_steps_minus_warmup_steps')
        result['budget']['singleton_training_batch']='skip_and_report; no_optimizer_or_scheduler_update'
        result['aggregation']=('equal_visible_clients_FP16_zlib_shared_FAM' if args.alg=='fedmedclip' else
                               'GA_dynamic_weights_equal_initialization' if args.alg=='fedclipga' else
                               'sample_weighted_shared_FAM')
        result['adapter']={'width':512,'dropout':0.,'normalization':'native_feature_gating_then_L2',
            'initialization':'Linear_defaults; paired_FedCLIP_and_GA; same_initial_state_per_client',
            'fedmedclip':{'shared':'masked_FAM','private':'masked_MLP_and_BN_state',
                'gradient_estimator':'bounded_STE_abs_score_le_1; forward_threshold_0.01',
                'mutual_kl':'bidirectional_mean; batch_axis_softmax; T=2; coefficient=.04; no_detach',
                'P':'entropy_fusion_FAM_scale100_and_private_MLP','G_U':'shared_FAM_only',
                'wire_format':'published_FP16_plus_zlib; decoded_parameters_and_compute_FP32'} if args.alg=='fedmedclip' else None,
            'ga':{'source':'MediaBrain-SJTU/FedDG-GA@8d03a24','feedback':'visible_validation_BACC_after_minus_before',
                'centering':False,'initial_weights':'equal_visible_clients','step_size':args.ga_step_size,
                'step_schedule':'base-(zero_based_round-1)*base/max_rounds',
                'update':'clip(w-gap/max_abs_gap*step/M,0,1); renormalize; applies_next_round',
                'guards':'zero_gap_or_zero_mass_keep_previous_weights',
                'source_adaptation':'accuracy_to_BACC; hardcoded_3_to_visible_client_count; no_extra_round',
                'feedback_wire_format':'two_little_endian_float64_scores_per_source; 16_bytes_per_round',
                'validation_role':'algorithm_feedback_and_selection; test_U_excluded'} if args.alg=='fedclipga' else None}
    if args.alg in SELECTIVE_METHODS:
        result['lora']=None
        result['model_scope']='original_parameters_of_12_vision_blocks; text_embeddings_projections_logit_scale_frozen'
        result['text']['cache']='frozen_common_template_features'
        result['optimizer'].update(eps=1e-4,lifecycle='recreated_each_client_communication_round',
            weight_decay_scope='selected_original_coordinates_only')
        result['selective']={'blocks':12,'tensors_per_block':16,'candidate_tensors':192,
            'QKV':'independent_original_weight_bias; concatenation_preserves_pretrained_values',
            'original_dropout':False,'warmup':False,'gradient_clipping':False,
            'efficiency':'per_round_active_parameters; cumulative_union; probe_selection_teacher_costs',
            'gradient_path':'complete_vision_forward; frozen_layers_transmit_gradients'}
        if args.alg=='lastkblocks':
            result['aggregation']='per_block_sample_weighted_selected_contributors; broadcast_updated_union; P=G'
            result['selective'].update(method='Selective_Layer_FT',blocks_per_client=1,balance=10.,
                probe='one_complete_training_pass_per_client_per_round; no_parameter_update',
                scores='sum_of_independent_batch_gradient_squared_norms_per_block',
                selection='released_joint_binary_disagreement_objective; exact_MILP; fill_to_budget',
                private_parameters=False)
        elif args.alg=='clipast':
            result['aggregation']='sample_weighted_common_selected_tensors; broadcast_to_all_visible_clients; P=G'
            result['selective'].update(method='FedAvg_CLIP_AST',top_k_per_block=6,search_epochs=1,
                selection='sample_weighted_mean_of_client_mean_reciprocal_sqrt_uncorrected_Adam_second_moment_plus_eps',
                score_ties='stable_native_OpenAI_candidate_order; take_last_K',
                search_optimizer='independent_same_AdamW_recipe; own_one_epoch_cosine_to_zero',
                phase_transition='restore_pretrained_weights; discard_search_moments; reset_formal_step_counter',
                teacher='immutable_pretrained_visual_tower_and_cached_text; FP32_eval_no_grad',
                private_parameters=False)
            result['loss'].update(image_L1=1.,text_consistency=0.,prediction_KL=1.,
                KL_direction='teacher_to_student',KL_reduction='sum_divided_by_B_times_C')
    if args.alg=='fedspu':
        result['aggregation']='per_coordinate_sample_weighted_active_contributors; uncovered_server_retains_history'
        result['selective'].update({'method':'FedSPU','source':'AAAI2025_Algorithm1; ZiruNiu0/FedSPU',
            'neuron_fraction':args.spu_neuron_fraction,'encoder':'vision_only','scope':'all_original_block_parameters',
            'mask':'active_input_AND_output_endpoints; tied_residual_stream; per_block_QKV_and_FFN_neurons',
            'inactive_updates':'no_gradient_moment_or_decay_update',
            'local_history':'full_candidate_state_per_client; only_selected_server_coordinates_replace_history',
            'broadcast':'prefetch_next_round_partial_download_before_P_evaluation; reuse_saved_mask_next_round',
            'global_model':'server_candidate_state; no_averaging_of_personal_models',
            'early_client_exit_ES':False,'selection_uses_data':False,
            'optimizer_workspace':'packed_active_coordinates; moments_discarded_at_round_boundary',
            'communication':'FP32_active_values_plus_int64_neuron_indices_each_direction',
            'efficiency':'report_active_candidate_and_cumulative_union; dense_forward_backward'})
    return result
