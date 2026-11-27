"""Versioned dual-backbone CLIP protocols, independent of legacy runs."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from util.common.randomness import json_seed_for as seed_for

VERSION = 'clip_isic_dual_unified_v1'
LORA_METHODS = ('fedavglora', 'fedsalora', 'fedpego')
FULL_LORA_METHODS = ('fedavg', *LORA_METHODS)
FULL_FT_LR = 1e-5
LORA_LR = 1e-3
FULL_LORA_WEIGHT_DECAY = .1
FULL_FT_ETA_MIN = 0.
LORA_ETA_MIN = 1e-6
PROMPT_METHODS = ('promptfl', 'promptfolio', 'fedpgp', 'tripclip')
DEFAULT_PROMPT_METHODS = ('promptfl', 'promptfolio', 'tripclip')
PROMPT_LR = 6e-4
PROMPT_WEIGHT_DECAY = .1
PROMPT_WARMUP_METHODS = ('fedpgp',)
CONTRASTIVE_ADAPTER_METHODS = ('fedclip','fedmedclip','fedclipga')
OUTPUT_ADAPTER_METHODS = ('clipadapter',*CONTRASTIVE_ADAPTER_METHODS)
ADAPTER_METHODS = ('clipadapter','fedclip','pfedmma','fedmedclip','fedclipga')
DEFAULT_ADAPTER_METHODS = ('clipadapter','pfedmma','fedclip')
PERSISTENT_SELECTIVE_METHODS = ('fedavg_lastk', 'fedspu', 'spiderclip')
SELECTIVE_ADAMW_LR = 6e-5
SELECTIVE_ADAMW_WEIGHT_DECAY = .1
CLASSIFIER_METHODS = (*FULL_LORA_METHODS, *DEFAULT_PROMPT_METHODS, *DEFAULT_ADAPTER_METHODS, *PERSISTENT_SELECTIVE_METHODS)
ACC_MODEL_DIRS = {'biomedclip':'BiomedCLIP_ACC', 'openai_clip':'OpenAI_CLIP_ACC'}
AUC_MODEL_DIRS = {'biomedclip':'BiomedCLIP_AUC', 'openai_clip':'OpenAI_CLIP_AUC'}
ADAPTER_LR = 1e-3
ADAPTER_WEIGHT_DECAY = .1
ADAPTER_ETA_MIN = 0.
ADAPTER_WARMUP_METHODS = ('fedmedclip','fedclipga')
SELECTIVE_METHODS = ('lastkblocks', 'fedspu', 'spiderclip', 'clipast', 'fedavg_lastk')
DEFAULT_SELECTIVE_METHODS = ('lastkblocks', 'fedspu', 'spiderclip')
METHODS = (*FULL_LORA_METHODS, *PROMPT_METHODS, *ADAPTER_METHODS, *SELECTIVE_METHODS)
DEFAULT_METHODS = (*FULL_LORA_METHODS, *DEFAULT_PROMPT_METHODS, *DEFAULT_ADAPTER_METHODS, *DEFAULT_SELECTIVE_METHODS)
BACKBONES = ('biomedclip', 'openai_clip')
EVALUATION_METRICS = ('bacc', 'acc', 'auc')
AUC_PROTOCOL = {
    'name': 'ROC_AUC', 'multi_class': 'ovr', 'average': 'macro',
    'scores': 'FP32_class_probabilities; equal_probability_fusion_when_dual_head',
    'scope': 'complete_client_evaluation_set; never_average_batch_AUCs',
    'undefined_classes': 'exclude_classes_without_positive_or_negative_examples_and_record_indices',
    'all_classes_undefined': 'null_in_details; reject_for_selection_or_capability_scores',
    'ties': 'half_credit',
}
OBJECTIVES = {'fedavg': 'G', 'fedavglora': 'G', 'fedsalora': 'P', 'fedpego': 'U',
              'promptfl':'G', 'promptfolio':'P', 'fedpgp':'P', 'tripclip':'U',
              'clipadapter':'G','fedclip':'U','pfedmma':'P','fedmedclip':'P','fedclipga':'U',
              'lastkblocks':'G','fedspu':'P','clipast':'U','spiderclip':'U','fedavg_lastk':'G'}
METHOD_NAMES = {'fedavg': 'FedAvg (Full FT)', 'fedavglora': 'FedAvg+LoRA',
                'fedsalora': 'FedSA-LoRA†', 'fedpego': 'FedAvg+PEGO-CLIP†',
                'promptfl':'PromptFL', 'promptfolio':'PromptFolio', 'fedpgp':'FedPGP', 'tripclip':'TRIP-CLIP',
                'clipadapter':'FedAvg＋CLIP-Adapter','fedclip':'FedCLIP','pfedmma':'pFedMMA','fedmedclip':'FedMedCLIP','fedclipga':'FedCLIP＋GA†',
                'lastkblocks':'Selective Layer FT†','fedspu':'FedSPU†','clipast':'FedAvg＋CLIP-AST†',
                'spiderclip':'FedAvg＋SPIDER-CLIP†','fedavg_lastk':'FedAvg + Last-k Block FT'}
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
DATASETS = ('isic', 'gdr')
GDR_VERSION = 'clip_gdr_dual_unified_v2'
GDR_CLIENTS = ('APTOS', 'DEEPDR', 'FGADR', 'IDRID', 'MESSIDOR', 'RLDR')
GDR_CLASS_CODES = ('nodr', 'mild_npdr', 'moderate_npdr', 'severe_npdr', 'pdr')
GDR_CLASS_NAMES = ('no diabetic retinopathy', 'mild non-proliferative diabetic retinopathy',
                   'moderate non-proliferative diabetic retinopathy',
                   'severe non-proliferative diabetic retinopathy',
                   'proliferative diabetic retinopathy')
GDR_TEMPLATE = 'This is a fundus photograph showing {class_name}.'


def dataset_spec(dataset='isic'):
    if dataset == 'isic':
        return dict(name=dataset, version=VERSION, clients=CLIENTS, classes=CLASS_CODES,
                    class_names=CLASS_NAMES, template=TEMPLATE, data_root=DEFAULT_DATA)
    if dataset == 'gdr':
        return dict(name=dataset, version=GDR_VERSION, clients=GDR_CLIENTS, classes=GDR_CLASS_CODES,
                    class_names=GDR_CLASS_NAMES, template=GDR_TEMPLATE, data_root=ROOT/'dataset/FedGDR')
    raise ValueError(f'Unknown CLIP dataset: {dataset}')


def spec_for(args):
    return dataset_spec(getattr(args, 'dataset', 'isic'))


SOURCE_FILES = (
    'main_clip.py',
    'alg/CLIP/unified.py',
    'network/CLIP/unified.py',
    'network/CLIP/unified_classifier.py',
    'network/CLIP/unified_lora.py',
    'network/common/pego.py',
    'datautil/clip/clip_unified.py',
    'datautil/clip/isic_split.py',
    'datautil/clip/gdr_split.py',
    'datautil/__init__.py',
    'datautil/clip/__init__.py',
    'util/clip/protocol.py',
    'util/clip/metrics.py',
    'util/clip/federated_efficiency.py',
    'util/common/benchmark_protocol.py',
    'network/CLIP/unified_prompt.py',
    'network/common/trip_routing.py',
    'network/CLIP/unified_adapter.py',
    'network/CLIP/unified_mma.py',
    'network/CLIP/fedmedclip_mlp.py',
    'util/clip/fedmedclip_codec.py',
    'util/common/generalization_adjustment.py',
    'network/CLIP/fedspu.py',
    'alg/CLIP/unified_fedspu.py',
    'util/clip/fedspu.py',
    'network/CLIP/unified_selective.py',
    'network/CLIP/unified_lastk.py',
    'alg/CLIP/unified_selective.py',
    'alg/CLIP/unified_spider.py',
    'util/clip/spider.py',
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


def evaluation_metric(args=None):
    metric = getattr(args, 'eval_metric', 'bacc')
    if metric not in EVALUATION_METRICS:
        raise ValueError(f'Unknown CLIP evaluation metric: {metric}')
    return metric


def metric_model_dir(backbone, metric):
    if metric not in EVALUATION_METRICS:
        raise ValueError(f'Unknown CLIP evaluation metric: {metric}')
    return {'acc': ACC_MODEL_DIRS, 'auc': AUC_MODEL_DIRS}.get(metric, {}).get(backbone, backbone)


def cpu_snapshot(value):
    import torch
    if torch.is_tensor(value):
        return value.detach().to(device='cpu',copy=True)
    if isinstance(value,dict):return {k:cpu_snapshot(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu_snapshot(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu_snapshot(v) for v in value)
    return value


def recipe(args):
    spec = spec_for(args)
    full = args.alg == 'fedavg'
    prompt = args.alg in PROMPT_METHODS
    adapter = args.alg in ADAPTER_METHODS
    result = {
        'version': spec['version'], 'method': args.alg, 'objective': OBJECTIVES[args.alg],
        'selection_metric': selection_metric(args.alg),
        'evaluation': {'metric': evaluation_metric(args),
                       'acc': 'correct_predictions_divided_by_images_within_each_client',
                       'auc': dict(AUC_PROTOCOL),
                       'visible_clients': 'equal_client_mean_for_G_P_and_validation',
                       'unseen': 'all_images_of_the_held_out_client',
                       'selection_and_early_stopping': 'same_metric_as_final_G_P_U_O',
                       'auxiliary_metrics': [m for m in EVALUATION_METRICS if m != evaluation_metric(args)]},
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
        'text': {'template': spec['template'], 'class_names': list(spec['class_names']),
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
        'bacc': ('macro_recall_over_true_present_classes; retain_all_eight_prediction_candidates'
                 if spec['name'] == 'isic' else
                 'macro_recall_over_true_present_classes; retain_all_five_prediction_candidates'),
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
                                 'sample_weighted_ctx_global_only_private_ctx_local' if args.alg == 'promptfolio' else
                                 'sample_weighted_sigma_only_private_U_V' if args.alg == 'fedpgp' else
                                 'sample_weighted_matching_prompt_experts')
        warmup = args.alg in PROMPT_WARMUP_METHODS
        result['schedule'].update(eta_min=args.eta_min, warmup=warmup,
            warmup_steps='ceil(client_train_images/batch); first_local_epoch_only' if warmup else 0,
            warmup_lr=args.prompt_warmup_lr if warmup else None,
            cosine_horizon='total_budget_steps_minus_warmup_steps' if warmup else 'total_budget_steps')
        result['text'].update(template='[START] [learned_context] {class_name}. [END] [PAD]',
            frozen_reference_template=spec['template'], cache='only_frozen_reference; learned_text_reencoded_each_forward')
        result['prompt'] = {'tokens':args.prompt_tokens, 'width':768 if args.backbone == 'biomedclip' else 512,
            'position':'shallow_after_start_before_class', 'class_specific':False, 'dropout':0.,
            'init':'Normal(0,0.02); paired_direct_context_sigma_and_folio_global; independent_local_and_experts',
            'original_dropout':False, 'native_positions_mask_pooling_projection':True,
            'folio':{'theta':args.folio_theta, 'theta_source':'paper_section_6_default_0.2; released_CLI_default_0.4',
                     'shared':['ctx_global'], 'private':['ctx_local'], 'contexts':2,
                     'stored_vectors':2*args.prompt_tokens, 'effective_tokens_per_branch':args.prompt_tokens,
                     'mix':'(1-theta)*L2(text_global)+theta*L2(text_local); no_post_mix_normalization',
                     'classification_supervision':'one_CE_on_mixed_logits; jointly_train_both_contexts',
                     'G_U':'shared_prompt_only; full_pretrained_logit_scale; benchmark_global_readout',
                     'P':'broadcast_shared_prompt_and_client_private_prompt; feature_mixture',
                     'reference_commit':'8f729aab78b27ad78ad441b75deebb0e51d5b26c'}
                    if args.alg == 'promptfolio' else None,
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
        result['budget']['singleton_training_batch']='train_with_actual_size; classification_CE'
    if adapter:
        warmup = args.alg in ADAPTER_WARMUP_METHODS
        paired = args.alg in CONTRASTIVE_ADAPTER_METHODS
        result['schedule'].update(warmup=warmup,
            warmup_lr=args.adapter_warmup_lr if warmup else None,
            warmup_steps=('first_local_epoch_eligible_batches' if paired else
                          'ceil(client_train_images/batch); first_local_epoch_only') if warmup else 0,
            horizon=('max_rounds * local_epochs * eligible_batches_per_epoch' if paired else
                     'max_rounds * local_epochs * ceil(client_train_images/batch)'),
            cosine_horizon='total_budget_steps_minus_warmup_steps' if warmup else 'total_budget_steps')
    if args.alg in CONTRASTIVE_ADAPTER_METHODS:
        result['lora']=None
        result['model_scope']='visual_output_FAM_and_method_private_classifier; all_original_dual_tower_parameters_frozen'
        result['text']['cache']='frozen_common_template_features'
        result['loss']['classification']=('private_CrossEntropyLoss' if args.alg=='fedmedclip' else None)
        result['loss']['native_contrastive']='symmetric_BxB_pair_CE; repeated_class_texts_retained; no_cross_client_negatives'
        result['loss']['fedmedclip_mutual_kl']=.04 if args.alg=='fedmedclip' else 0.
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
    if args.alg == 'clipadapter':
        result['lora']=None
        result['model_scope']='visual_output_residual_adapter_only; all_original_dual_tower_parameters_frozen'
        result['aggregation']='train_sample_weighted_shared_adapter; complete_broadcast; P=G'
        result['text']['cache']='frozen_common_template_features'
        result['budget']['singleton_training_batch']='train_with_actual_size; classification_CE'
        result['adapter']={'method':'CLIP-Adapter','width':512,'bottleneck':128,'reduction':4,
            'structure':'Linear(512,128,bias=False)-ReLU-Linear(128,512,bias=False)-ReLU',
            'mix_ratio':.2,'mix_ratio_trainable':False,'dropout':0.,
            'normalization':'L2(0.2*adapter(raw_visual_output)+0.8*raw_visual_output)',
            'initialization':'official_Linear_defaults; same_initial_state_per_client',
            'reference_commit':'08d07f8b2ecafc6f1479fe636b26d464d7a5574e',
            'source':'gaopengcuhk/CLIP-Adapter/clip_adapter.py; visual_only_released_code',
            'paper_code_difference':'released_code_has_ReLU_after_both_projections; paper_Eq4_only_one',
            'dimension_adaptation':'official_RN50_width1024_to_native_ViTB16_width512; retain_reduction4',
            'shared_parameters':131072,'private_parameters':0,'private_inference_state':False,
            'loss':'class_CE_only; no_batch_contrastive_loss',
            'original_dropout':False,'temperature':'frozen_pretrained_exp_logit_scale'}
    if args.alg == 'pfedmma':
        result['lora'] = None
        result['model_scope'] = 'internal_parallel_dual_tower_adapters; all_original_parameters_frozen'
        result['aggregation'] = 'train_sample_weighted_shared_middles_only; private_up_down_retained'
        result['text']['cache'] = False
        result['budget']['singleton_training_batch'] = 'train_with_actual_size; classification_CE'
        result['adapter'] = {
            'method':'pFedMMA', 'start':args.mma_start, 'end':args.mma_end,
            'bottleneck':args.mma_dim, 'residual_scale':args.mma_scale, 'dropout':0.,
            'structure_source':'official configs/trainers/pFedMMA/vit_b16.yaml; layers 5..12 inclusive',
            'reference_commit':'807b30380d0bf2c66c42840946a0cccf9fcc83b1',
            'shared':'one Linear(r,r)+ReLU per layer; same module in vision and text',
            'private':'separate modality Linear(d,r)+ReLU down and Linear(r,d) up; all biases retained',
            'initialization':'Kaiming_normal_fan_out_relu; zero_bias; identical_state_per_client',
            'placement':'parallel_from_block_input; added_after_complete_native_block',
            'input_norm':'native_ln1_or_norm1; BERT_already_normalized_input_without_extra_norm',
            'gradient_scaling':'GSL(input,alpha); alpha*adapter; GSL(output,1/alpha)',
            'P':'broadcast_shared_middles_plus_client_private_projections',
            'G_U':'temporary_train_sample_weighted_private_projections_plus_shared_middles',
            'global_evaluation_extension':True, 'private_mean_overwrites_client_state':False,
            'loss':'classification_CE_only; no_batch_contrastive_loss',
            'original_dropout':False, 'text_features':'dynamic_native_text_encoding',
        }
        result['efficiency']['global_validation_distribution'] = (
            'upload_private_up_down_and_download_temporary_weighted_mean_per_visible_client; '
            'separate_from_training_shared_only_traffic; included_in_total')
    if args.alg in SELECTIVE_METHODS:
        result['lora']=None
        result['model_scope']='original_parameters_of_12_vision_blocks; text_embeddings_projections_logit_scale_frozen'
        result['text']['cache']='frozen_common_template_features'
        result['optimizer'].update(eps=1e-4,lifecycle='recreated_each_client_communication_round',
            weight_decay_scope='selected_original_coordinates_only')
        if args.alg in PERSISTENT_SELECTIVE_METHODS:
            result['optimizer'].update(eps=1e-8,lifecycle='persistent_per_client',
                checkpoint='FP32_exp_avg_exp_avg_sq_and_per_original_tensor_step')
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
        elif args.alg=='fedavg_lastk':
            result['model_scope']='fixed_last_k_complete_original_vision_blocks; text_embeddings_projections_logit_scale_frozen'
            result['optimizer']['weight_decay_scope']='selected_original_blocks_and_shared_classifier_weight_bias'
            result['aggregation']='sample_weighted_fixed_last_k_blocks; complete_broadcast; P=G'
            result['budget']['singleton_training_batch']='train_with_actual_size; classification_CE'
            result['selective']={
                'method':'FedAvg_Last_k_Block_FT', 'version':'fixed_visual_lastk_v1',
                'blocks':12, 'last_k':args.last_k, 'selected_blocks_one_based':list(range(13-args.last_k,13)),
                'selection':'fixed_before_training; identical_for_all_clients_and_rounds',
                'scope':'complete_Attention_FFN_and_in_block_LayerNorm_weight_bias',
                'QKV':'unchanged_native_parameter_representation',
                'original_dropout':False, 'private_parameters':False,
                'extra_probe_passes':0, 'teacher_forward_passes':0,
                'gradient_path':'native_vision_forward; frozen_final_norm_projection_transmit_gradients',
                'efficiency':'selected_blocks_plus_shared_classifier; fixed_cumulative_union',
            }
        elif args.alg=='spiderclip':
            result['aggregation']='training_sample_weighted_dense_candidate_FedAvg; full_broadcast; P=G'
            result['optimizer']['weight_decay_scope']='all_candidate_coordinates_before_SPIDER_anchor_restore'
            result['selective'].update(method='FedAvg_SPIDER_CLIP',
                reference_commit='197c93454560095ed357e1ebb318c7b2022921fc',
                source='SPIDER/Code/train/SPIDER.py; arXiv:2411.10928; federated_CLIP_adaptation',
                importance='sigmoid((abs(x)-mean(abs(x)))/sample_std(abs(x))); per_original_tensor',
                constant_tensor_guard='all_zero:0; nonzero_constant_or_singleton:0.5',
                specialization='signed_gradient_sum; no_EMA_coefficient; per_client_persistent_across_rounds',
                anchor='immutable_initial_pretrained_visual_blocks; never_round_global',
                mask='G>I: G/(G+I), else 0; divide_positive_mean; clamp_max_1',
                update='every_local_step: dense_AdamW_then_anchor*(1-mask)+updated*mask',
                optimizer_moments='dense_candidates_and_shared_head; persistent_per_client; checkpointed; never_aggregated',
                private_parameters=False, private_training_statistics='FP32_gradient_sum; checkpointed; never_aggregated',
                efficiency='dense_candidate_params_and_traffic; nonzero_mask_counts_separately; anchor_rank_gradient_memory',
                extra_probe_passes=0, teacher_forward_passes=0)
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
            'optimizer_workspace':'packed_active_coordinates; gather_scatter_persistent_moments_by_original_coordinate',
            'optimizer_step':'one_persistent_scalar_per_original_tensor; advances_each_local_update',
            'inactive_moments':'retain_without_decay_until_selected_again',
            'communication':'FP32_active_values_plus_int64_neuron_indices_each_direction',
            'efficiency':'report_active_candidate_and_cumulative_union; dense_forward_backward'})
    if getattr(args, 'classifier_head', False):
        if args.alg not in CLASSIFIER_METHODS:
            raise ValueError('Unsupported method for shared classifier-head experiment')
        result['classification_protocol'] = 'dual_classification_CE_1_to_1_v1'
        result['head'] = 'native_image_class_text_branch_plus_trainable_shared_image_Linear'
        result['model_scope'] += '; shared_image_classifier_weight_and_bias'
        total = 'image_text_CE + classifier_CE'
        if args.alg == 'fedpego':
            total += ' + pego_lambda * (preserve + diversify)'
        elif args.alg == 'tripclip':
            total += ' + trip_alpha * debias_soft_target_CE'
        elif args.alg == 'fedclip':
            total += ' + native_pair_contrastive'
        result['loss'].update(
            classification='CrossEntropyLoss',
            image_text='CE_over_all_class_text_logits; BxC',
            classifier='CE_over_image_Linear_logits',
            image_text_weight=1., classifier_weight=1.,
            native_pair_contrastive_weight=1. if args.alg=='fedclip' else 0., total=total)
        result['classifier_head'] = {
            'type': 'Linear', 'input_features': 512, 'classes': len(spec['classes']),
            'bias': True, 'trainable': True, 'input': 'L2_normalized_projected_image_features',
            'feature_source': 'after_method_visual_adaptation' if adapter else 'native_image_projection',
            'initialization': 'server_initializes_once_then_broadcasts; torch_Linear_default_independent_seed_stream; '
                              'same_for_all_methods_given_backbone_dataset_seed',
            'aggregation': 'train_sample_weighted_shared_weight_and_bias',
            'optimizer': 'same_per_client_persistent_AdamW_and_schedule_as_method_trainables',
            'selective_policy': ('fully_active_shared_head; no_neuron_mask_or_pretrained_anchor_restore'
                                 if args.alg in PERSISTENT_SELECTIVE_METHODS else None),
            'parameters': 513 * len(spec['classes']),
            'G_P_U': 'same_broadcast_head_on_each_capability_model_image_features',
        }
        result['evaluation'].update(
            prediction='equal_mean_of_branch_softmax_probabilities',
            image_text_probability_weight=.5, classifier_probability_weight=.5,
            reported_loss='negative_log_likelihood_of_fused_probabilities')
        result['aggregation'] = {
            'fedavg':'sample_weighted_all_original_parameters_and_classifier_head',
            'fedavglora':'sample_weighted_LoRA_A_B_and_classifier_head',
            'fedsalora':'sample_weighted_A_and_classifier_head; private_B_retained',
            'fedpego':'sample_weighted_matching_PEGO_factors_and_classifier_head',
            'promptfl':'equal_visible_clients_ctx; train_sample_weighted_classifier_head',
            'promptfolio':'sample_weighted_ctx_global_and_classifier_head; private_ctx_local_retained',
            'tripclip':'sample_weighted_matching_prompt_experts_and_classifier_head',
            'clipadapter':'sample_weighted_adapter_and_classifier_head; complete_broadcast; P=G',
            'pfedmma':'sample_weighted_shared_middles_and_classifier_head; private_up_down_retained',
            'fedclip':'sample_weighted_FAM_and_classifier_head; complete_broadcast; P=G',
            'fedavg_lastk':'sample_weighted_fixed_last_k_blocks_and_classifier_head; complete_broadcast; P=G',
            'fedspu':'per_coordinate_sample_weighted_active_visual_contributors; full_sample_weighted_shared_classifier_head; retain_inactive_visual_history',
            'spiderclip':'sample_weighted_dense_visual_candidates_and_classifier_head; complete_broadcast; P=G',
        }[args.alg]
        if args.alg in PERSISTENT_SELECTIVE_METHODS:
            result['optimizer']['weight_decay_scope'] += '; full_shared_classifier_weight_bias'
        if adapter:
            result['adapter']['loss'] = total
    return result
