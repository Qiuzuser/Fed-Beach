"""Versioned contract for shallow input prompts on native Med/NeXT backbones."""
import copy
from util.vlm.protocol import contract as base_contract, SOURCE_FILES as BASE_SOURCES
from util.vlm.optimization import REFERENCE_LR

VERSION = 'vlm_mistral_prompt_fp32_v4'
METHODS = ('promptfl_vlm', 'fedpha_vlm', 'fkgcoop_vlm', 'trip_vlm')
OBJECTIVES = dict(zip(METHODS, ('G', 'P', 'U', 'U')))
OBJECTIVES['fedpgp_vlm'] = 'P'  # Explicit legacy main_vlm.py runs only.
TOKENS = 16
SOURCE_FILES = (
    *BASE_SOURCES,
    'util/vlm/prompt_protocol.py',
    'network/VLM/unified_prompt.py',
    'network/VLM/fedpha.py',
    'network/VLM/kgcoop.py',
    'network/VLM/trip.py',
    'alg/VLM/unified_prompt.py',
    'network/common/trip_routing.py',
    'tools/vlm/summarize_vlm_unified.py',
)


def contract(args):
    if args.alg not in OBJECTIVES:raise ValueError('Unsupported VLM Prompt method')
    if args.prompt_projector!='trainable':raise ValueError('Prompt requires the complete trainable shared Projector')
    if args.selection_policy!='objective':raise ValueError('Prompt selects G_val for PromptFL/f-KgCoOp/TRIP and P_val for FedPHA/FedPGP')
    # Common precision, data/decoding and stopping budgets stay identical.
    common_args = copy.copy(args)
    common_args.alg = 'fedavglora_vlm'
    value = base_contract(common_args)
    value.update(version=VERSION, method=args.alg, objective=OBJECTIVES[args.alg], lora=None,
        selection_metric='P_val' if OBJECTIVES[args.alg] == 'P' else 'G_val',
        scope='shallow_input_prompt_plus_full_pretrained_shared_projector',
        aggregation={'promptfl_vlm':'equal_mean_shared_prompt',
                     'fkgcoop_vlm':'train_QA_weighted_shared_ctx; no_private_prompt',
                     'fedpha_vlm':'train_QA_weighted_ctx_global; private_ctx_local; global_ctx_global_only',
                     'fedpgp_vlm':'train_QA_weighted_sigma; private_U_V; global_sigma_only',
                     'trip_vlm':'train_QA_weighted_corresponding_experts'}[args.alg],
        communication_accounting='FP32 shared prompt and full Projector; private U/V, optimizer states and fixed keys stay local; initial deployment excluded')
    value['aggregation'] += '; train_QA_weighted_shared_projector'
    value['optimizer']['prompt_lr'] = args.lr
    value['optimizer']['projector_lr'] = args.projector_lr
    value['loss'] = {'answer_and_eos_only':True, 'template_boundary_whitespace_supervised':False,
                    'reduction':'CE sum / effective-window answer tokens',
                    'auxiliary':{'promptfl_vlm':None,
                        'fkgcoop_vlm':'kgcoop_weight * knowledge sum / effective-window QA count',
                        'fedpha_vlm':'(pull sum + push sum) / effective-window QA count; unit coefficients',
                        'fedpgp_vlm':'mu * contrast sum / effective-window QA count',
                        'trip_vlm':'anchor * soft_target_CE(frozen_reference, prompt) sum / effective-window answer_EOS tokens'}[args.alg],
                    'vocabulary_chunk_tokens':args.prompt_loss_chunk_tokens}
    value['prompt'] = {
        'effective_tokens':TOKENS, 'dimension':4096, 'placement':'immediately_after_complete_native_image_sequence',
        'depth':'input_only', 'kv_prefix':False, 'dropout':0., 'projector':args.prompt_projector,
        'initialization':'Normal(0,0.02); identical PromptFL/shared sigma; independent nonzero U/V and experts',
        'fedpgp_rank':args.fedpgp_rank if args.alg == 'fedpgp_vlm' else None,
        'fedpgp_mu':args.fedpgp_mu if args.alg == 'fedpgp_vlm' else None,
        'fedpgp_temperature':args.fedpgp_temperature if args.alg == 'fedpgp_vlm' else None,
        'trip_experts':args.trip_experts if args.alg == 'trip_vlm' else None,
        'tokens_per_expert':TOKENS if args.alg == 'trip_vlm' else None,
        'trip_capacity_train':args.trip_capacity_train if args.alg == 'trip_vlm' else None,
        'trip_capacity_infer':args.trip_capacity_infer if args.alg == 'trip_vlm' else None,
        'trip_cluster_iters':args.trip_cluster_iters if args.alg == 'trip_vlm' else None,
        'trip_cache_size':args.trip_cache_size if args.alg == 'trip_vlm' else None,
        'trip_cpu_threads':args.trip_cpu_threads if args.alg == 'trip_vlm' else None,
        'trip_anchor':args.trip_anchor if args.alg == 'trip_vlm' else None,
        'trip_router':'one QA; final frozen CLIP tokens including CLS; concatenate official AnyRes views; fixed prefill routing',
        'reference':'no prompt; immutable pretrained projector and original frozen vision/LLM',
    }
    if args.alg == 'fedpha_vlm':
        value['communication_accounting'] = ('FP32 global prompt and full Projector; local prompts and '
            'optimizer states stay local; initial deployment excluded')
        value['loss']['reduction'] = '(global CE sum + local CE sum) / effective-window answer tokens'
        value['prompt']['initialization'] = 'independent Normal(0,0.02) global/local; same initial pair for all clients'
        value['prompt']['reference'] = None
        value['prompt']['trip_router'] = None
        value['fedpha'] = {
            'adaptation_version':'fedpha_llava_context_v1',
            'reference_commit':'316004f77b98673c474c0282d19075f64c4a0c12',
            'global_tokens':TOKENS, 'local_tokens':TOKENS,
            'svd_ratio':args.fedpha_ratio, 'push_margin':args.fedpha_alpha,
            'svd':'FP32 torch.svd reduced V; cutoff=int(len(S)*(1-ratio)); V[:,cutoff:]',
            'projection':'(local @ V2) @ V2.T; full gradient through global SVD and local prompt',
            'alignment_features':'L2-normalized FP32 final decoder state at last answer-free context token',
            'pull':'mean over QA and hidden dimensions of squared local/projected feature difference',
            'push':'mean over QA of relu(alpha - L2(local_feature - global_feature))',
            'pull_weight':1., 'push_weight':1., 'training_decoder_branches':3,
            'projected_branch':'context only; no answer CE',
            'personal_inference':'local prompt with broadcast shared Projector',
            'global_unseen_inference':'global prompt with broadcast shared Projector',
        }
    if args.alg == 'fkgcoop_vlm':
        value['communication_accounting'] = ('FP32 shared ctx and full Projector; optimizer states and '
            'immutable reference Projector stay local; initial deployment excluded')
        value['prompt']['initialization'] = 'Normal(0,0.02); same initial ctx as PromptFL; identical across clients'
        value['prompt']['trip_router'] = None
        value['kgcoop'] = {
            'adaptation_version':'fkgcoop_llava_context_v1',
            'reference_commit':'ec3a848b46f3c7d0030052f0c8a4401767d8c09f',
            'reference_file':'FLiP/flcore/models/clip/KgCoOp.py',
            'knowledge_weight':args.kgcoop_weight, 'cosine_eps':1e-7,
            'knowledge_loss':'mean_QA(1 - cosine(L2(h_prompt), L2(h_reference))); FP32',
            'features':'final decoder state at last answer-free image/question context token',
            'reference':'no soft prompt; frozen original vision/LLM and immutable pretrained Projector',
            'reference_stop_gradient':True, 'reference_context_only':True,
            'output_distribution_distillation':False,
            'unused_reference_modules':'meta_net, bias_vectors, adapter omitted; no active forward path',
            'inference':'one shared ctx and shared Projector for G/P/U; P=G after broadcast',
        }
    if args.alg == 'trip_vlm':
        value['communication_accounting']='FP32 corresponding prompt experts and complete shared Projector; fixed orthogonal keys and frozen reference stay local'
        value['trip']={
            'adaptation_version':'trip_llava_input_official_soft_ce_v2',
            'reference_repository':'https://github.com/GongShuai8210/TRIP',
            'reference_commit':'7ddd1e5f0a720490f39f6d98f0ebbd2628d1b0bc',
            'reference_paper_sha256':'c30dec161dc8635fea8b249d8e7907dd2e48e5395f2e9b596aca726d50015f5c',
            'reference_model_file':'nets/coop2_NR_data.py',
            'reference_model_sha256':'255d38999813a1a50a3f6e5e56670b258ceb7bb1069de967a71102b665c1d288',
            'reference_router_file':'utils/generate_weights_multi.py',
            'reference_router_sha256':'b705104104d02ef1fb4d18f08f239863ecdbb79e81ea4efee03980c49f3b4198',
            'expert_parameterization':'independent Normal(0,.02) experts; mixture retains 16 input tokens; no deep prompt or KV prefix',
            'routing':'frozen CLIP final tokens including CLS; capacity-constrained clustering and Hungarian matching to fixed orthogonal keys',
            'routing_initialization':'per-QA deterministic local RNG; same keys for every client; no global training RNG consumption',
            'teacher':'same frozen original vision/LLM with immutable pretrained Projector; no soft prompt; matching teacher-forced answer/EOS positions',
            'anchor':'official -p_reference*log(p_prompt) soft-target CE; gradient equals KL(reference || prompt); teacher stop-gradient',
            'temperature':1.,'anchor_weight':args.trip_anchor,
            'anchor_default_source':'official CustomCLIP uses alpha=1 CLI default; paper beta=.8 differs from released training loss',
            'federation':'paper Algorithm 1 QA-weighted corresponding-expert FedAvg plus common shared Projector',
            'server_trajectory_averaging':'not used; common G_val selects a complete single-round checkpoint; published script additionally evaluates BMA/EMA experts',
            'generation':'fixed inference-capacity routing once at prefill; 16 input prompts, ordinary cached greedy decoding',
        }
    return value
