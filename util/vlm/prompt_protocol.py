"""Versioned contract for shallow input prompts on native Med/NeXT backbones."""
import copy
from util.vlm.protocol import contract as base_contract, SOURCE_FILES as BASE_SOURCES

VERSION = 'vlm_mistral_prompt_fp32_v2'
METHODS = ('promptfl_vlm', 'fedpgp_vlm', 'trip_vlm')
OBJECTIVES = dict(zip(METHODS, ('G', 'P', 'U')))
TOKENS = 16
REFERENCE_LR = 1e-4
SOURCE_FILES = (
    *BASE_SOURCES,
    'util/vlm/prompt_protocol.py',
    'network/VLM/unified_prompt.py',
    'alg/VLM/unified_prompt.py',
    'network/common/trip_routing.py',
    'tools/vlm/summarize_vlm_unified.py',
)


def contract(args):
    if args.alg not in METHODS:raise ValueError('Unsupported VLM Prompt method')
    if args.prompt_projector!='trainable':raise ValueError('Prompt v2 requires the complete trainable shared Projector')
    if args.selection_policy!='objective':raise ValueError('Prompt v2 selects G_val for PromptFL/TRIP and P_val for FedPGP')
    # Common precision, data/decoding and stopping budgets stay identical.
    common_args = copy.copy(args)
    common_args.alg = 'fedavglora_vlm'
    value = base_contract(common_args)
    value.update(version=VERSION, method=args.alg, objective=OBJECTIVES[args.alg], lora=None,
        selection_metric='P_val' if OBJECTIVES[args.alg] == 'P' else 'G_val',
        scope='shallow_input_prompt_plus_full_pretrained_shared_projector',
        aggregation={'promptfl_vlm':'equal_mean_shared_prompt',
                     'fedpgp_vlm':'train_QA_weighted_sigma; private_U_V; global_sigma_only',
                     'trip_vlm':'train_QA_weighted_corresponding_experts'}[args.alg],
        communication_accounting='FP32 shared prompt and full Projector; private U/V, optimizer states and fixed keys stay local; initial deployment excluded')
    value['aggregation'] += '; train_QA_weighted_shared_projector'
    value['optimizer']['prompt_lr'] = args.lr
    value['optimizer']['projector_lr'] = args.projector_lr
    value['loss'] = {'answer_and_eos_only':True, 'template_boundary_whitespace_supervised':False,
                    'reduction':'CE sum / effective-window answer tokens',
                    'auxiliary':{'promptfl_vlm':None,
                        'fedpgp_vlm':'mu * contrast sum / effective-window QA count',
                        'trip_vlm':'anchor * KL(prompt || frozen reference) sum / effective-window answer tokens'}[args.alg],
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
    return value
