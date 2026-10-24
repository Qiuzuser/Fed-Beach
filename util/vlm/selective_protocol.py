"""Shared native Selective recipe with method-specific selection and aggregation."""
import copy
import importlib.metadata
import math

from util.vlm.protocol import contract as base_contract, SOURCE_FILES as BASE_SOURCES

VERSION='vlm_mistral_selective_fp32_v2'
METHODS=('selectivelayer_vlm','fedspu_vlm','spider_vlm')
REFERENCE_LR=2e-5
SOURCE_FILES = (
    *BASE_SOURCES,
    'util/vlm/selective_protocol.py',
    'network/VLM/fedspu.py',
    'util/vlm/fedspu.py',
    'alg/VLM/fedspu.py',
    'network/VLM/unified_selective.py',
    'alg/VLM/unified_selective.py',
    'util/vlm/selective_optimization.py',
    'util/common/layer_selection.py',
    'network/VLM/spider_vlm.py',
    'network/VLM/selective_vlm.py',
    'tools/vlm/summarize_vlm_unified.py',
    'requirements-vlm-unified.txt',
)
REFERENCE={
    'paper':'https://ojs.aaai.org/index.php/AAAI/article/view/34172',
    'paper_sha256':'178c214cd766923017e8ed5e6b678ec4cddcc8276a921c56205500b8dfd595fc',
    'repository':'https://github.com/ZiruNiu0/FedSPU',
    'commit':'a84aee82a31e9e0e6d6ee28367ef48e550f8801b',
    'source_sha256':{
        'CIFAR10/spues.py':'0e3d35f41f421cfcc91f2a588d40d8e477ae1f163f8c46e71590cf15e98be43d',
        'CIFAR10/spues_client.py':'07aa02e26c786fe73c13401f7f06f564e91f74fa37fa552083f767be44cb1293',
        'CIFAR10/util.py':'a4e4a35fa8d9b4d3d08fe0696afedfcf8e5b6f681591f9fbb4f8dc6f1e94f037'},
}


def contract(args):
    if args.alg not in METHODS:raise ValueError('Unsupported native VLM Selective method')
    if args.selection_policy!='objective':raise ValueError('Selective uses G_val for Layer FT/SPIDER and P_val for FedSPU')
    fraction=args.spu_target_fraction
    if not math.isfinite(fraction) or not 0<fraction<=1:
        raise ValueError('spu_target_fraction must be in (0,1]')
    if args.lr!=args.projector_lr:raise ValueError('Selective uses the same LLM and Projector learning rate')
    if not math.isfinite(args.sel_balance) or args.sel_balance<0:raise ValueError('sel_balance must be finite and nonnegative')
    common=copy.copy(args);common.alg='fedavglora_vlm'
    result=base_contract(common)
    result.update(version=VERSION,method=args.alg,objective='P',selection_metric='P_val',lora=None,
        scope='original_parameters_in_all_32_decoder_blocks_plus_full_pretrained_projector',
        aggregation='each_LLM_coordinate_train_QA_weighted_over_active_contributors; full_projector_FedAvg',
        communication_accounting='FP32 active LLM + full Projector + int64 indices upload/download; G evaluation additionally downloads global inactive complement to temporary copies; initial base excluded',
        activation_checkpointing=bool(args.gradient_checkpointing))
    result['optimizer'].update(lifecycle='rebuild_per_client_per_round; discard_at_round_end; cumulative_schedule_retained')
    result['loss']={'answer_and_eos_only':True,'reduction':'CE sum / accumulated valid answer tokens',
                    'template_boundary_whitespace_supervised':False,'auxiliary':None}
    result['selective']={'candidate_type':'original_parameters_only; full_network_retained',
        'frozen':'CLIP, token_embedding, final_outside_block_RMSNorm, lm_head, NeXT_image_newline',
        'LLM_reference_lr':REFERENCE_LR,'projector_reference_lr':REFERENCE_LR,
        'local_epochs':1,'optimizer_boundary_state':'discard moments; retain cumulative schedule',
        'candidate_precision':'persistent FP32; BF16 autocast compute; FP32 gradients/moments/loss/reductions',
        'teacher_cost':0,'selection_teacher':'none'}
    if args.alg!='fedspu_vlm':
        layer=args.alg=='selectivelayer_vlm'
        result.update(objective='G' if layer else 'U',selection_metric='G_val',
            scope='all_32_original_blocks_candidates_plus_full_projector' if layer else 'original_layers_30_31_plus_full_projector',
            aggregation='each_block_QA_weighted_over_selected_contributors; full_projector_FedAvg; union_broadcast' if layer else
                        'dense_candidate_FedAvg_by_train_QA_including_anchor_reverted_coordinates',
            communication_accounting='FP32 selected upload and union download + 32 FP32 scores and 2 int64 selections per client/round; initial base excluded' if layer else
                                     'dense FP32 all-candidate upload/download including anchor coordinates; initial base excluded')
        if layer:
            result['layer_ft']={'blocks_per_client':2,'reselect':'every_round','balance':args.sel_balance,
                'probe':'extra full train epoch; sum independent microbatch mean-answer-CE squared gradient norms in FP32; no updates',
                'probe_rng':'restored before formal training; separate loaders',
                'joint_objective':'released sum(score*x) - lambda*pairwise_binary_disagreement; budget-safe completion',
                'solver':'SciPy/HiGHS MILP; double precision solver input from FP32 scores',
                'scipy_version':importlib.metadata.version('scipy'),
                'evaluation':'G=P after union broadcast; U global',
                'reference':'https://github.com/hiyuchang/fed_sel_tune/tree/66f07d374cce65e3ba29bbd460e6b570efe2199f',
                'optimizer_adaptation':'user AdamW/cosine replaces released SGD; two blocks per client'}
        else:
            result['spider']={'candidate_blocks':[30,31],'projector':'same importance and anchor blending as blocks',
                'anchor':'immutable pretrained FP32 candidates across all rounds',
                'general_importance':'per-tensor sigmoid(sample_zscore(abs(anchor))); all-zero=0; nonzero-constant=0.5',
                'specialized_importance':'same rank of signed sum of normalized, jointly clipped answer gradients',
                'mask':'G>I: G/(G+I), else 0; divide positive mean then clamp(max=1)',
                'update':'after EVERY AdamW step, w=M*w_updated+(1-M)*pretrained_anchor',
                'state':'new AdamW and signed gradient sums each client/round; fixed anchor persists',
                'evaluation':'G=P after dense broadcast; U global',
                'reference':'https://github.com/WenkeHuang/SPIDER/tree/197c93454560095ed357e1ebb318c7b2022921fc',
                'source_choice':'released signed sum; paper 0.85 gradient EMA is not used',
                'optimizer_adaptation':'user 2e-5 both groups, 3% warmup/cosine replaces legacy two LRs/linear'}
        return result
    result['fedspu']={
        'version':'fedspu_llava_v1','target_LLM_scalar_fraction':fraction,
        'default_budget':'2/32 original decoder parameters, excluding always-active Projector',
        'calibration':'nearest shape-induced active scalar count, ties choose lower rate; no data used',
        'mask':'global residual-channel identities; per-block head channels tied across Q/K/V with GQA dimensions; paired SwiGLU hidden units; RMSNorm residual coordinates',
        'sampling':'independent client CPU RNG; sample once per round; fixed within local epoch',
        'broadcast':'sample next training mask at completed round end, download only that LLM subset plus full Projector before P validation',
        'personal_history':'all LLM candidates retained per client in FP32; never replaced by full global blocks',
        'global_uncovered':'retain previous server coordinate',
        'client_exit_ES':False,'evaluation':'G/U server; P post-partial-broadcast client',
        'implementation':'dense original forward/backward; packed active FP32 gradient accumulation and AdamW workspaces; CPU histories and bit-packed coverage',
        'optimizer_adaptation':'user-specified per-round AdamW replaces original stateless SGD',
        'weighting_adaptation':'retained train QA counts, not reference client code len(trainloader) batch counts',
        'reference':REFERENCE,
    }
    return result
