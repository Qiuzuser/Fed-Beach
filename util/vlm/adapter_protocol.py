"""Three output Bottleneck Adapter methods on the pinned native LLaVA backbones."""
import copy
import math

from util.vlm.protocol import contract as base_contract, SOURCE_FILES as BASE_SOURCES

VERSION = 'vlm_mistral_adapter_fp32_v2'
METHODS = ('fedavgadapter_vlm', 'ditto_vlm', 'feddgga_vlm')
OBJECTIVES = dict(zip(METHODS, ('G', 'P', 'U')))
WIDTH = 256
DROPOUT = .05
REFERENCE_LR = 5e-5
SOURCE_FILES = (
    *BASE_SOURCES,
    'util/vlm/adapter_protocol.py',
    'network/VLM/unified_adapter.py',
    'alg/VLM/unified_adapter.py',
    'alg/VLM/ditto_adapter.py',
    'alg/VLM/feddgga_adapter.py',
    'util/common/generalization_adjustment.py',
    'tools/vlm/summarize_vlm_unified.py',
)
REFERENCE = {
    'repository': 'https://github.com/AGI-Edgerunners/LLM-Adapters',
    'commit': '816657208af4db747803f87ba40a4c71383fed7a',
    'source_file': 'peft/src/peft/tuners/bottleneck.py',
    'source_sha256': '4d437331f23d51e4318ffeb61606c2308e183e4a7bc4705bd5c21a9cb17efc25',
    'paper': 'https://arxiv.org/abs/2304.01933',
    'paper_sha256': '42e5adc38d4a762077a7060d3c6b6d84d03c1fca132e3ab2581ef3c1245eac7f',
    'placement_reference': 'https://aclanthology.org/2024.findings-acl.598/',
    'variant': 'output_adapter after each Mistral FFN down_proj; user-specified recipe',
}
DITTO_REFERENCE = {
    'paper':'https://proceedings.mlr.press/v139/li21h.html',
    'paper_sha256':'d23b032d76d9033c641ef475d3c16c97228bcce29bac1e596986bc54a403d8ae',
    'repository':'https://github.com/litian96/ditto',
    'commit':'26d9b29a62f3872dcdf071be08e897607c283bb4',
    'source_file':'flearn/trainers_MTL/ditto.py',
    'source_sha256':'96a4fec01bef5724395b70de5c1a81e3932791c02beb7617e57329f0b17dec55',
}
GA_REFERENCE = {
    'paper': 'https://openaccess.thecvf.com/content/CVPR2023/html/Zhang_Federated_Domain_Generalization_With_Generalization_Adjustment_CVPR_2023_paper.html',
    'paper_sha256': '1998930fd13c8198c135dd76e478d720813c1458982730ba750458b831981ea3',
    'repository': 'https://github.com/MediaBrain-SJTU/FedDG-GA',
    'commit': '8d03a24a2af2155dc0b8978afacfdb659146bf62',
    'source_file': 'utils/weight_adjust.py',
    'source_sha256': 'd696b3d8cf7b181b9cafe29811b2e2c40b7c54c4d51b3a613276d9aedb754292',
    'training_file': 'algorithms/fedavg/train_pacs_GA.py',
    'training_sha256': '068196b152de5064535aa8145de671510119e87e6c51f7fa831310dfae23875a',
}


def contract(args):
    if args.alg not in METHODS:
        raise ValueError('Unsupported VLM Adapter method')
    if args.selection_policy != 'objective':
        raise ValueError('VLM Adapter requires objective selection: G/U methods use G_val; Ditto uses P_val')
    common = copy.copy(args)
    common.alg = 'fedavglora_vlm'
    value = base_contract(common)
    value.update(version=VERSION, method=args.alg, objective=OBJECTIVES[args.alg], lora=None,
        scope='all_32_mistral_FFN_output_bottleneck_adapters_plus_full_pretrained_projector',
        selection_metric='P_val' if OBJECTIVES[args.alg]=='P' else 'G_val',
        aggregation='train_QA_weighted_all_adapters_and_full_projector',
        communication_accounting='FP32 Adapter+Projector upload and broadcast; no private parameters; initial deployment excluded')
    value['selection'] = {
        'score':'All Normalized EM, unrounded visible-client macro mean',
        'best':'save every strictly higher X; retain earlier round on ties',
        'early_stop':'update stop_ref and reset patience only if X > stop_ref + 0.001',
        'diagnostic_only':['balanced_val'], 'test_and_unseen_used':False,
        'same_checkpoint_for':['G','P','U','O'],
    }
    value['optimizer']['adapter_lr'] = args.lr
    value['activation_checkpointing'] = bool(args.gradient_checkpointing)
    value['loss']['auxiliary'] = None
    value['adapter'] = {
        'count':32, 'hidden_size':4096, 'bottleneck_size':WIDTH, 'activation':'Tanh',
        'bias':False, 'extra_layer_norm':False, 'scale':1., 'input_dropout':DROPOUT,
        'placement':'after_FFN_down_proj_before_decoder_outer_residual',
        'residual':'u=FFN(RMSNorm(x)); y=x+u+up(tanh(down(dropout(u))))',
        'initialization':'both projections Normal(0,0.02); neither zero-initialized',
        'initialization_alignment':'method/client-independent CPU generator; same seed gives identical factors',
        'dropout_lifecycle':'enabled only in adapters during local training; disabled in all evaluations/generation',
        'compute':'upstream FP32 dropout input; BF16 autocast linear projections; FP32 master parameters',
        'reference':dict(REFERENCE),
    }
    value['evaluation_models'] = 'G/P/U use the broadcast global Adapter+Projector; P=G'
    if args.alg == 'feddgga_vlm':
        step = getattr(args, 'ga_step_size', .2)
        if not math.isfinite(step) or step < 0:
            raise ValueError('ga_step_size must be finite and nonnegative')
        value['aggregation'] = 'GA_dynamic_weights_shared_by_all_Adapter_and_Projector_tensors'
        value['communication_accounting'] = 'FP32 Adapter+Projector upload/broadcast plus two FP64 GA scores per visible client/round; initial deployment excluded'
        value['ga'] = {
            'state_version': 'vlm_adapter_ga_released_accuracy_v1', 'base_step_size': step,
            'initial_weights': 'equal across visible clients; not multiplied by train QA counts',
            'feedback': 'All Normalized EM on identical visible validation QA, local before aggregation and global after broadcast',
            'update': 'gap=global-local; next=normalize(clip(weight-gap/max(abs(gap))*step/M,0,1))',
            'step_schedule': 'base_step-(zero_based_round-1)*base_step/max_rounds',
            'timing': 'round t feedback changes weights for round t+1; no second aggregation',
            'degenerate_feedback': 'zero gap, zero step, or zero clipped sum retains previous weights',
            'reference_variant': 'released accuracy branch: raw gaps, no mean centering; differs from paper Eq.(3)',
            'validation_selection': 'macro G_val; never GA-weighted validation selection',
            'additional_cost': 'one local validation pass/client/round; reuse common G_val as post-aggregation feedback',
            'reference': dict(GA_REFERENCE),
        }
    if args.alg == 'ditto_vlm':
        coefficient=getattr(args,'ditto_lambda',1.)
        if not math.isfinite(coefficient) or coefficient < 0:
            raise ValueError('ditto_lambda must be finite and nonnegative')
        value['aggregation']='train_QA_weighted_upload_Adapter_and_Projector_only; broadcast_does_not_replace_personal_branch'
        value['communication_accounting']='FP32 upload-branch Adapter+Projector upload/broadcast only; private branch stays local; initial deployment excluded'
        value['evaluation_models']='G/U use global w; P uses retained personal v_i including its own Projector'
        value['budget'].update(local_epochs_scope='per_branch',total_local_epochs_per_client=2)
        value['optimizer']['lifecycle']='persistent_independently_per_client_and_branch'
        value['loss']['auxiliary']='personal only: lambda/2 * squared_L2_sum(v_i - detached_round_start_w)'
        value['ditto']={
            'state_version':'ditto_adapter_branches_v1', 'lambda':coefficient, 'fold':args.unseen,
            'lambda_default':'project preset 1.0, configurable using visible validation only',
            'scope':'all Adapter weights and all Projector weights/biases in both branches',
            'anchor':'immutable round-start global w_t; never locally updated w or next-round w',
            'initialization':'same values, independent FP32 parameter storage',
            'branch_order':['upload','personal'], 'local_epochs_per_branch':1,
            'gradient_order':'normalize answer CE by window tokens; add proximal gradient once; jointly clip; AdamW',
            'private_projector_exception':'personal Projector retained across rounds; only upload Projector communicated',
            'randomness':'upload uses common stream; personal order/dropout use isolated client/fold/round seeds',
            'reference':dict(DITTO_REFERENCE),
        }
    return value
