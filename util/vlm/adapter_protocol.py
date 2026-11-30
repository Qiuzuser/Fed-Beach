"""Three output Bottleneck Adapter methods on the pinned native LLaVA backbones."""
import copy
import math

from util.vlm.protocol import contract as base_contract, SOURCE_FILES as BASE_SOURCES
from util.vlm.optimization import REFERENCE_LR
from util.vlm.answer_metrics import SELECTION_SCORE

VERSION = 'vlm_mistral_adapter_fp32_v5'
METHODS = ('fedavgadapter_vlm', 'blend_vlm', 'mmapp_vlm')
SUPPORTED_METHODS = (*METHODS,'ditto_vlm','feddgga_vlm')
OBJECTIVES = dict(zip(METHODS, ('G', 'P', 'U')))
OBJECTIVES['ditto_vlm'] = 'P'
OBJECTIVES['feddgga_vlm'] = 'U'
WIDTH = 256
DROPOUT = .05
SOURCE_FILES = (
    *BASE_SOURCES,
    'util/vlm/adapter_protocol.py',
    'network/VLM/unified_adapter.py',
    'network/VLM/blend.py',
    'network/VLM/mmapp.py',
    'alg/VLM/unified_adapter.py',
    'alg/VLM/blend.py',
    'alg/VLM/mmapp.py',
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
    if args.alg not in SUPPORTED_METHODS:
        raise ValueError('Unsupported VLM Adapter method')
    if args.selection_policy != 'objective':
        raise ValueError('VLM Adapter requires objective selection: G/U methods use G_val; BLEND/Ditto use P_val')
    common = copy.copy(args)
    common.alg = 'fedavglora_vlm'
    value = base_contract(common)
    value.update(version=VERSION, method=args.alg, objective=OBJECTIVES[args.alg], lora=None,
        scope='all_32_mistral_FFN_output_bottleneck_adapters_plus_full_pretrained_projector',
        selection_metric='P_val' if OBJECTIVES[args.alg]=='P' else 'G_val',
        aggregation='train_QA_weighted_all_adapters_and_full_projector',
        communication_accounting='FP32 Adapter+Projector upload and broadcast; no private parameters; initial deployment excluded')
    value['selection'] = {
        'score':SELECTION_SCORE,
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
    if args.alg in METHODS:
        value['scope']='23_effective_CLIP_and_32_Mistral_block_output_Adapters_plus_full_shared_Projector'
        value['adapter'].update(count=55,language_count=32,vision_count=23,vision_hidden_size=1024,
            vision_feature_layer=-2,
            placement='after_complete_block_FFN_outer_residual_in_both_encoders',
            residual='z=x+FFN(norm(x)); y=z+up(tanh(down(dropout(z))))',
            placement_reference='FedDAT ALBEF ViT Block.forward; adapted to native CLIP/Mistral block output',
            reference={**REFERENCE,'variant':'LLM-Adapters bottleneck parameterization; FedDAT-inspired block-output placement'})
    if args.alg == 'feddgga_vlm':
        step = getattr(args, 'ga_step_size', .2)
        if not math.isfinite(step) or step < 0:
            raise ValueError('ga_step_size must be finite and nonnegative')
        value['aggregation'] = 'GA_dynamic_weights_shared_by_all_Adapter_and_Projector_tensors'
        value['communication_accounting'] = 'FP32 Adapter+Projector upload/broadcast plus two FP64 GA scores per visible client/round; initial deployment excluded'
        value['ga'] = {
            'state_version': 'vlm_adapter_ga_released_accuracy_v1', 'base_step_size': step,
            'initial_weights': 'equal across visible clients; not multiplied by train QA counts',
            'feedback': 'QA-weighted Open Recall + Closed substring Acc on identical visible validation QA, local before aggregation and global after broadcast',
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
        value['optimizer']['lifecycle']='rebuild_per_client_per_branch_per_round; discard_at_branch_end'
        value['optimizer']['schedule_lifecycle']='restart_per_client_per_branch_per_round'
        value['loss']['auxiliary']='personal only: lambda/2 * squared_L2_sum(v_i - detached_round_start_w)'
        value['ditto']={
            'state_version':'ditto_adapter_branches_v2', 'lambda':coefficient, 'fold':args.unseen,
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
    if args.alg == 'blend_vlm':
        for name in ('blend_gamma','blend_lambda'):
            coefficient = getattr(args,name)
            if not math.isfinite(coefficient) or not 0<=coefficient<=1:
                raise ValueError(f'{name} must be finite and in [0,1]')
        if args.blend_loss_chunk_tokens<1:raise ValueError('BLEND loss chunk must be positive')
        value['scope'] = 'shared_32_Mistral_and_23_CLIP_block_output_adapters_plus_shared_Projector_and_private_visual_projection_adapter'
        value['aggregation'] = 'train_QA_weighted_shared_language_and_visual_adapters_and_Projector; private_projection_adapter_retained'
        value['communication_accounting'] = 'FP32 shared Adapter+Projector upload/broadcast; private projection Adapter stays local; initial deployment excluded'
        value['evaluation_models'] = 'G/U use shared visual path; P uses native-scale shared/private projected visual-token fusion'
        value['loss'].update(reduction='((1-lambda)*anchor_CE_sum + lambda*fusion_CE_sum) / answer_EOS_tokens',
                             vocabulary_chunk_tokens=args.blend_loss_chunk_tokens)
        value['blend'] = {
            'adaptation_version':'blend_llava_dual_block_output_v2',
            'reference_repository':'https://github.com/payamsiabd/BLEND',
            'reference_commit':'42d5ccc7f793e31a9896d24a2cccbe964ed93111',
            'reference_paper_sha256':'8469f7e32585fded4c949ea74e97fd123bf98159e0f63dc8de788ce75914cc15',
            'gamma':args.blend_gamma, 'lambda':args.blend_lambda,
            'default_source':'paper main experiments gamma=0.09/lambda=0.2; repository CLI defaults are 0.90/0.50',
            'language_adapters':'same 32 complete-block output Adapters and initialization as FedAvgAdapter',
            'visual_adapters':{'count':23,'hidden_size':1024,'bottleneck_size':WIDTH,
                'placement':'after complete CLIP block FFN residual through penultimate hidden state; unused last layer has no Adapter',
                'activation':'Tanh','bias':False,'dropout':DROPOUT,'scale':1.,
                'initialization':'both projections Normal(0,0.02)'},
            'private_projection_adapter':{'hidden_size':1024,'bottleneck_size':WIDTH,'activation':'ReLU','bias':True,
                'placement':'native selected vision patch features before shared Projector',
                'initialization':'author Kaiming down, zero up, zero biases; identity residual'},
            'fusion':'(1-gamma)*Projector(z) + gamma*Projector(z + private_adapter_delta(z)); preserve native token scale',
            'CLIP_normalization_adaptation':'no CLIP cosine-classifier unit normalization or CLS token selection at the LLaVA input',
            'projector_adaptation':'full shared pretrained Projector remains trainable under common VLM recipe',
            'training':'one joint optimizer/local epoch; two supervised answer/EOS CE branches; no frozen teacher KL',
            'visual_reuse':'one preprocessing/vision pass per batch; differentiable projected-feature replay through native packing',
            'generation':'G/U shared path; P fused path; private Adapter never applied to text/padding/image_newline tokens',
        }
    if args.alg == 'mmapp_vlm':
        train_scale,test_scale,weight = args.mmapp_train_scale,args.mmapp_test_scale,args.mmapp_weight
        if not math.isfinite(train_scale) or train_scale<=0:
            raise ValueError('mmapp_train_scale must be finite and positive')
        if not math.isfinite(test_scale) or not 0<test_scale<train_scale:
            raise ValueError('mmapp_test_scale must be finite, positive and below the training scale')
        if not math.isfinite(weight) or weight<0:
            raise ValueError('mmapp_weight must be finite and nonnegative')
        if args.mmapp_loss_chunk_tokens<1:raise ValueError('MMA++ loss chunk must be positive')
        value['scope'] = '23_CLIP_and_32_Mistral_block_output_MMA_Adapters_with_shared_middle_projections_plus_full_Projector'
        value['adapter'].update(modality_branches=2,
            scale={'train':train_scale,'test':test_scale,'reference':'Uniform[0,train)'},
            shared_bottleneck='one 256x256 projection per language layer; shared by its image/text branches and same-index visual block for indices 0..22',
            residual='z=original_complete_block_output; y=z+alpha*up_m(tanh(shared(tanh(down_m(dropout(z))))))',
            initialization='five projections per language layer and two extra projections per visual layer Normal(0,0.02); no biases or zero initialization',
            initialization_alignment='MMA++-specific CPU generator, independent of client and training RNG',
            reference='MMA++ method reference below; block-output placement and bottleneck recipe follow FedAvgAdapter')
        value['loss'].update(auxiliary='lambda*(negative_visual_cosine_sum+negative_context_cosine_sum)/QA',
            reduction='answer_EOS_CE_sum/answer_EOS_tokens + QA_normalized_scale_consistency',
            vocabulary_chunk_tokens=args.mmapp_loss_chunk_tokens)
        value['mmapp'] = {
            'adaptation_version':'mmapp_llava_dual_block_outputs_v2',
            'reference_repository':'https://github.com/ZjjConan/VLM-MMApp',
            'reference_commit':'63590baceca77fa4f57cc5534bfd48dd94d085b7',
            'reference_file':'trainers/mmadapter_pp.py',
            'reference_file_sha256':'68c8982fa95fee18354ccec1efff521848509773c2412dbc30978929e3272cbc',
            'reference_paper_sha256':'9badf64a6c17ecf262b956f4a6306994e8b8ccb162ae088a8abe00130c85ff65',
            'train_scale':train_scale,'test_scale':test_scale,'weight':weight,
            'default_source':'official configs/trainers/MultiModalAdapterPP/x2d.yaml: alpha1=.01, alpha_test=.005, lambda=1',
            'reference_scale':'one uniform [0,alpha1) draw per training batch; same draw for visual and language blocks',
            'scale_selection':'fixed in run identity before any validation/U; no target-time adjustment',
            'scope_adaptation':'23 visual block-output branches plus image/text token branches in all 32 LLM block outputs',
            'shared_layer_mapping':'visual block i shares the middle projection of language block i for i=0..22; later language layers retain image/text sharing',
            'visual_readout':'mean final decoder states over the native packed image span, including native image_newline tokens',
            'text_readout':'final pre-answer context position; never first supervised label or answer pooling',
            'reference_branch':'same weights; recompute vision and context-only packing at reference scale under no_grad, then no-grad decoder; no separate teacher',
            'projector':'complete shared pretrained Projector, common LR; task and student consistency gradients',
            'recipe_adaptation':'55 complete-block outputs, width256, Tanh, no bias, input dropout.05, Normal(0,.02); original uses upper CLIP layers/ReLU/bias/shared-layer dropout',
            'dropout':'training-only Adapter input dropout, independent reference pass; frozen attention/FFN dropout remains disabled',
            'checkpointing':'capture immutable decoder token masks and both encoders residual scales inside each checkpoint invocation',
            'generation':'fixed test scale for prefill and every cached text step; greedy native 64-token/EOS policy',
        }
    return value
