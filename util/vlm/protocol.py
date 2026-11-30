"""Versioned, non-quantized LLaVA-Med/NeXT federated experiment contract."""
from pathlib import Path
from util.common.randomness import repr_seed_for as seed_for
from util.vlm.optimization import BETAS, EPS, WEIGHT_DECAY, WARMUP_RATIO, schedule_scale
from util.vlm.answer_metrics import metric_contract
import hashlib
import json
import random
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
VERSION = 'vlm_mistral_dual_fp32_master_v5'
METHODS = ('fedavg_vlm', 'fedavglora_vlm', 'fedsalora_vlm', 'fedpego_vlm')
OBJECTIVES = dict(zip(METHODS, ('G', 'G', 'P', 'U')))
BACKBONES = {
    'llava_med': {'model': 'microsoft/llava-med-v1.5-mistral-7b',
        'revision': '91bb16c122001ddc9cf1fd36ce1dae09448943a2',
        'source': 'https://github.com/microsoft/LLaVA-Med.git',
        'code_revision': '30697ca50b5c29a8e955c99330b259776aef27b9', 'source_dir': 'LLaVA-Med'},
    'llava_next': {'model': 'liuhaotian/llava-v1.6-mistral-7b',
        'revision': 'f13b6254afb9d96a82e6f568d7a01101923b3ed9',
        'source': 'https://github.com/haotian-liu/LLaVA.git',
        'code_revision': 'c121f0432da27facab705978f83c4ada465e46fd', 'source_dir': 'LLaVA'},
}
VISION = {'model': 'openai/clip-vit-large-patch14-336',
          'revision': 'ce19dc912ca5cd21c8a653c79e251e808ccabcd1'}
SHORT_ANSWER_EN = 'Answer the question using a single word or phrase.'
SHORT_ANSWER_ZH = '请用一个词或简短短语回答问题。'
SOURCE_FILES = (
    'main_vlm.py',
    'util/vlm/registry.py',
    'util/vlm/protocol.py',
    'util/vlm/optimization.py',
    'util/vlm/metrics.py',
    'util/vlm/answer_metrics.py',
    'util/vlm/llava_med_normalization.py',
    'network/VLM/unified.py',
    'network/VLM/unified_lora.py',
    'network/VLM/pego_vlm.py',
    'alg/VLM/unified.py',
    'datautil/vlm/vlm_unified.py',
    'datautil/vlm/vlm_split.py',
    'datautil/common/split_common.py',
    'datautil/__init__.py',
    'datautil/vlm/__init__.py',
    'datautil/common/__init__.py',
    'network/common/pego.py',
    'util/vlm/training.py',
    'util/common/benchmark_protocol.py',
    'tools/vlm/summarize_vlm_unified.py',
    'util/vlm/queue.py',
    'tools/vlm/run_vlm_benchmark.py',
    'tools/__init__.py',
    'tools/vlm/__init__.py',
    'run_llava_med_benchmark.sh',
    'run_llava_next_benchmark.sh',
    'util/__init__.py',
    'util/vlm/__init__.py',
    'util/common/__init__.py',
    'util/common/randomness.py',
)


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()




def json_write(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def cpu_copy(value):
    if torch.is_tensor(value): return value.detach().to(device='cpu', copy=True)
    if isinstance(value, dict): return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list): return [cpu_copy(v) for v in value]
    if isinstance(value, tuple): return tuple(cpu_copy(v) for v in value)
    return value


def configure_precision(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.benchmark = False


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [])


def restore_rng(state):
    random.setstate(state['python']); np.random.set_state(state['numpy']); torch.set_rng_state(state['torch'])
    if state['cuda']:
        if len(state['cuda']) != torch.cuda.device_count(): raise ValueError('Visible GPU count changed')
        torch.cuda.set_rng_state_all(state['cuda'])


def selection_metric(args):
    if args.selection_policy == 'balanced': return 'balanced_val'
    return 'P_val' if OBJECTIVES[args.alg] == 'P' else 'G_val'


def contract(args):
    if args.selection_policy!='objective':
        raise ValueError('Current VLM protocol requires objective selection: G/U use G_val; P uses P_val')
    return {'version': VERSION, 'method': args.alg, 'backbone': args.backbone,
        'seed': args.seed, 'objective':OBJECTIVES[args.alg],
        'selection_policy': args.selection_policy, 'selection_metric': selection_metric(args),
        'evaluation': metric_contract(),
        'activation_checkpointing':bool(args.gradient_checkpointing),
        'precision': {'quantized': False, 'autocast': 'bf16', 'trainable_master': 'fp32',
            'gradients': 'fp32', 'adam_moments': 'fp32', 'loss_reductions': 'fp32', 'tf32': False},
        'budget': {'rounds': args.rounds, 'batch_size': args.micro_batch, 'micro_batch': args.micro_batch, 'accumulation': args.accumulation,
            'effective_batch': args.micro_batch*args.accumulation, 'local_epochs': 1,
            'eval_every': 1, 'checkpoint_every': 10, 'min_rounds': args.min_train_rounds,
            'patience': args.patience, 'min_delta_stop_only': .001, 'smoke_samples': args.smoke_samples},
        'optimizer': {'name': 'AdamW', 'lr': args.lr, 'projector_lr': args.projector_lr,
            'betas': list(BETAS), 'eps': EPS, 'weight_decay': WEIGHT_DECAY, 'clip_norm': 1.,
            'no_weight_decay': ['bias', 'LayerNorm_and_RMSNorm_weights'],
            'lifecycle': 'rebuild_per_client_per_round; discard_at_round_end', 'state_device': args.optimizer_device,
            'warmup_ratio': WARMUP_RATIO, 'min_lr': 0.,
            'schedule': '10_percent_warmup_linear_to_zero_over_local_epoch_optimizer_steps',
            'schedule_lifecycle': 'restart_per_client_per_round'},
        'loss': {'answer_and_eos_only': True, 'reduction': 'sum_answer_CE / accumulated_valid_answer_tokens',
            'template_boundary_whitespace_supervised': False,
            'pego_lambda': args.pego_lambda if args.alg == 'fedpego_vlm' else 0.},
        'scope': 'all_original_vision_projector_mistral' if args.alg == 'fedavg_vlm' else
                 'clip_effective_23_blocks_QV_and_all_32_mistral_blocks_QV_LoRA_plus_full_pretrained_projector',
        'lora': None if args.alg == 'fedavg_vlm' else {'rank': 16, 'groups': 4 if args.alg=='fedpego_vlm' else 1,
                 'unit_scale': True, 'dropout': 0., 'bias': False, 'aligned_A_B_zero': True,
                 'reference': 'FedDAT_ALBEF_QV_scope_adapted_to_LLaVA',
                 'targets': ['q_proj','v_proj'], 'language_layers': 32,
                 'vision_feature_layer': -2, 'vision_layers': 23,
                 'projector': 'full_shared_training_under_common_protocol'},
        'sequence': {'max_length': args.max_length, 'overflow': 'raise_with_sample_id_no_truncation',
                     'reserve_generation_tokens': 64, 'template': 'official_mistral_instruct',
                     'short_answer_en': SHORT_ANSWER_EN, 'short_answer_zh': SHORT_ANSWER_ZH},
        'image_processing': 'native; Med square padding centered deterministically; NeXT AnyRes spatial_unpad',
        'communication_accounting': 'FP32 logical payload; training upload+broadcast, FedSA validation/test B upload+G broadcast; initial deployment excluded',
        'generation': {'do_sample': False, 'num_beams': 1, 'num_return_sequences': 1,
            'max_new_tokens': 64, 'repetition_penalty': 1., 'no_repeat_ngram_size': 0,
            'stop': 'eos_or_64_new_tokens', 'evaluation_context': 'one_QA_at_a_time'},
        'aggregation': 'train_QA_weighted_shared_A_projector; private_B; global_equal_mean_B' if
            args.alg=='fedsalora_vlm' else 'train_QA_weighted_all_trainable_parameters'}
