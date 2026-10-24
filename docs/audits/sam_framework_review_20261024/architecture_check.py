"""CPU audit of both real ViT-B checkpoints, all current methods and seven folds."""
import gc
import hashlib
import json
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import main_sam
from alg.SAM.algs_sam import ALGORITHMS
from datautil.sam.nuclei_sam import get_nuclei_loaders
from datautil.sam.sam_tasks import identify_checkpoint
from network.SAM.sam_adapter import BottleneckAdapter
from network.SAM.sam_fedspu import SAMNeuronSelector
from network.SAM.sam_gps import SAMGPSSelector
from network.SAM.sam_lora import decoder_attentions
from network.SAM.sam_pego import PEGOQVLinear, PEGOProjection
from util.sam.protocol import LORA_METHODS, PROMPT_METHODS, ADAPTER_METHODS, SELECTIVE_METHODS, training_metadata

OUT = Path(__file__).parent


def tensor_hash(tensors):
    digest = hashlib.sha256()
    for tensor in tensors:
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    args = main_sam.parse_args(['--device', 'cpu', '--num_workers', '0'])
    data = []
    expected = [(104, 15, 29), (90, 13, 25), (111, 16, 31), (114, 16, 33),
                (146, 21, 41), (35, 5, 10), (23, 3, 6)]
    for unseen in range(7):
        train, val, test, target = get_nuclei_loaders(args, unseen)
        assert len(target.dataset) == sum(expected[unseen])
        assert set(train) == set(range(7)) - {unseen}
        sizes = {c: (len(train[c].dataset), len(val[c].dataset), len(test[c].dataset)) for c in train}
        assert all(sizes[c] == expected[c] for c in train)
        assert all(loader.batch_size == 4 and not loader.drop_last for loader in train.values())
        image, label = target.dataset[0]
        assert image.shape == (3, 1024, 1024) and label.shape == (1, 256, 256)
        assert image.dtype == label.dtype == torch.float32
        assert 0 <= image.min() <= image.max() <= 1
        assert set(label.unique().tolist()) <= {0., 1.}
        data.append({'held_out': unseen, 'U_images': len(target.dataset), 'source_counts': sizes})
    (OUT/'data_folds.json').write_text(json.dumps({'counts': expected, 'total': [623,89,175],
        'folds': data, 'split': main_sam.split_metadata(args)}, indent=2) + '\n')
    sample = image.unsqueeze(0)
    head_hashes, lora_hashes, shared_prompt_hashes, adapter_hashes = set(), set(), set(), set()
    for backbone in ('sam', 'medsam'):
        rows, baseline = [], None
        for algorithm, cls in ALGORITHMS.items():
            args = main_sam.parse_args(['--backbone', backbone, '--alg', algorithm,
                                       '--device', 'cpu', '--num_workers', '0'])
            identity = identify_checkpoint(args)
            main_sam.seed_everything(0)
            model = cls.build_model(cls.__new__(cls), args).float().eval()
            named = dict(model.named_parameters())
            trainable = {n: p for n, p in named.items() if p.requires_grad}
            assert all(p.dtype == torch.float32 for p in named.values())
            assert all(not p.requires_grad for n, p in named.items() if n.startswith('prompt_encoder.'))
            assert all(not p.requires_grad for n, p in named.items() if '.iou_prediction_head.' in n)
            assert tuple(model.head.weight.shape) == (1,4,1,1)
            assert sum(p.numel() for p in model.head.parameters()) == 5
            head_hashes.add(tensor_hash(model.head.parameters()))
            enabled = sum(p.numel() for p in trainable.values())
            active = enabled
            extra = {}
            if algorithm in LORA_METHODS:
                assert enabled == 684_037
                assert all('.lora_' in n or n.startswith('head.') for n in trainable)
                factors = []
                for block in model.image_encoder.blocks:
                    qkv = block.attn.qkv
                    if isinstance(qkv, PEGOQVLinear):
                        factors.extend(torch.cat(tuple(g.lora_A)) for g in (qkv.adapter_q,qkv.adapter_v))
                    else:
                        factors.extend((qkv.lora_A_q,qkv.lora_A_v))
                for attn in decoder_attentions(model.mask_decoder):
                    for projection in (attn.q_proj,attn.v_proj):
                        factors.append(torch.cat(tuple(projection.adapter.lora_A))
                                       if isinstance(projection,PEGOProjection) else projection.lora_A)
                assert len(factors) == 38
                assert all(torch.count_nonzero(p) == 0 for n,p in trainable.items() if '.lora_B' in n)
                lora_hashes.add(tensor_hash(factors))
                extra['target_projections'] = 38
                del factors
            elif algorithm in PROMPT_METHODS:
                expected_params = {'fedvpt_sam':75_781, 'fedpgp_sam':114_085, 'trip_sam':303_109}
                assert enabled == expected_params[algorithm], (algorithm, enabled)
                if algorithm == 'fedvpt_sam':
                    shared_prompt_hashes.add(tensor_hash([b.prompt for b in model.image_encoder.blocks]
                                                        + [model.mask_decoder.prompt]))
                elif algorithm == 'fedpgp_sam':
                    shared_prompt_hashes.add(tensor_hash([b.prompt.sigma for b in model.image_encoder.blocks]
                                                        + [model.mask_decoder.prompt.sigma]))
                extra.update(encoder_positions=12, decoder_positions=1, effective_tokens=8)
            elif algorithm in ADAPTER_METHODS:
                assert enabled == 7_299_461
                adapters = [m for m in model.modules() if isinstance(m, BottleneckAdapter)]
                assert len(adapters) == 30
                adapter_hashes.add(tensor_hash(p for m in adapters for p in m.parameters()))
                extra.update(adapter_modules=30, client_parameter_copies=2 if algorithm=='ditto_sam' else 1)
            elif algorithm in SELECTIVE_METHODS:
                candidates = sum(p.numel() for n,p in named.items() if n.startswith('image_encoder.blocks.'))
                decoder = sum(p.numel() for n,p in trainable.items()
                              if n.startswith(('mask_decoder.','head.')))
                assert (candidates,decoder) == (85_147_136,3_925_733)
                extra.update(encoder_candidates=candidates, always_active=decoder)
                if algorithm == 'fedspu_sam':
                    selector = SAMNeuronSelector(model,args.spu_target_fraction)
                    active = selector.active_count + selector.always_count
                    extra.update(neuron_fraction=selector.rate, active_encoder=selector.active_count)
                elif algorithm == 'fedavggps_sam':
                    selector = SAMGPSSelector(model,args.gps_k)
                    active = selector.selected_weight_count + selector.dense_count
                assert active == {'fedavglateft_sam':46_499_301,'fedspu_sam':46_494_689,
                                  'fedavggps_sam':4_091_621}[algorithm]
            else:
                assert enabled == 93_596_645
            with torch.no_grad():
                output = model(sample)
            assert output.shape == (1,1,256,256) and output.dtype == torch.float32
            assert torch.isfinite(output).all()
            if baseline is None:
                baseline = output.detach().clone()
            if algorithm in (*LORA_METHODS,*SELECTIVE_METHODS):
                torch.testing.assert_close(output,baseline,rtol=0,atol=0)
            row = {'method':algorithm,'model':identity, 'enabled_gradient_parameters':enabled,
                   'active_parameters':active, 'reference_parameters':model.reference_params,
                   'native_forward_shape':list(output.shape), 'native_forward_finite':True,
                   'recipe':training_metadata(args),**extra}
            rows.append(row)
            print(f'{backbone} {algorithm}: {active:,}; native FP32 forward OK',flush=True)
            del model,named,trainable,output
            if algorithm in ADAPTER_METHODS:
                del adapters
            gc.collect()
        (OUT/f'architecture_{backbone}.json').write_text(json.dumps(rows,indent=2)+'\n')
    assert len(head_hashes) == len(lora_hashes) == len(shared_prompt_hashes) == len(adapter_hashes) == 1
    (OUT/'initialization.json').write_text(json.dumps({
        'head_all_methods_both_backbones':next(iter(head_hashes)),
        'lora_A_three_methods_both_backbones':next(iter(lora_hashes)),
        'VPT_PGP_shared_prompts_both_backbones':next(iter(shared_prompt_hashes)),
        'adapters_three_methods_both_backbones':next(iter(adapter_hashes))},indent=2)+'\n')


if __name__ == '__main__':
    main()
