"""Inspect both pinned CLIP backbones and all 13 current method constructions."""
import copy
import gc
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path.cwd()))
import torch
import main_clip
from network.CLIP.unified import load_native, asset_identity, UnifiedCLIP
from network.CLIP.unified_prompt import UnifiedPromptCLIP
from network.CLIP.unified_adapter import UnifiedAdapterCLIP
from network.CLIP.unified_selective import UnifiedSelectiveCLIP
from network.CLIP.fedspu import CLIPNeuronSelector
from util.clip.protocol import METHODS, LORA_METHODS, PROMPT_METHODS, ADAPTER_METHODS, SELECTIVE_METHODS

torch.set_num_threads(2)
main_clip.fp32(0)
results = {}
for backbone in ('biomedclip', 'openai_clip'):
    args = main_clip.parse_args(['--backbone', backbone, '--device', 'cpu'])
    identity = asset_identity(args.assets, backbone)
    native, tokenizer = load_native(args.assets, backbone)
    images = torch.randn(1, 3, 224, 224, generator=torch.Generator().manual_seed(99))
    rows = {}
    aligned_a = None
    base_logits = None
    for method in METHODS:
        args = main_clip.parse_args(['--backbone', backbone, '--alg', method, '--device', 'cpu'])
        main_clip.fp32(args.seed)
        current = copy.deepcopy(native)
        if method in PROMPT_METHODS:
            model = UnifiedPromptCLIP(current, tokenizer, args)
        elif method in ADAPTER_METHODS:
            model = UnifiedAdapterCLIP(current, tokenizer, args)
        elif method in SELECTIVE_METHODS:
            model = UnifiedSelectiveCLIP(current, tokenizer, args)
        else:
            model = UnifiedCLIP(current, tokenizer, backbone, method, args.seed)
        model.train()
        assert all(p.dtype == torch.float32 for p in model.parameters())
        if method != 'fedavg':
            assert not model.backbone.training
            assert not model.backbone.logit_scale.requires_grad
            assert not any(m.training for m in model.backbone.modules() if isinstance(m, torch.nn.Dropout))
        expected = 256 if backbone == 'biomedclip' else 77
        assert model.class_tokens.shape == (8, expected)
        parameters = {n:p for n,p in model.named_parameters() if p.requires_grad}
        row = {'reference_parameters': model.reference_params,
               'parameters_enabled_at_construction':sum(p.numel() for p in parameters.values()),
               'original_logit_scale_exp':float(model.backbone.logit_scale.detach().exp()),
               'class_token_shape':list(model.class_tokens.shape)}
        if method in LORA_METHODS:
            assert len(model.lora_entries) == 72
            assert all('lora_A' in n or 'lora_B' in n for n in parameters)
            digest = hashlib.sha256()
            for entry in model.lora_entries:
                groups = entry['residual'].groups
                a = torch.cat([g.lora_A.detach() for g in groups])
                assert a.shape[0] == 16
                assert all(torch.count_nonzero(g.lora_B) == 0 for g in groups)
                digest.update(a.numpy().tobytes())
            value = digest.hexdigest()
            if aligned_a is None:aligned_a = value
            assert value == aligned_a
            row['rank16_A_sha256'] = value
            row['lora_targets'] = 72
        elif method in PROMPT_METHODS:
            assert model.n_ctx == 16
            assert model.width == (768 if backbone == 'biomedclip' else 512)
            assert all(not p.requires_grad for p in model.backbone.parameters())
            row['effective_prompt_shape'] = [model.n_ctx,model.width]
        elif method in ADAPTER_METHODS:
            assert all(not p.requires_grad for p in model.backbone.parameters())
            assert model.text_features.shape == (8,512)
            row['feature_dimension'] = 512
        elif method in SELECTIVE_METHODS:
            assert len(model.candidate_blocks) == 12
            assert all(len(names) == 16 for names in model.candidate_blocks.values())
            assert set(parameters) == set(model.candidate_names)
            row['candidate_parameters'] = row.pop('parameters_enabled_at_construction')
            row['tensors_per_block'] = 16
            if method == 'lastkblocks':
                row['active_parameters_per_client_round'] = sum(parameters[n].numel() for n in model.candidate_blocks[0])
            elif method == 'fedspu':
                row['active_parameters_per_client_round'] = CLIPNeuronSelector(model,.5).active_count
        model.eval()
        with torch.no_grad(), torch.autocast('cpu', enabled=False):
            logits = model(images)
        assert logits.shape == (1,8) and logits.dtype == torch.float32 and torch.isfinite(logits).all()
        if method == 'fedavg':base_logits = logits.clone()
        if method in LORA_METHODS or method in SELECTIVE_METHODS:
            torch.testing.assert_close(logits, base_logits, atol=1e-4, rtol=1e-4)
        row['fp32_forward'] = True
        rows[method] = row
        print(backbone, method, 'OK', flush=True)
        del model, current, parameters, logits
        gc.collect()
    results[backbone] = {'identity':identity, 'methods':rows}
    del native
    gc.collect()
Path('/tmp/clip-framework-native-20261024.json').write_text(json.dumps(results,ensure_ascii=False,indent=2)+'\n')
print('All 26 pretrained model/method combinations passed.', flush=True)
