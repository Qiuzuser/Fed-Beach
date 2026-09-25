#!/usr/bin/env python3
"""Offline GPU smoke check using local weights and a synthetic VQA sample.

Usage: source tools/activate_vlm_env.sh && python tools/check_vlm_env.py
No datasets are needed; no model checkpoint is saved or overwritten.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time


def main():
    project = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=os.environ.get('VLM_MODEL'))
    parser.add_argument('--clip-model', default=os.environ.get('VLM_CLIP_MODEL'))
    parser.add_argument('--report', type=Path,
                        default=project / '.cache/vlm-setup/model-smoke.json')
    args = parser.parse_args()
    for name, path in [('model', args.model), ('clip-model', args.clip_model)]:
        if not path or not Path(path).is_dir():
            parser.error(f'--{name} must point to local weights; source tools/activate_vlm_env.sh first')
    os.environ['VLM_CLIP_MODEL'] = str(Path(args.clip_model).resolve())
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    sys.path.insert(0, str(project))

    import torch
    from PIL import Image
    from network.llava_med import LLaVAMedModel

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This check requires a CUDA GPU with BF16 support')
    torch.manual_seed(0)
    torch.set_num_threads(8)
    device = 'cuda:0'
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    print('Loading local LLaVA-Med and CLIP weights in BF16, offline.', flush=True)
    model = LLaVAMedModel(
        model_name=str(Path(args.model).resolve()), mode='fedavglora',
        lora_r=16, lora_alpha=1, lora_dropout=0.25,
        torch_dtype=torch.bfloat16, gradient_checkpointing=True,
    ).to(device)
    model.hf_model.train()
    images = [Image.new('RGB', (336, 336), color=(128, 128, 128))]
    questions = ['Is this a blank image?']
    print('Checking loss, gradients and one AdamW update.', flush=True)
    loss = model.forward_loss(images, questions, ['yes'], device)
    assert torch.isfinite(loss), f'Non-finite loss: {loss.item()}'
    loss.backward()
    gradients = [(name, parameter) for name, parameter in model.named_parameters()
                 if parameter.requires_grad and parameter.grad is not None]
    assert gradients, 'No training gradients'
    assert all(torch.isfinite(parameter.grad).all().item() for _, parameter in gradients)
    for component in ('lora_B', 'mm_projector'):
        assert any(component in name and parameter.grad.abs().max().item() > 0
                   for name, parameter in gradients), f'No {component} gradients'
    optimizer = torch.optim.AdamW(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=2e-4, weight_decay=0.01,
    )
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert all(torch.isfinite(parameter).all().item()
               for parameter in model.parameters() if parameter.requires_grad)
    print('Checking cached answer generation.', flush=True)
    answers = model.generate_answers(images, questions, device, max_new_tokens=8)
    assert len(answers) == 1 and answers[0].strip(), 'Empty generation'
    torch.cuda.synchronize()
    report = {
        'model': str(Path(args.model).resolve()),
        'vision_model': os.environ['VLM_CLIP_MODEL'],
        'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda,
        'dtype': str(model.hf_model.dtype), 'mode': 'fedavglora', 'batch_size': 1,
        'offline': True, 'synthetic_sample': True, 'loss': loss.item(),
        'finite_gradients': True, 'optimizer_step': True,
        'generated_answer': answers[0],
        'trainable_parameters': sum(parameter.numel() for parameter in model.parameters()
                                    if parameter.requires_grad),
        'peak_allocated_GiB': torch.cuda.max_memory_allocated() / 1024 ** 3,
        'elapsed_seconds': time.monotonic() - started,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)
    print(f'Report: {args.report}', flush=True)


if __name__ == '__main__':
    main()
