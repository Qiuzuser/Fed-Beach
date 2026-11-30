"""Native, pinned LLaVA-Med and LLaVA-NeXT with FP32 trainable master parameters."""
import importlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from types import MethodType
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F

from network.VLM.unified_lora import inject, inject_vision, UnifiedLoRALinear
from util.vlm.protocol import BACKBONES, VISION, SHORT_ANSWER_EN, SHORT_ANSWER_ZH, sha256, digest


def asset_identity(args):
    """Hash actual local weights/tokenizer/processor/code; no implicit Hub downloads."""
    folders = {'model': Path(args.model_path), 'vision': Path(args.vision_path), 'source': Path(args.source_path)}
    for key, folder in folders.items():
        if not folder.is_dir(): raise FileNotFoundError(f'Missing {key} assets: {folder}; see tools/vlm/prepare_vlm_unified_assets.py')
    revision = subprocess.check_output(['git','-C',str(folders['source']),'rev-parse','HEAD'],text=True).strip()
    if revision != BACKBONES[args.backbone]['code_revision']: raise ValueError('Native LLaVA code revision differs from the pinned contract')
    hashes = {}
    for kind, folder in folders.items():
        files = list((folder/'llava').rglob('*.py')) if kind == 'source' else [
            p for p in folder.rglob('*') if p.is_file() and p.suffix in ('.json','.model','.safetensors','.bin')]
        if not files: raise ValueError(f'No {kind} asset files')
        hashes[kind] = {str(p.relative_to(folder)): sha256(p) for p in sorted(files)}
        if kind != 'source':
            lock_path = folder/'asset_manifest.json'
            if not lock_path.is_file(): raise ValueError(f'Missing pinned asset manifest: {lock_path}')
            lock = json.loads(lock_path.read_text())
            declared = BACKBONES[args.backbone] if kind == 'model' else VISION
            if lock['repository'] != declared['model'] or lock['revision'] != declared['revision'] or not lock['complete']:
                raise ValueError(f'Incomplete or wrong pinned assets: {kind}')
            if set(hashes[kind])-{'asset_manifest.json'} != set(lock['files']):
                raise ValueError(f'Unexpected or missing pinned asset files: {kind}')
            for filename, record in lock['files'].items():
                if hashes[kind].get(filename) != record['sha256']:
                    raise ValueError(f'Asset checksum differs: {kind}/{filename}')
    subprocess.run(['git','-C',str(folders['source']),'diff','--exit-code','HEAD','--','llava'],
                   check=True,stdout=subprocess.DEVNULL)
    config = json.loads((folders['model']/'config.json').read_text())
    expected = {'hidden_size':4096,'intermediate_size':14336,'num_hidden_layers':32,
                'num_attention_heads':32,'num_key_value_heads':8,'mm_hidden_size':1024,
                'mm_projector_type':'mlp2x_gelu','mm_vision_select_layer':-2,'mm_vision_select_feature':'patch'}
    for key, value in expected.items():
        if config.get(key) != value: raise ValueError(f'Unexpected native architecture: {key}')
    if config.get('quantization_config'): raise ValueError('Quantized checkpoints are not accepted')
    if config.get('vocab_size') != 32000 or config.get('mm_use_im_start_end') or config.get('mm_use_im_patch_token'):
        raise ValueError('The original vocabulary and single image marker are required')
    if config.get('image_aspect_ratio') != ('pad' if args.backbone=='llava_med' else 'anyres'):
        raise ValueError('Wrong backbone image processing configuration')
    if args.backbone=='llava_next' and config.get('mm_patch_merge_type')!='spatial_unpad':
        raise ValueError('NeXT requires native spatial_unpad')
    index = folders['model']/'model.safetensors.index.json'
    if not index.is_file(): raise ValueError('Expected the pinned original sharded safetensors checkpoint')
    weight_map = json.loads(index.read_text())['weight_map']
    if not any('vision_tower.vision_tower' in name for name in weight_map):
        raise ValueError('The original checkpoint must include its pretrained vision parameters')
    for shard in set(weight_map.values()):
        if not (folders['model']/shard).is_file(): raise FileNotFoundError(f'Missing model shard: {shard}')
    versions = {name: importlib.metadata.version(name) for name in
                ('torch','transformers','tokenizers','Pillow','numpy','sentencepiece','safetensors','huggingface_hub')}
    return {'backbone':args.backbone,'declared_source':BACKBONES[args.backbone], 'vision_source':VISION,
            'files':hashes,'sha256':digest(hashes),'packages':versions}


def native_import(source):
    source = Path(source).resolve()
    if importlib.metadata.version('transformers') != '4.36.2':
        raise RuntimeError('Native LLaVA requires the pinned Transformers 4.36.2 environment; see requirements-vlm-unified.txt')
    if 'llava' in sys.modules and not Path(sys.modules['llava'].__file__).resolve().is_relative_to(source):
        raise RuntimeError('A different native llava package is already imported; use one backbone per process')
    sys.path.insert(0, str(source))
    module = importlib.import_module('llava.model.language_model.llava_mistral')
    return module


def _vision_forward(tower, images):
    def encode(batch):
        out = tower.vision_tower(batch.to(device=tower.device,dtype=tower.dtype),output_hidden_states=True)
        return tower.feature_select(out).to(batch.dtype)
    return [encode(x.unsqueeze(0)) for x in images] if isinstance(images,list) else encode(images)


def validate_projector(model):
    projector=model.model.mm_projector
    hidden,visual=model.config.hidden_size,model.config.mm_hidden_size
    if (not isinstance(projector,nn.Sequential) or len(projector)!=3
            or not isinstance(projector[0],nn.Linear) or not isinstance(projector[1],nn.GELU)
            or not isinstance(projector[2],nn.Linear)
            or (projector[0].in_features,projector[0].out_features)!=(visual,hidden)
            or (projector[2].in_features,projector[2].out_features)!=(hidden,hidden)
            or projector[0].bias is None or projector[2].bias is None):
        raise ValueError('Expected the complete pretrained Linear-GELU-Linear Projector with original biases')


def apply_scope(model, method, seed, expected_layers=32):
    validate_projector(model)
    reference = sum(p.numel() for p in model.parameters())
    model.requires_grad_(False)
    layout = []
    if method == 'fedavg_vlm':
        model.requires_grad_(True)
        tower = model.get_vision_tower()
        tower.forward = MethodType(_vision_forward, tower)
    else:
        layout = inject(model.model,method,seed,expected_layers)
        tower = model.get_vision_tower()
        visual_layout = inject_vision(tower,method,seed)
        if expected_layers==32 and (len(visual_layout)!=46 or tower.config.hidden_size!=1024):
            raise ValueError('Formal LoRA uses Q/V in the 23 effective CLIP ViT-L/14 blocks')
        layout.extend(visual_layout)
        # Native CLIPVisionTower.forward uses no_grad even when factors are trainable.
        tower.forward = MethodType(_vision_forward,tower)
        model.model.mm_projector.requires_grad_(True)
    for p in model.parameters():
        p.data = p.data.to(dtype=torch.float32 if p.requires_grad else torch.bfloat16)
    return reference, layout


class OverlengthError(ValueError): pass


def centered_square(image, mean):
    """Remove Med's random 0/1-pixel padding offset while keeping native preprocessing."""
    edge = max(image.size)
    result = Image.new('RGB', (edge, edge), tuple(int(255*x) for x in mean))
    result.paste(image, ((edge-image.width)//2, (edge-image.height)//2))
    return result


class UnifiedLLaVA(nn.Module):
    def __init__(self, args, native_model=None, tokenizer=None, processor=None, *, scope_factory=apply_scope):
        super().__init__()
        self.args = args
        native = native_import(args.source_path)
        if native_model is None:
            from transformers import AutoTokenizer
            config = native.LlavaMistralConfig.from_pretrained(args.model_path,local_files_only=True)
            config.mm_vision_tower = str(Path(args.vision_path).resolve())
            # Populate the vision submodule BEFORE loading the original checkpoint.
            # Otherwise delayed loading drops trained vision keys and reloads base CLIP.
            class WithLoadedVision(native.LlavaMistralForCausalLM):
                def __init__(self, config):
                    super().__init__(config)
                    if not self.get_vision_tower().is_loaded: self.get_vision_tower().load_model()
            native_model, loading = WithLoadedVision.from_pretrained(args.model_path,config=config,
                torch_dtype=torch.float32,local_files_only=True,low_cpu_mem_usage=False,
                output_loading_info=True,attn_implementation='eager')
            for kind in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'):
                entries = [x for x in loading.get(kind,[]) if not (isinstance(x,str) and x.endswith('position_ids'))]
                if entries: raise ValueError(f'Incomplete native model load: {kind}: {entries[:8]}')
            tokenizer = AutoTokenizer.from_pretrained(args.model_path,use_fast=False,local_files_only=True)
            processor = native_model.get_vision_tower().image_processor
        self.hf_model = native_model
        self.tokenizer, self.processor = tokenizer, processor
        if self.tokenizer.pad_token_id is None: self.tokenizer.pad_token = self.tokenizer.unk_token or self.tokenizer.eos_token
        self.reference_parameters, self.layout = scope_factory(native_model,args.alg,args.seed,
            expected_layers=getattr(args,'expected_layers',32))
        self.trainable_vision = any(p.requires_grad for p in native_model.get_vision_tower().parameters())
        self.hf_model.to(device=args.device)
        # Native code would silently slice the expanded image sequence at this value.
        self.hf_model.config.tokenizer_model_max_length = None
        self.hf_model.config.use_cache = False
        if args.gradient_checkpointing:
            self.hf_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            if self.trainable_vision:
                self.hf_model.get_vision_tower().vision_tower.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={'use_reentrant':False})
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token, process_images
        self.template = conv_templates['mistral_instruct']
        self.tokenize_image = tokenizer_image_token
        self.process_images = process_images

    @property
    def device(self): return next(self.hf_model.parameters()).device

    def autocast(self): return torch.autocast(device_type=self.device.type,dtype=torch.bfloat16)

    def prompt(self,row,answer=None):
        instruction = SHORT_ANSWER_ZH if row['language']=='zh' else SHORT_ANSWER_EN
        conversation = self.template.copy()
        conversation.append_message(conversation.roles[0],'<image>\n'+row['question']+'\n'+instruction)
        conversation.append_message(conversation.roles[1],answer)
        return conversation.get_prompt()

    def encode(self,row,training):
        prompt = self.prompt(row)
        prefix = self.tokenize_image(prompt,self.tokenizer,return_tensors='pt')
        if int((prefix==-200).sum()) != 1: raise ValueError('Exactly one image marker is required')
        if not training: return prefix,torch.full_like(prefix,-100),prompt,len(prefix)
        text = self.prompt(row,str(row['answer']))
        ids = self.tokenize_image(text,self.tokenizer,return_tensors='pt')
        if not torch.equal(ids[:len(prefix)],prefix):
            raise ValueError(f'Answer token boundary mismatch: {row["id"]}')
        if ids[-1].item()!=self.tokenizer.eos_token_id:
            ids=torch.cat((ids,ids.new_tensor([self.tokenizer.eos_token_id])))
        labels=ids.clone(); labels[:len(prefix)]=-100
        # The native NeXT serializer inserts spaces around the assistant turn.
        # Keep its exact input sequence, but supervise answer content and EOS only.
        def boundary_space(index):
            return not self.tokenizer.decode([int(ids[index])],skip_special_tokens=False,
                                             clean_up_tokenization_spaces=False).strip()
        left,right=len(prefix),len(ids)-2
        while left<=right and boundary_space(left):labels[left]=-100;left+=1
        while right>=left and boundary_space(right):labels[right]=-100;right-=1
        return ids,labels,prompt,len(prefix)

    def prepare(self,rows,training):
        encoded = [self.encode(row,training) for row in rows]
        length = max(len(item[0]) for item in encoded)
        ids = torch.full((len(rows),length),self.tokenizer.pad_token_id,dtype=torch.long,device=self.device)
        labels = torch.full_like(ids,-100); mask=torch.zeros_like(ids,dtype=torch.bool)
        for i,(tokens,targets,_,_) in enumerate(encoded):
            ids[i,:len(tokens)]=tokens.to(self.device);labels[i,:len(tokens)]=targets.to(self.device);mask[i,:len(tokens)]=True
        pil_images = [r['pil_image'] for r in rows]
        if self.args.backbone == 'llava_med':
            pil_images = [centered_square(image, self.processor.image_mean) for image in pil_images]
        images = self.process_images(pil_images,self.processor,self.hf_model.config)
        if isinstance(images,list): images=[x.to(device=self.device,dtype=torch.bfloat16) for x in images]
        else: images=images.to(device=self.device,dtype=torch.bfloat16)
        kwargs = {'image_sizes':[r['pil_image'].size for r in rows]} if self.args.backbone=='llava_next' else {}
        positions=torch.arange(length,device=self.device).unsqueeze(0).expand(len(rows),-1)
        _,positions,attention,_,embeds,targets=self.hf_model.prepare_inputs_labels_for_multimodal(
            ids,positions,mask,None,labels,images,**kwargs)
        if embeds is None: raise RuntimeError('Native multimodal preparation produced no image embeddings')
        lengths=attention.sum(1).tolist()
        metadata=[]
        for row,(tokens,_,prompt,prefix),expanded in zip(rows,encoded,lengths):
            visual=int(expanded)-len(tokens)+1
            prompt_length=prefix-1+visual
            if int(expanded)>self.args.max_length or prompt_length+64>self.args.max_length:
                raise OverlengthError(f'{row["id"]}: expanded={expanded}, prompt={prompt_length}, visual={visual}; '
                                      f'limit={self.args.max_length}, reserve=64; no tokens truncated')
            metadata.append({'prompt':prompt,'visual_tokens':visual,'expanded_tokens':int(expanded),
                             'prompt_tokens':prompt_length})
        return embeds,attention,positions,targets,metadata

    def train_mode(self):
        self.hf_model.eval()
        if self.args.gradient_checkpointing:
            self.hf_model.model.training=True
            if getattr(self,'trainable_vision',False):
                self.hf_model.get_vision_tower().vision_tower.vision_model.encoder.training=True

    def loss_sum(self,rows):
        with self.autocast():
            embeds,mask,positions,labels,metadata=self.prepare(rows,True)
            out=self.hf_model(input_ids=None,inputs_embeds=embeds,attention_mask=mask,
                              position_ids=positions,use_cache=False,return_dict=True)
        targets=labels[:,1:]; valid=targets!=-100
        count=int(valid.sum())
        if count==0: raise ValueError('No supervised answer/EOS tokens')
        with torch.autocast(device_type=self.device.type,enabled=False):
            loss=F.cross_entropy(out.logits[:,:-1][valid].float(),targets[valid],reduction='sum')
        return loss,count,metadata

    def regularizer_backward(self,coefficient,chunk_rows):
        value=0.
        if self.args.alg!='fedpego_vlm' or coefficient==0:return value
        for module in self.hf_model.modules():
            if isinstance(module,UnifiedLoRALinear):
                p,d=module.penalties(chunk_rows);loss=coefficient*(p+d)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite PEGO regularization')
                loss.backward();value+=float(loss.detach())
        return value

    @torch.no_grad()
    def generate_one(self,row):
        self.hf_model.eval()
        with self.autocast():
            embeds,mask,positions,_,metadata=self.prepare([row],False)
            out=self.hf_model(input_ids=None,inputs_embeds=embeds,attention_mask=mask,
                              position_ids=positions,use_cache=True,return_dict=True)
            generated=[]
            for index in range(64):
                token=int(out.logits[0,-1].float().argmax())
                generated.append(token)
                if token==self.tokenizer.eos_token_id or index==63:break
                mask=torch.cat((mask,mask.new_ones((1,1))),dim=1)
                out=self.hf_model(input_ids=torch.tensor([[token]],device=self.device),attention_mask=mask,
                    position_ids=torch.tensor([[int(mask.sum())-1]],device=self.device),
                    past_key_values=out.past_key_values,use_cache=True,return_dict=True)
        eos=generated[-1]==self.tokenizer.eos_token_id
        return {**metadata[0],'raw_output':self.tokenizer.decode(generated,skip_special_tokens=True,clean_up_tokenization_spaces=False),
                'decoded_with_special_tokens':self.tokenizer.decode(generated,skip_special_tokens=False,clean_up_tokenization_spaces=False),
                'generated_token_ids':generated,'generated_token_count':len(generated),
                'stop_reason':'eos' if eos else 'length','reached_length_limit':len(generated)==64}
