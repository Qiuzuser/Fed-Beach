"""Verify the existing empty-reference policy using the pinned native tokenizer."""
import json
from pathlib import Path
from types import SimpleNamespace, MethodType
import sys

sys.path.insert(0,str(Path.cwd()))
from transformers import AutoTokenizer
from main_vlm import parse_args
from network.VLM.unified import UnifiedLLaVA, native_import
from util.vlm.training import exact_match

args=parse_args(['--backbone',sys.argv[1]])
native_import(args.source_path)
from llava.conversation import conv_templates
from llava.mm_utils import tokenizer_image_token
tokenizer=AutoTokenizer.from_pretrained(args.model_path,use_fast=False,local_files_only=True)
rows=json.loads(Path('dataset/VLM/splits/70_10_20_seed0_minimal_no_binary_conflicts/SLAKE-EN/train.json').read_text())
row=dict(next(r for r in rows if r['id']=='SLAKE-EN:train:001622'),language='en')
model=SimpleNamespace(tokenizer=tokenizer,template=conv_templates['mistral_instruct'],tokenize_image=tokenizer_image_token)
model.prompt=MethodType(UnifiedLLaVA.prompt,model)
_,labels,_,_=UnifiedLLaVA.encode(model,row,True)
supervised=labels[labels!=-100].tolist()
assert supervised==[tokenizer.eos_token_id]
assert not exact_match('',row['answer'])
report={'backbone':sys.argv[1],'sample_id':row['id'],'supervised_token_ids':supervised,
        'EOS_only_training_target':True,'empty_prediction_EM':False,'data_modified':False}
Path(f'/tmp/vlm-empty-reference-{sys.argv[1]}-20261024.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report))
