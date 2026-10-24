"""The current 13 VLM methods and their native model, trainer and recipe bindings."""
from importlib import import_module

FAMILIES={
    'full_lora':('fedavg_vlm','fedavglora_vlm','fedsalora_vlm','fedpego_vlm'),
    'prompt':('promptfl_vlm','fedpgp_vlm','trip_vlm'),
    'adapter':('fedavgadapter_vlm','ditto_vlm','feddgga_vlm'),
    'selective':('selectivelayer_vlm','fedspu_vlm','spider_vlm'),
}
METHODS=tuple(method for methods in FAMILIES.values() for method in methods)
GROUPS={'all':METHODS,**FAMILIES,'lora':FAMILIES['full_lora'][1:],'full':('fedavg_vlm',)}
_FAMILY={method:family for family,methods in FAMILIES.items() for method in methods}


def family_for(method):
    if method not in _FAMILY:raise ValueError('Unsupported current VLM method: '+str(method))
    return _FAMILY[method]


def protocol_for(method):
    family=family_for(method)
    return import_module('util.vlm.'+('protocol' if family=='full_lora' else family+'_protocol'))


def reference_lr(method):
    if method=='fedavg_vlm':return 2e-5
    if family_for(method)=='full_lora':return 1e-4
    return protocol_for(method).REFERENCE_LR


def factories_for(method):
    """Import only the selected implementation; never construct a model here."""
    family=family_for(method)
    models={
        'full_lora':('network.VLM.unified','UnifiedLLaVA'),
        'prompt':('network.VLM.unified_prompt','PromptLLaVA'),
        'adapter':('network.VLM.unified_adapter','AdapterLLaVA'),
        'selective':('network.VLM.unified_selective','SelectiveLLaVA'),
    }
    trainers={
        'full_lora':('alg.VLM.unified','FederatedVLM'),
        'prompt':('alg.VLM.unified_prompt','FederatedPrompt'),
        'adapter':('alg.VLM.unified_adapter','FedAvgAdapter'),
        'selective':('alg.VLM.unified_selective','SelectiveVLM'),
    }
    model=models[family];trainer=trainers[family]
    if method=='ditto_vlm':trainer=('alg.VLM.ditto_adapter','DittoAdapter')
    elif method=='feddgga_vlm':trainer=('alg.VLM.feddgga_adapter','FedDGGAAdapter')
    elif method=='fedspu_vlm':model=('network.VLM.fedspu','FedSPULLaVA');trainer=('alg.VLM.fedspu','FedSPUVLM')
    return tuple(getattr(import_module(module),name) for module,name in (model,trainer))
