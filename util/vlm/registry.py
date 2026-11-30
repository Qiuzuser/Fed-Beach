"""The current 14 VLM methods and their native model, trainer and recipe bindings."""
from importlib import import_module
from util.vlm.optimization import REFERENCE_LR

FAMILIES={
    'full_lora':('fedavg_vlm','fedavglora_vlm','fedsalora_vlm','fedpego_vlm'),
    'prompt':('promptfl_vlm','fedpha_vlm','fkgcoop_vlm','trip_vlm'),
    'adapter':('fedavgadapter_vlm','blend_vlm','mmapp_vlm'),
    'selective':('fedavglast2_vlm','fedspu_vlm','spider_vlm'),
}
METHODS=tuple(method for methods in FAMILIES.values() for method in methods)
LEGACY_METHODS=('fedpgp_vlm','ditto_vlm','feddgga_vlm','selectivelayer_vlm')
SUPPORTED_METHODS=(*METHODS,*LEGACY_METHODS)
GROUPS={'all':METHODS,**FAMILIES,'lora':FAMILIES['full_lora'][1:],'full':('fedavg_vlm',)}
_FAMILY={method:family for family,methods in FAMILIES.items() for method in methods}
_FAMILY.update(fedpgp_vlm='prompt',ditto_vlm='adapter',feddgga_vlm='adapter',selectivelayer_vlm='selective')


def family_for(method):
    if method not in _FAMILY:raise ValueError('Unsupported current VLM method: '+str(method))
    return _FAMILY[method]


def protocol_for(method):
    family=family_for(method)
    return import_module('util.vlm.'+('protocol' if family=='full_lora' else family+'_protocol'))


def reference_lr(method):
    family_for(method)
    return REFERENCE_LR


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
    elif method=='blend_vlm':model=('network.VLM.blend','BLENDLLaVA');trainer=('alg.VLM.blend','FederatedBLEND')
    elif method=='mmapp_vlm':model=('network.VLM.mmapp','MMAPlusPlusLLaVA');trainer=('alg.VLM.mmapp','FederatedMMAPlusPlus')
    elif method=='feddgga_vlm':trainer=('alg.VLM.feddgga_adapter','FedDGGAAdapter')
    elif method=='fedspu_vlm':model=('network.VLM.fedspu','FedSPULLaVA');trainer=('alg.VLM.fedspu','FedSPUVLM')
    elif method=='fedavglast2_vlm':trainer=('alg.VLM.last2','FedAvgLast2')
    return tuple(getattr(import_module(module),name) for module,name in (model,trainer))
