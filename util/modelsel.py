from network.models import (
    BiomedCLIPClassifier, BiomedCLIPLoRAClassifier, BiomedCLIPPromptClassifier,
    BiomedCLIPFedCLIPClassifier, BiomedCLIPFedMedCLIPClassifier,
    BiomedCLIPAdapterClassifier, BiomedCLIPLastKBlocksClassifier,
    BiomedCLIPFedPGPClassifier, BiomedCLIPFedSelectClassifier,
)
import torch
import copy
from network.models import BiomedCLIPPEGOClassifier
from network.trip import BiomedCLIPTRIPClassifier
from network.clip_ast import BiomedCLIPASTClassifier


_TEXT_FEATURE_CACHE = {}
_CLASS_TOKEN_CACHE = {}


def _client_weights(n_clients, unseen_client=-1):
    """Return normalized aggregation weights for visible clients."""
    if n_clients <= 0:
        raise ValueError("n_clients must be positive")
    if unseen_client is None:
        unseen_client = -1
    if not isinstance(unseen_client, int) or not -1 <= unseen_client < n_clients:
        raise ValueError(
            f"unseen_client must be -1 or in [0, {n_clients - 1}], "
            f"got {unseen_client!r}"
        )
    if unseen_client == -1:
        return [1.0 / n_clients for _ in range(n_clients)]
    if n_clients == 1:
        raise ValueError("cannot hold out the only client")

    visible_weight = 1.0 / (n_clients - 1)
    return [
        0.0 if client_id == unseen_client else visible_weight
        for client_id in range(n_clients)
    ]


def modelsel(args, device):
    client_weights = _client_weights(args.n_clients, getattr(args, 'unseen_client', -1))
    labels = getattr(args, 'label_names', None)
    options = dict(num_classes=args.num_classes, label_names=labels)
    name = args.model
    if name == 'biomedclip_lora':
        official_lora = getattr(args, 'alg', None) == 'fedavglora'
        server = BiomedCLIPLoRAClassifier(
            **options, r=getattr(args, 'lora_r', 8), alpha=getattr(args, 'lora_alpha', 16.0),
            dropout=getattr(args, 'lora_dropout', 0.25 if official_lora else 0.05),
            official_clip_lora=official_lora,
            official_fedsa_lora=getattr(args, 'alg', None) == 'fedsalora')
    elif name == 'biomedclip_pego':
        server = BiomedCLIPPEGOClassifier(
            **options, r=getattr(args, 'lora_r', 4), groups=getattr(args, 'pego_groups', 4))
    elif name == 'biomedclip_prompt':
        server = BiomedCLIPPromptClassifier(
            **options, n_ctx=getattr(args, 'n_ctx', 16), ctx_init=getattr(args, 'ctx_init', None))
    elif name == 'biomedclip_fedpgp':
        server = BiomedCLIPFedPGPClassifier(
            **options, n_ctx=getattr(args, 'n_ctx', 16), bottleneck=getattr(args, 'bottleneck', 4),
            ctx_init=getattr(args, 'ctx_init', None))
    elif name == 'biomedclip_trip':
        server = BiomedCLIPTRIPClassifier(
            **options, n_ctx=args.n_ctx, experts=args.trip_experts,
            capacity_train=args.trip_capacity_train, capacity_infer=args.trip_capacity_infer,
            seed=args.seed, text_chunk=args.trip_text_chunk, cluster_iters=args.trip_cluster_iters,
            route_cache_size=args.trip_route_cache)
    elif name == 'biomedclip_adapter':
        server = BiomedCLIPAdapterClassifier(
            **options, adapter_ratio=getattr(args, 'adapter_ratio', .2),
            reduction=getattr(args, 'adapter_reduction', 4))
    elif name == 'biomedclip_lastkblocks':
        server = BiomedCLIPLastKBlocksClassifier(**options, k=getattr(args, 'last_k', 1))
    else:
        constructors = {
            'biomedclip': BiomedCLIPClassifier, 'biomedclip_fedclip': BiomedCLIPFedCLIPClassifier,
            'biomedclip_fedmedclip': BiomedCLIPFedMedCLIPClassifier,
            'biomedclip_fedselect': BiomedCLIPFedSelectClassifier, 'biomedclip_ast': BiomedCLIPASTClassifier,
        }
        if name not in constructors:
            raise ValueError(f'Unsupported active CLIP model: {name}')
        server = constructors[name](**options)
    server = server.to(device)
    models = [copy.deepcopy(server).to(device) for _ in range(args.n_clients)]
    client_labels = getattr(args, 'client_label_names', None)
    if client_labels is not None:
        for cid, local_labels in enumerate(client_labels):
            if local_labels is not None:
                _set_label_space(models[cid], local_labels, device)
    return server, models, client_weights


def _set_label_space(model, label_names, device):
    if hasattr(model, 'set_class_labels'):
        model.set_class_labels(label_names)
        return
    if hasattr(model, 'set_class_tokens'):
        model.set_class_tokens(_build_class_tokens(label_names, device))
        return

    text_features = _build_text_features(label_names, device)
    if hasattr(model, 'text_features'):
        model.text_features = text_features
    elif hasattr(model, 'text_weights'):
        model.text_weights = text_features.t()
    elif hasattr(model, 'class_text_features'):
        model.class_text_features = text_features


def _build_class_tokens(label_names, device):
    """Return isolated cached token IDs for class prompts on ``device``."""
    import open_clip

    labels = tuple(str(name) for name in label_names)
    device = torch.device(device)
    cache_key = (labels, str(device))
    cached = _CLASS_TOKEN_CACHE.get(cache_key)
    if cached is not None:
        return cached.clone()

    tokenizer = open_clip.get_tokenizer(
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    tokens = tokenizer([f'a photo of a {name}.' for name in labels]).to(device)
    _CLASS_TOKEN_CACHE[cache_key] = tokens.clone()
    return tokens.clone()


def _build_text_features(label_names, device, template='a photo of a {name}.'):
    """Return isolated cached CLIP text features for labels on ``device``."""
    import open_clip
    import torch.nn.functional as F

    labels = tuple(str(name) for name in label_names)
    device = torch.device(device)
    cache_key = (labels, str(device), template)
    cached = _TEXT_FEATURE_CACHE.get(cache_key)
    if cached is not None:
        return cached.clone()

    biomedclip_model = (
        'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224')
    model, _, _ = open_clip.create_model_and_transforms(biomedclip_model)
    model.eval()
    tokenizer = open_clip.get_tokenizer(biomedclip_model)
    with torch.no_grad():
        texts = tokenizer([template.format(name=name) for name in labels])
        text_features = F.normalize(model.encode_text(texts), dim=-1)
        text_features = text_features.float().to(device).detach()
    _TEXT_FEATURE_CACHE[cache_key] = text_features.clone()
    return text_features.clone()


def modelsel_hetero(args, device):
    """Model selection for label-heterogeneous FL (e.g., fed_covidxr).

    Builds server_model with global labels, then each client model
    gets its own text_features buffer matching its local label space.
    """
    server_model, models, client_weights = modelsel(args, device)

    client_label_names = getattr(args, 'client_label_names', None)
    if client_label_names is None:
        return server_model, models, client_weights

    for cid, labels in enumerate(client_label_names):
        if labels is not None:
            _set_label_space(models[cid], labels, device)

    return server_model, models, client_weights
