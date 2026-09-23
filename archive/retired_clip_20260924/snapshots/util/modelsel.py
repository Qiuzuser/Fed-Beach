from network.models import AlexNet, PamapModel, lenet5v, BiomedCLIPClassifier, BiomedCLIPLoRAClassifier, BiomedCLIPFFALoRAClassifier, BiomedCLIPPromptClassifier, BiomedCLIPOTPClassifier, BiomedCLIPAPTClassifier, BiomedCLIPFedCLIPClassifier, BiomedCLIPFACMICClassifier, BiomedCLIPFedMedCLIPClassifier, BiomedCLIPAdapterClassifier, BiomedCLIPFAACLIPClassifier, BiomedCLIPLPPClassifier, BiomedCLIPBitFitClassifier, BiomedCLIPLastKBlocksClassifier, BiomedCLIPZeroShotClassifier, BiomedCLIPFedPGPClassifier, BiomedCLIPFedSelectClassifier, BiomedCLIPSurgicalFTClassifier, BiomedCLIPFedTPGClassifier
import torchvision.models as tv_models
import torch
import torch.nn as nn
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
    client_weights = _client_weights(
        args.n_clients, getattr(args, 'unseen_client', -1))

    if args.dataset in ['vlcs', 'pacs', 'off_home', 'off-cal', 'covid']:
        server_model = AlexNet(num_classes=args.num_classes).to(device)
    elif 'medmnist' in args.dataset:
        server_model = lenet5v().to(device)
    elif 'pamap' in args.dataset:
        server_model = PamapModel().to(device)
    elif args.dataset in ['fed_isic2019', 'fed_gdr', 'fed_camelyon17', 'fed_covidxr']:
        label_names = getattr(args, 'label_names', None)
        model_name = getattr(args, 'model', 'resnet50')
        if model_name == 'biomedclip':
            server_model = BiomedCLIPClassifier(num_classes=args.num_classes,
                label_names=label_names).to(device)
        elif model_name == 'biomedclip_ast':
            server_model = BiomedCLIPASTClassifier(
                num_classes=args.num_classes, label_names=label_names).to(device)
        elif model_name == 'biomedclip_lora':
            r = getattr(args, 'lora_r', 8)
            alpha = getattr(args, 'lora_alpha', 16.0)
            official_clip_lora = getattr(args, 'alg', None) in ('fedavglora', 'fedavglora_r16')
            official_fedsa_lora = getattr(args, 'alg', None) == 'fedsalora'
            server_model = BiomedCLIPLoRAClassifier(
                num_classes=args.num_classes, r=r, alpha=alpha,
                label_names=label_names,
                dropout=(getattr(args, 'lora_dropout', 0.25 if official_clip_lora else 0.05)
                         if official_clip_lora or official_fedsa_lora else 0.05),
                official_clip_lora=official_clip_lora,
                official_fedsa_lora=official_fedsa_lora).to(device)
        elif model_name == 'biomedclip_pego':
            server_model = BiomedCLIPPEGOClassifier(
                num_classes=args.num_classes, r=getattr(args, 'lora_r', 4),
                groups=getattr(args, 'pego_groups', 4), label_names=label_names).to(device)
        elif model_name == 'biomedclip_ffalora':
            r = getattr(args, 'lora_r', 8)
            alpha = getattr(args, 'lora_alpha', 8.0)
            server_model = BiomedCLIPFFALoRAClassifier(
                num_classes=args.num_classes, r=r, alpha=alpha,
                label_names=label_names).to(device)
        elif model_name == 'biomedclip_prompt':
            n_ctx = getattr(args, 'n_ctx', 16)
            ctx_init = getattr(args, 'ctx_init', None)
            server_model = BiomedCLIPPromptClassifier(
                num_classes=args.num_classes, n_ctx=n_ctx,
                label_names=label_names, ctx_init=ctx_init).to(device)
        elif model_name == 'biomedclip_trip':
            server_model = BiomedCLIPTRIPClassifier(
                num_classes=args.num_classes, label_names=label_names,
                n_ctx=args.n_ctx, experts=args.trip_experts,
                capacity_train=args.trip_capacity_train, capacity_infer=args.trip_capacity_infer,
                seed=args.seed, text_chunk=args.trip_text_chunk,
                cluster_iters=args.trip_cluster_iters, route_cache_size=args.trip_route_cache).to(device)
        elif model_name == 'biomedclip_otp':
            n_ctx = getattr(args, 'n_ctx', 16)
            ot_eps = getattr(args, 'ot_eps', 0.1)
            ot_iters = getattr(args, 'ot_iters', 100)
            server_model = BiomedCLIPOTPClassifier(
                num_classes=args.num_classes, n_ctx=n_ctx,
                label_names=label_names,
                ot_eps=ot_eps, ot_max_iter=ot_iters).to(device)
        elif model_name == 'biomedclip_apt':
            n_ctx = getattr(args, 'n_ctx', 16)
            server_model = BiomedCLIPAPTClassifier(
                num_classes=args.num_classes, n_ctx=n_ctx,
                n_clients=args.n_clients, label_names=label_names,
                seed=getattr(args, 'seed', 0)).to(device)
        elif model_name == 'biomedclip_fedclip':
            server_model = BiomedCLIPFedCLIPClassifier(
                num_classes=args.num_classes,
                label_names=label_names).to(device)
        elif model_name == 'biomedclip_facmic':
            server_model = BiomedCLIPFACMICClassifier(
                num_classes=args.num_classes,
                label_names=label_names).to(device)
        elif model_name in ('biomedclip_fedmedclip', 'biomedclip_fedmedclip_full'):
            server_model = BiomedCLIPFedMedCLIPClassifier(
                num_classes=args.num_classes,
                label_names=label_names).to(device)
        elif model_name == 'biomedclip_adapter':
            server_model = BiomedCLIPAdapterClassifier(
                num_classes=args.num_classes,
                label_names=label_names,
                adapter_ratio=getattr(args, 'adapter_ratio', .2),
                reduction=getattr(args, 'adapter_reduction', 4)).to(device)
        elif model_name == 'biomedclip_faaclip':
            server_model = BiomedCLIPFAACLIPClassifier(
                num_classes=args.num_classes,
                label_names=label_names).to(device)
        elif model_name == 'biomedclip_lppp':
            server_model = BiomedCLIPLPPClassifier(
                num_classes=args.num_classes, label_names=label_names).to(device)
        elif model_name == 'biomedclip_bitfit':
            server_model = BiomedCLIPBitFitClassifier(
                num_classes=args.num_classes, label_names=label_names).to(device)
        elif model_name == 'biomedclip_lastkblocks':
            k = getattr(args, 'last_k', 1)
            server_model = BiomedCLIPLastKBlocksClassifier(
                num_classes=args.num_classes, k=k,
                label_names=label_names).to(device)
        elif model_name == 'biomedclip_zeroshot':
            server_model = BiomedCLIPZeroShotClassifier(
                num_classes=args.num_classes, label_names=label_names).to(device)
        elif model_name == 'biomedclip_fedpgp':
            n_ctx = getattr(args, 'n_ctx', 16)
            bottleneck = getattr(args, 'bottleneck', 4)
            ctx_init = getattr(args, 'ctx_init', None)
            server_model = BiomedCLIPFedPGPClassifier(
                num_classes=args.num_classes, n_ctx=n_ctx, bottleneck=bottleneck,
                label_names=label_names, ctx_init=ctx_init).to(device)
        elif model_name == 'biomedclip_fedselect':
            server_model = BiomedCLIPFedSelectClassifier(
                num_classes=args.num_classes, label_names=label_names).to(device)
        elif model_name == 'biomedclip_surgicalft':
            tune_option = getattr(args, 'tune_option', 'last_n')
            n_blocks = int(getattr(args, 'n_blocks', 4))
            server_model = BiomedCLIPSurgicalFTClassifier(
                num_classes=args.num_classes, label_names=label_names,
                tune_option=tune_option, n_blocks=n_blocks).to(device)
        elif model_name == 'biomedclip_fedtpg':
            n_ctx = getattr(args, 'n_ctx', 4)
            d_ctx = getattr(args, 'd_ctx', 1)
            depth = getattr(args, 'prompt_depth', 0)
            server_model = BiomedCLIPFedTPGClassifier(
                num_classes=args.num_classes, n_ctx=n_ctx, d_ctx=d_ctx,
                depth=depth, label_names=label_names).to(device)
        else:
            backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
            backbone.fc = nn.Linear(backbone.fc.in_features, args.num_classes)
            server_model = backbone.to(device)

    models = [copy.deepcopy(server_model).to(device)
              for _ in range(args.n_clients)]

    # Handle label-heterogeneous clients (e.g., fed_covidxr)
    client_label_names = getattr(args, 'client_label_names', None)
    if client_label_names is not None:
        for cid, labels in enumerate(client_label_names):
            if labels is not None:
                _set_label_space(models[cid], labels, device)

    return server_model, models, client_weights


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
