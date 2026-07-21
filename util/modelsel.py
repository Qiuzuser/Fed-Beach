from network.models import AlexNet, PamapModel, lenet5v, BiomedCLIPClassifier, BiomedCLIPLoRAClassifier, BiomedCLIPFFALoRAClassifier, BiomedCLIPPromptClassifier, BiomedCLIPOTPClassifier, BiomedCLIPAPTClassifier, BiomedCLIPFedCLIPClassifier, BiomedCLIPFACMICClassifier, BiomedCLIPFedMedCLIPClassifier, BiomedCLIPAdapterClassifier, BiomedCLIPFAACLIPClassifier, BiomedCLIPLPPClassifier, BiomedCLIPBitFitClassifier, BiomedCLIPLastKBlocksClassifier, BiomedCLIPZeroShotClassifier, BiomedCLIPFedPGPClassifier, BiomedCLIPFedSelectClassifier, BiomedCLIPSurgicalFTClassifier, BiomedCLIPFedTPGClassifier
import torchvision.models as tv_models
import torch.nn as nn
import copy


def modelsel(args, device):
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
        elif model_name == 'biomedclip_lora':
            r = getattr(args, 'lora_r', 8)
            alpha = getattr(args, 'lora_alpha', 16.0)
            server_model = BiomedCLIPLoRAClassifier(
                num_classes=args.num_classes, r=r, alpha=alpha,
                label_names=label_names).to(device)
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
                label_names=label_names).to(device)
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
            k = getattr(args, 'last_k', 4)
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
            adapter_hidden = getattr(args, 'adapter_hidden', 128)
            adapter_ratio = getattr(args, 'adapter_ratio', 0.2)
            server_model = BiomedCLIPFedSelectClassifier(
                num_classes=args.num_classes, label_names=label_names,
                adapter_hidden=adapter_hidden, adapter_ratio=adapter_ratio).to(device)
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

    client_weights = [1/args.n_clients for _ in range(args.n_clients)]
    models = [copy.deepcopy(server_model).to(device)
              for _ in range(args.n_clients)]

    # Handle label-heterogeneous clients (e.g., fed_covidxr)
    client_label_names = getattr(args, 'client_label_names', None)
    if client_label_names is not None:
        for cid, labels in enumerate(client_label_names):
            if labels is not None:
                tf = _build_text_features(labels, device)
                if hasattr(models[cid], 'text_features'):
                    models[cid].text_features = tf
                elif hasattr(models[cid], 'text_weights'):
                    models[cid].text_weights = tf.t()

    return server_model, models, client_weights


def _build_text_features(label_names, device):
    """Build frozen CLIP text features for given label names."""
    import open_clip
    import torch.nn.functional as F
    import torch
    BIOMEDCLIP_MODEL = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'
    model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
    tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
    with torch.no_grad():
        texts = tokenizer([f'a photo of a {name}.' for name in label_names])
        text_features = model.encode_text(texts)
        text_features = F.normalize(text_features, dim=-1)
    return text_features.float().to(device)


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
            tf = _build_text_features(labels, device)
            if hasattr(models[cid], 'text_features'):
                models[cid].text_features = tf
            elif hasattr(models[cid], 'text_weights'):
                # LPP uses text_weights (transposed)
                models[cid].text_weights = tf.t()

    return server_model, models, client_weights
