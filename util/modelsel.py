from network.models import AlexNet, PamapModel, lenet5v, BiomedCLIPClassifier, BiomedCLIPLoRAClassifier, BiomedCLIPFFALoRAClassifier, BiomedCLIPPromptClassifier, BiomedCLIPOTPClassifier, BiomedCLIPAPTClassifier, BiomedCLIPFedCLIPClassifier, BiomedCLIPFACMICClassifier, BiomedCLIPAdapterClassifier, BiomedCLIPLPPClassifier, BiomedCLIPBitFitClassifier, BiomedCLIPLastKBlocksClassifier
from datautil.prepare_data import ISIC_LABEL_NAMES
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
    elif args.dataset == 'fed_isic2019':
        model_name = getattr(args, 'model', 'resnet50')
        if model_name == 'biomedclip':
            server_model = BiomedCLIPClassifier(num_classes=args.num_classes).to(device)
        elif model_name == 'biomedclip_lora':
            r = getattr(args, 'lora_r', 8)
            alpha = getattr(args, 'lora_alpha', 8.0)
            server_model = BiomedCLIPLoRAClassifier(
                num_classes=args.num_classes, r=r, alpha=alpha).to(device)
        elif model_name == 'biomedclip_ffalora':
            r = getattr(args, 'lora_r', 8)
            alpha = getattr(args, 'lora_alpha', 8.0)
            server_model = BiomedCLIPFFALoRAClassifier(
                num_classes=args.num_classes, r=r, alpha=alpha).to(device)
        elif model_name == 'biomedclip_prompt':
            n_ctx = getattr(args, 'n_ctx', 16)
            server_model = BiomedCLIPPromptClassifier(
                num_classes=args.num_classes, n_ctx=n_ctx).to(device)
        elif model_name == 'biomedclip_otp':
            n_global = getattr(args, 'n_ctx', 8)
            n_local = getattr(args, 'n_ctx_local', 8)
            server_model = BiomedCLIPOTPClassifier(
                num_classes=args.num_classes, n_global=n_global, n_local=n_local).to(device)
        elif model_name == 'biomedclip_apt':
            n_global = getattr(args, 'n_ctx', 8)
            n_local = getattr(args, 'n_ctx_local', 8)
            num_heads = getattr(args, 'apt_heads', 4)
            server_model = BiomedCLIPAPTClassifier(
                num_classes=args.num_classes, n_global=n_global, n_local=n_local,
                num_heads=num_heads).to(device)
        elif model_name == 'biomedclip_fedclip':
            server_model = BiomedCLIPFedCLIPClassifier(
                num_classes=args.num_classes).to(device)
        elif model_name == 'biomedclip_facmic':
            server_model = BiomedCLIPFACMICClassifier(
                num_classes=args.num_classes).to(device)
        elif model_name == 'biomedclip_adapter':
            server_model = BiomedCLIPAdapterClassifier(
                num_classes=args.num_classes).to(device)
        elif model_name == 'biomedclip_lppp':
            server_model = BiomedCLIPLPPClassifier(
                num_classes=args.num_classes, label_names=ISIC_LABEL_NAMES).to(device)
        elif model_name == 'biomedclip_bitfit':
            server_model = BiomedCLIPBitFitClassifier(
                num_classes=args.num_classes).to(device)
        elif model_name == 'biomedclip_lastkblocks':
            k = getattr(args, 'last_k', 4)
            server_model = BiomedCLIPLastKBlocksClassifier(
                num_classes=args.num_classes, k=k).to(device)
        else:
            backbone = tv_models.resnet50(weights=tv_models.ResNet50_Weights.IMAGENET1K_V1)
            backbone.fc = nn.Linear(backbone.fc.in_features, args.num_classes)
            server_model = backbone.to(device)

    client_weights = [1/args.n_clients for _ in range(args.n_clients)]
    models = [copy.deepcopy(server_model).to(device)
              for _ in range(args.n_clients)]
    return server_model, models, client_weights
