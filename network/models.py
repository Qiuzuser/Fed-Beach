import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
import open_clip
from network.lora import inject_lora, inject_lora_frozen_a
from network.prompt import PromptedViTEncoder, OTPViTEncoder, APTViTEncoder

BIOMEDCLIP_FEAT_DIM = 512


class AlexNet(nn.Module):
    def __init__(self, num_classes=10):
        super(AlexNet, self).__init__()
        self.features = nn.Sequential(
            OrderedDict([
                ('conv1', nn.Conv2d(3, 64, kernel_size=11, stride=4, padding=2)),
                ('bn1', nn.BatchNorm2d(64)),
                ('relu1', nn.ReLU(inplace=True)),
                ('maxpool1', nn.MaxPool2d(kernel_size=3, stride=2)),

                ('conv2', nn.Conv2d(64, 192, kernel_size=5, padding=2)),
                ('bn2', nn.BatchNorm2d(192)),
                ('relu2', nn.ReLU(inplace=True)),
                ('maxpool2', nn.MaxPool2d(kernel_size=3, stride=2)),

                ('conv3', nn.Conv2d(192, 384, kernel_size=3, padding=1)),
                ('bn3', nn.BatchNorm2d(384)),
                ('relu3', nn.ReLU(inplace=True)),

                ('conv4', nn.Conv2d(384, 256, kernel_size=3, padding=1)),
                ('bn4', nn.BatchNorm2d(256)),
                ('relu4', nn.ReLU(inplace=True)),

                ('conv5', nn.Conv2d(256, 256, kernel_size=3, padding=1)),
                ('bn5', nn.BatchNorm2d(256)),
                ('relu5', nn.ReLU(inplace=True)),
                ('maxpool5', nn.MaxPool2d(kernel_size=3, stride=2)),
            ])
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))

        self.classifier = nn.Sequential(
            OrderedDict([
                ('fc1', nn.Linear(256 * 6 * 6, 4096)),
                ('bn6', nn.BatchNorm1d(4096)),
                ('relu6', nn.ReLU(inplace=True)),

                ('fc2', nn.Linear(4096, 4096)),
                ('bn7', nn.BatchNorm1d(4096)),
                ('relu7', nn.ReLU(inplace=True)),

                ('fc3', nn.Linear(4096, num_classes)),
            ])
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def getallfea(self, x):
        fealist = []
        for i in range(len(self.features)):
            if i in [1, 5, 9, 12, 15]:
                fealist.append(x.clone().detach())
            x = self.features[i](x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        for i in range(len(self.classifier)):
            if i in [1, 4]:
                fealist.append(x.clone().detach())
            x = self.classifier[i](x)
        return fealist

    def getfinalfea(self, x):
        for i in range(len(self.features)):
            x = self.features[i](x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        for i in range(len(self.classifier)):
            if i == 6:
                return [x]
            x = self.classifier[i](x)
        return x

    def get_sel_fea(self, x, plan=0):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        if plan == 0:
            y = x
        elif plan == 1:
            y = self.classifier[5](self.classifier[4](self.classifier[3](
                self.classifier[2](self.classifier[1](self.classifier[0](x))))))
        else:
            y = []
            y.append(x)
            x = self.classifier[2](self.classifier[1](self.classifier[0](x)))
            y.append(x)
            x = self.classifier[5](self.classifier[4](self.classifier[3](x)))
            y.append(x)
            y = torch.cat(y, dim=1)
        return y


class PamapModel(nn.Module):
    def __init__(self, n_feature=64, out_dim=10):
        super(PamapModel, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels=27, out_channels=16, kernel_size=(1, 9))
        self.bn1 = nn.BatchNorm2d(16)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=(1, 2), stride=2)
        self.conv2 = nn.Conv2d(
            in_channels=16, out_channels=32, kernel_size=(1, 9))
        self.bn2 = nn.BatchNorm2d(32)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=(1, 2), stride=2)
        self.fc1 = nn.Linear(in_features=32*44, out_features=n_feature)
        self.fc1_relu = nn.ReLU()
        self.fc2 = nn.Linear(in_features=n_feature, out_features=out_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(self.relu1(self.bn1(x)))
        x = self.conv2(x)
        x = self.pool2(self.relu2(self.bn2(x)))
        x = x.reshape(-1, 32 * 44)
        feature = self.fc1_relu(self.fc1(x))
        out = self.fc2(feature)
        return out

    def getallfea(self, x):
        fealist = []
        x = self.conv1(x)
        fealist.append(x.clone().detach())
        x = self.pool1(self.relu1(self.bn1(x)))
        x = self.conv2(x)
        fealist.append(x.clone().detach())
        return fealist

    def getfinalfea(self, x):
        x = self.conv1(x)
        x = self.pool1(self.relu1(self.bn1(x)))
        x = self.conv2(x)
        x = self.pool2(self.relu2(self.bn2(x)))
        x = x.reshape(-1, 32 * 44)
        feature = self.fc1_relu(self.fc1(x))
        return [feature]

    def get_sel_fea(self, x, plan=0):
        if plan == 0:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.reshape(-1, 32 * 44)
            fealist = x
        elif plan == 1:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.reshape(-1, 32 * 44)
            feature = self.fc1_relu(self.fc1(x))
            fealist = feature
        else:
            fealist = []
            x = self.conv1(x)
            x = self.pool1(self.relu1(self.bn1(x)))
            fealist.append(x.view(x.shape[0], -1))
            x = self.conv2(x)
            x = self.pool2(self.relu2(self.bn2(x)))
            fealist.append(x.view(x.shape[0], -1))
            x = x.reshape(-1, 32 * 44)
            feature = self.fc1_relu(self.fc1(x))
            fealist.append(feature)
            fealist = torch.cat(fealist, dim=1)
        return fealist


class lenet5v(nn.Module):
    def __init__(self):
        super(lenet5v, self).__init__()
        self.conv1 = nn.Conv2d(1, 6, 5)
        self.bn1 = nn.BatchNorm2d(6)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.bn2 = nn.BatchNorm2d(16)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.fc1 = nn.Linear(256, 120)
        self.relu3 = nn.ReLU()
        self.fc2 = nn.Linear(120, 84)
        self.relu4 = nn.ReLU()
        self.fc3 = nn.Linear(84, 11)

    def forward(self, x):
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.relu2(y)
        y = self.pool2(y)
        y = y.view(y.shape[0], -1)
        y = self.fc1(y)
        y = self.relu3(y)
        y = self.fc2(y)
        y = self.relu4(y)
        y = self.fc3(y)
        return y

    def getallfea(self, x):
        fealist = []
        y = self.conv1(x)
        fealist.append(y.clone().detach())
        y = self.bn1(y)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.bn2(y)
        fealist.append(y.clone().detach())
        return fealist

    def getfinalfea(self, x):
        y = self.conv1(x)
        y = self.bn1(y)
        y = self.relu1(y)
        y = self.pool1(y)
        y = self.conv2(y)
        y = self.bn2(y)
        y = self.relu2(y)
        y = self.pool2(y)
        y = y.view(y.shape[0], -1)
        return [y]

    def get_sel_fea(self, x, plan=0):
        if plan == 0:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.view(x.shape[0], -1)
            fealist = x
        elif plan == 1:
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.view(x.shape[0], -1)
            x = self.relu3(self.fc1(x))
            x = self.relu4(self.fc2(x))
            fealist = x
        else:
            fealist = []
            x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
            x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
            x = x.view(x.shape[0], -1)
            fealist.append(x)
            x = self.relu3(self.fc1(x))
            fealist.append(x)
            x = self.relu4(self.fc2(x))
            fealist.append(x)
            fealist = torch.cat(fealist, dim=1)
        return fealist


BIOMEDCLIP_MODEL = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'


class BiomedCLIPClassifier(nn.Module):
    def __init__(self, num_classes=8):
        super(BiomedCLIPClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        feat_dim = 512
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        features = self.visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        return self.visual(x)


class BiomedCLIPLoRAClassifier(nn.Module):
    def __init__(self, num_classes=8, r=8, alpha=8.0):
        super(BiomedCLIPLoRAClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = inject_lora(model.visual, r=r, alpha=alpha)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        return self.visual(x)


class BiomedCLIPFFALoRAClassifier(nn.Module):
    def __init__(self, num_classes=8, r=8, alpha=8.0):
        super(BiomedCLIPFFALoRAClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = inject_lora_frozen_a(model.visual, r=r, alpha=alpha)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        return self.visual(x)


class BiomedCLIPPromptClassifier(nn.Module):
    def __init__(self, num_classes=8, n_ctx=16):
        super(BiomedCLIPPromptClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.prompted_visual = PromptedViTEncoder(model.visual, n_ctx=n_ctx)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.prompted_visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.prompted_visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        return self.prompted_visual(x)


class BiomedCLIPOTPClassifier(nn.Module):
    def __init__(self, num_classes=8, n_global=8, n_local=8):
        super(BiomedCLIPOTPClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.otp_visual = OTPViTEncoder(model.visual, n_global=n_global, n_local=n_local)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.otp_visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.otp_visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        return self.otp_visual(x)


class BiomedCLIPAPTClassifier(nn.Module):
    def __init__(self, num_classes=8, n_global=8, n_local=8, num_heads=4):
        super(BiomedCLIPAPTClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.apt_visual = APTViTEncoder(
            model.visual, n_global=n_global, n_local=n_local, num_heads=num_heads)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        features = self.apt_visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.apt_visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        return self.apt_visual(x)


class BiomedCLIPFedCLIPClassifier(nn.Module):
    def __init__(self, num_classes=8):
        super(BiomedCLIPFedCLIPClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.img_adap = nn.Sequential(
            nn.Linear(feat_dim, feat_dim),
            nn.Tanh(),
            nn.Linear(feat_dim, feat_dim),
            nn.Softmax(dim=1),
        )
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = features * self.img_adap(features)
        return self.fc(features)

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = features * self.img_adap(features)
        return [features]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        return features * self.img_adap(features)


class BiomedCLIPFACMICClassifier(nn.Module):
    def __init__(self, num_classes=8, adapter_ratio=0.2):
        super(BiomedCLIPFACMICClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.global_adapter = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4),
            nn.ReLU(),
            nn.Linear(feat_dim // 4, feat_dim),
        )
        self.local_adapter = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // 4),
            nn.ReLU(),
            nn.Linear(feat_dim // 4, feat_dim),
        )
        self.adapter_ratio = adapter_ratio
        self.fc = nn.Linear(feat_dim, num_classes)

    def _adapted_features(self, features):
        g = self.adapter_ratio * self.global_adapter(features) + (1 - self.adapter_ratio) * features
        l = self.adapter_ratio * self.local_adapter(features) + (1 - self.adapter_ratio) * features
        return g + l

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x)
        out = self._adapted_features(features)
        return self.fc(out)

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        out = self._adapted_features(features)
        return [out]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        return self._adapted_features(features)


class BiomedCLIPAdapterClassifier(nn.Module):
    def __init__(self, num_classes=8, adapter_ratio=0.2, reduction=4):
        super(BiomedCLIPAdapterClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.adapter = nn.Sequential(
            nn.Linear(feat_dim, feat_dim // reduction),
            nn.ReLU(),
            nn.Linear(feat_dim // reduction, feat_dim),
        )
        self.adapter_ratio = adapter_ratio
        self.fc = nn.Linear(feat_dim, num_classes)

    def _adapted_features(self, features):
        return self.adapter_ratio * self.adapter(features) + (1 - self.adapter_ratio) * features

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x)
        return self.fc(self._adapted_features(features))

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        return [self._adapted_features(features)]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        return self._adapted_features(features)


class BiomedCLIPLPPClassifier(nn.Module):
    def __init__(self, num_classes=8, label_names=None):
        super(BiomedCLIPLPPClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        tokenizer = open_clip.get_tokenizer(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.fc = nn.Linear(feat_dim, num_classes, bias=False)
        self.logit_scale = nn.Parameter(torch.ones([]) * 2.659)
        if label_names is not None:
            with torch.no_grad():
                texts = tokenizer(label_names)
                text_features = model.encode_text(texts)
                text_features = F.normalize(text_features, dim=-1)
            self.fc.weight = nn.Parameter(text_features.float())

    def forward(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = F.normalize(features, dim=-1)
        logits = self.logit_scale.exp() * self.fc(features)
        return logits

    def getfinalfea(self, x):
        with torch.no_grad():
            features = self.visual(x)
        features = F.normalize(features, dim=-1)
        return [features]

    def get_sel_fea(self, x, plan=0):
        with torch.no_grad():
            features = self.visual(x)
        return F.normalize(features, dim=-1)


class BiomedCLIPBitFitClassifier(nn.Module):
    def __init__(self, num_classes=8):
        super(BiomedCLIPBitFitClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        for name, p in self.visual.named_parameters():
            if 'bias' in name:
                p.requires_grad = True
        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        features = self.visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        features = self.visual(x)
        return features


class BiomedCLIPLastKBlocksClassifier(nn.Module):
    def __init__(self, num_classes=8, k=4):
        super(BiomedCLIPLastKBlocksClassifier, self).__init__()
        model, _, _ = open_clip.create_model_and_transforms(BIOMEDCLIP_MODEL)
        self.visual = model.visual
        for p in self.visual.parameters():
            p.requires_grad = False
        trunk = self.visual.trunk
        total = len(trunk.blocks)
        for block in trunk.blocks[total - k:]:
            for p in block.parameters():
                p.requires_grad = True
        for p in trunk.norm.parameters():
            p.requires_grad = True
        feat_dim = BIOMEDCLIP_FEAT_DIM
        self.fc = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        features = self.visual(x)
        return self.fc(features)

    def getfinalfea(self, x):
        features = self.visual(x)
        return [features]

    def get_sel_fea(self, x, plan=0):
        features = self.visual(x)
        return features
