# Copyright (c) Microsoft Corporation.
# Licensed under the MIT License.

import torch.nn as nn
import open_clip
from utils.clip_util import freeze_param, get_image_features

BIOMEDCLIP_MODEL = 'hf-hub:microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224'


class ClipModelat(object):

    CLIP_MODELS = [
        BIOMEDCLIP_MODEL,
    ]

    def __init__(self, model_name=BIOMEDCLIP_MODEL, device='cuda', logger=None, imgadpy=True, freezepy=True):
        self.logger = logger
        if type(model_name) is int:
            model_name = self.index_to_model(model_name)
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, device=device)
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.model.eval()
        self.model.to(device)
        self.model_name = model_name
        self.imgadpy = imgadpy
        self.freezepy = freezepy
        self.device = device

    def initdgatal(self, dataloader):

        for batch in dataloader:
            image, _, label = batch
            image = image.to(self.device)
            label = label.to(self.device)
            image_features = get_image_features(
                image, self.model, self.preprocess)
            break
        if self.freezepy:
            freeze_param(self.model)

        if self.imgadpy:
            self.img_adap = nn.Sequential(nn.Linear(image_features.shape[1], image_features.shape[1]), nn.Tanh(
            ), nn.Linear(image_features.shape[1], image_features.shape[1]), nn.Softmax(dim=1)).to(self.device)

    def index_to_model(self, index):
        return self.CLIP_MODELS[index]

    @staticmethod
    def get_model_name_by_index(index):
        name = ClipModelat.CLIP_MODELS[index]
        name = name.replace('/', '_')
        return name

    def setselflabel(self, labels):
        self.labels = labels

    def tokenize(self, texts):
        return self.tokenizer(texts)
