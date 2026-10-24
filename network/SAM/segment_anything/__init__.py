# -*- coding: utf-8 -*-
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# 官方 Segment Anything 建模代码，取自 MedSAM 仓库（bowang-lab/MedSAM，commit d71e8a1）的
# segment_anything/，只保留模型定义；predictor、自动掩码生成等推理工具未收录。

from .build_sam import build_sam, build_sam_vit_b, build_sam_vit_h, build_sam_vit_l, sam_model_registry
