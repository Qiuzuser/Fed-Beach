"""FedAvg + PEGO-SAM†：PEGO（Hu et al., ECCV 2024）迁移到联邦零提示 SAM。

当前unified v4：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。

unified协议：持久客户端AdamW，普通BCE + soft Dice加原Preserve/Diversify正则。
以下损失/优化器来源配方对应legacy协议。

- 微调部位与 FedAvg+LoRA 相同（按 CellSeg1）：冻结 SAM 的三个组件，在图像编码器 qkv 的 q、v 两部分和
  掩码解码器 7 处注意力的 q_proj、v_proj 上各放一组 PEGO LoRA（见 network/SAM/sam_pego.py），另有两类输出头。
  每组 N=4 个秩 r=4 的 LoRA 为用户指定，也是官方 run.sh 在 VLCS、OfficeHome、TerraIncognita、DomainNet 上的取值。
  总秩 16，可训练参数量与 r=16 的 FedAvg+LoRA 相同。
- 本地训练按官方仓库 JudgingH/PEGO（commit fb8700b）的 algorithms.PEGO.update、hparams_registry 和 run.sh：
  - 目标为分割损失（Dice + BCE）+ λ·(Preserve + Diversify)，λ=1e-3（run.sh 的 --ld）；
    正则在全部投影上直接求和，不按层数、组数归一化；
  - Adam，lr=5e-4，betas=(0.9, 0.999)、eps=1e-8，weight_decay=0；无学习率调度，不裁剪梯度；
  - 官方前向用 FP16、更新时转回 FP32；本 benchmark 全程 FP32。
- 联邦部分按 FedAvg（McMahan et al.）和 shaoxiongji/federated-learning：
  - 每个客户端每轮从下发的全局参数开始，并新建优化器；
  - 每层、每个投影、每组的 A 和 B 分别按可见客户端训练样本数加权平均后下发。参数名里带组号，
    组之间不混合，也不先合成 BA 再平均。输出头同样聚合。
  - 没有私有参数，P=G。
"""
import torch

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_pego import inject_sam_pego, sam_pego_penalties
from util.sam.metrics import segmentation_loss

LOSS_COMPONENTS = ('segmentation', 'preserve', 'diversify', 'regularization')


class FedPEGOSAM(FedAvgSAM):
    default_hparams = {'lr': 5e-4, 'weight_decay': 0.0, 'lora_r': 4, 'pego_groups': 4, 'pego_lambda': 1e-3}
    fingerprint_keys = ('lora_r', 'pego_groups', 'pego_lambda')
    has_private_params = False
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        super().__init__(args, train_sizes)
        # {客户端: 最近一轮本地训练各项损失的步均值}，由主循环写进 *_rounds.jsonl
        self.last_components = {}
        self._step_components = []

    def build_model(self, args):
        return inject_sam_pego(super().build_model(args), args.lora_r, args.pego_groups)

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
        return torch.optim.Adam([p for p in self.model.parameters() if p.requires_grad],
                                lr=self.args.lr, betas=(0.9, 0.999), eps=1e-8,
                                weight_decay=self.args.weight_decay)

    def training_loss(self, outputs, labels):
        segmentation = self.segmentation_loss(outputs, labels)
        preserve, diversify = sam_pego_penalties(self.model)
        regularization = self.args.pego_lambda * (preserve + diversify)
        self._step_components.append(
            torch.stack((segmentation, preserve, diversify, regularization)).detach())
        return segmentation + regularization

    def client_train(self, client_id, loader, round_idx):
        """FedAvgSAM 的本地训练，另记分割损失、Preserve、Diversify、λ×正则的步均值；返回的损失为总目标。"""
        self._step_components = []
        loss = super().client_train(client_id, loader, round_idx)
        means = torch.stack(self._step_components).mean(dim=0).tolist()
        self.last_components[client_id] = dict(zip(LOSS_COMPONENTS, means))
        self._step_components = []
        return loss
