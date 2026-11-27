"""TRIP-SAM†：TRIP（Gong et al., *Token-Level Prompt Mixture with Parameter-Free Routing for Federated Domain

当前unified v4（普通BCE + soft Dice）：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。
Generalization*, arXiv:2504.21063）迁移到零提示 SAM 的未见域泛化 prompt 方法。

unified：4专家×8token、有效长度8、持久客户端AdamW，余弦1e-4→1e-6；下面4×2/AdamW为legacy。

- 微调部位与 FedVPT-SAM† 相同（按 PTSAM，见 network/SAM/sam_trip.py）：冻结 SAM 的三个组件，编码器 12 层与解码器
  输入端各一组 prompt，另有两类输出头。每组 prompt 换成 4 个专家 × 每个 2 个 token（用户定，与 FedVPT 每层 8 个
  的参数量相同）；每张图用无参数路由的权重把专家加权求和，插入 2 个 token。
- 路由按官方 utils/generate_weights_multi.py：不加 prompt 的冻结编码器最后一个 block 的 token 做容量约束聚类
  （最多 100 次迭代，eta=1e-4，tol=1e-4），Hungarian 匹配到固定正交键；训练容量系数 1，推理 2（train.sh）。
- 损失按官方 nets/coop2_NR_data.py：分割损失（Dice + BCE）+ α·去偏项，α=1（入口默认 alpha，train.sh 未改），
  温度 T=1。官方的去偏项是以零样本 CLIP 的类别概率为软目标的交叉熵，即 KL(教师‖学生) 加教师熵；SAM 没有
  类别级的零样本预测，这里的教师是不加 prompt 的冻结零提示 SAM 输出的 4 个掩码（输出头之前），对学生的
  4 个掩码逐像素做软目标 BCE，即伯努利分布下同一方向的 KL 加教师熵。
- 优化器按 train.sh 与 methods/FedMoeP_NR_cos.py：AdamW，lr=5e-4、betas=(0.9, 0.98)、eps=1e-7、
  weight_decay=0.01；每个客户端每轮新建，第 r 轮（从 0 起）的学习率为 lr×0.8^r；入口的 warmup 参数实际未生效；
  无梯度裁剪。专家与输出头一起优化。
- 聚合按官方 communication 与论文式 (13)：各层各专家、输出头按可见客户端训练样本数加权平均后广播；
  没有私有参数，P=G。官方另维护 Beta 加权的历史平均模型并用它验证，本综述的 CLIP、VLM 版都不用，这里也不用。
"""
import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_trip import inject_sam_trip, pop_trip_outputs
from util.sam.protocol import is_unified

LOSS_COMPONENTS = ('segmentation', 'anchor', 'anchor_kl')
TEACHER_TEMPERATURE = 1.0   # 官方 CustomCLIP.T


def trip_anchor(masks, teacher, temperature=TEACHER_TEMPERATURE):
    """去偏项：以教师掩码的概率为软目标的逐像素 BCE（乘 T²），及其减去教师熵后的 KL；均对全部像素与掩码取平均。"""
    teacher = teacher.detach()
    target = torch.sigmoid(teacher / temperature)
    anchor = F.binary_cross_entropy_with_logits(masks / temperature, target) * temperature ** 2
    entropy = F.binary_cross_entropy_with_logits(teacher / temperature, target) * temperature ** 2
    return anchor, anchor - entropy


class TRIPSAM(FedAvgSAM):
    default_hparams = {'lr': 5e-4, 'weight_decay': 0.01, 'prompt_tokens': 8, 'decoder_prompt_tokens': 8,
                       'trip_experts': 4, 'trip_alpha': 1.0, 'trip_gamma': 0.8,
                       'trip_capacity_train': 1.0, 'trip_capacity_infer': 2.0}
    fingerprint_keys = ('prompt_tokens', 'decoder_prompt_tokens', 'trip_experts', 'trip_alpha', 'trip_gamma',
                        'trip_capacity_train', 'trip_capacity_infer')
    has_private_params = False
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        super().__init__(args, train_sizes)
        self.last_components = {}
        self._step_components = []

    def build_model(self, args):
        return inject_sam_trip(super().build_model(args), args.prompt_tokens, args.decoder_prompt_tokens,
                               args.trip_experts, args.trip_capacity_train, args.trip_capacity_infer,
                               seed=args.seed, teacher=args.trip_alpha > 0,
                               tokens_per_expert=is_unified(args))

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
        return torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                 lr=self.args.lr, betas=(0.9, 0.98), eps=1e-7, weight_decay=self.args.weight_decay)

    def before_step(self, optimizer, round_idx, step, steps_per_round):
        if self.persist_optimizer:
            return
        for group in optimizer.param_groups:
            group['lr'] = self.args.lr * self.args.trip_gamma ** round_idx

    def training_loss(self, outputs, labels):
        segmentation = self.segmentation_loss(outputs, labels)
        masks, teacher = pop_trip_outputs(self.model)
        if teacher is None:
            anchor = anchor_kl = segmentation.new_zeros(())
        else:
            anchor, anchor_kl = trip_anchor(masks, teacher)
        self._step_components.append(torch.stack((segmentation, anchor, anchor_kl)).detach())
        return segmentation + self.args.trip_alpha * anchor

    def client_train(self, client_id, loader, round_idx):
        """FedAvgSAM 的本地训练，另记分割损失、去偏项（软目标 BCE）及其 KL 部分的步均值；返回的损失为总目标。"""
        self._step_components = []
        loss = super().client_train(client_id, loader, round_idx)
        means = torch.stack(self._step_components).mean(dim=0).tolist()
        self.last_components[client_id] = dict(zip(LOSS_COMPONENTS, means))
        self._step_components = []
        return loss

    def routing_config(self):
        model = self.model
        return {'experts': model.num_experts, 'encoder_tokens': model.image_encoder.blocks[0].experts.shape[1],
                'decoder_tokens': model.mask_decoder.experts.shape[1],
                'capacity_train': model.capacity_train, 'capacity_infer': model.capacity_infer,
                'seed': model.route_seed, 'max_iters': model.cluster_iters,
                'eta': model.route_eta, 'tol': model.route_tol, 'teacher': model.teacher}

    def state_dict(self):
        state = super().state_dict()
        if self.persist_optimizer:
            state['routing'] = {'config': self.routing_config(),
                                'keys': self.model.route_keys.detach().cpu().clone()}
        return state

    def load_state_dict(self, state):
        if self.persist_optimizer:
            routing = state.get('routing')
            if routing is None or routing['config'] != self.routing_config():
                raise ValueError('Missing or incompatible TRIP routing configuration')
            keys = routing['keys']
            if keys.shape != self.model.route_keys.shape or not torch.isfinite(keys).all():
                raise ValueError('Incompatible TRIP routing keys')
            self.model.route_keys.copy_(keys)
            # Deterministic caches are recomputed using the restored keys/backbone.
            self.model._routes.clear()
            self.model._teachers.clear()
            self.model.last_masks = self.model.last_teacher = None
        super().load_state_dict(state)
