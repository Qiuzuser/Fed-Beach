"""FedPGP-SAM†：FedPGP（Cui et al., ICML 2024）迁移到零提示 SAM 的个性化 prompt 方法。

当前unified v4（普通BCE + soft Dice）：原生mask0、无新增任务头，统一AdamW初始lr=1e-4、weight_decay=.1，余弦衰减至1e-6；以下原方法优化描述用于legacy溯源。

unified：sigma与VPT配对初始化，持久客户端Adam 1e-4；sigma/H共享、U/V私有。下述SGD仅用于legacy。

- 微调部位与 FedVPT-SAM† 相同（按 PTSAM，见 network/SAM/sam_pgp.py）：冻结 SAM 的三个组件，编码器 12 层与
  解码器输入端各一组 prompt，每组 8 个（Prompt 范式统一的取值）；另有两类输出头。
- 每组 prompt = sigma + U V（官方 PromptLearner）：sigma 与输出头共享，按可见客户端训练样本数加权聚合并广播
  （fed_utils.average_weights）；U、V 是秩 4 的私有低秩项（官方 bottleneck=4），留在各客户端，不上传。
- 损失按官方 FedPGP.forward_backward：
  分割损失（个性化分支）+ μ·CE([cos(h_0, h_G), cos(h_G, h_k)] / T, 目标 0)，μ=1，T=0.5。
  h_0、h_G、h_k 分别是不加 prompt 的冻结 SAM、只用 sigma、用 sigma+UV 时的表征；
  官方用三路类别文本特征，SAM 没有文本端，这里改用解码器输出的 4 个 mask token 嵌入，展平后每张图一个向量。
- 优化器按官方 configs/trainers/PLOT/vit_b16.yaml 与 Dassl 默认值：SGD，lr=1e-3，momentum=0.9，
  weight_decay=5e-4，学习率不变（single_step、gamma=1），无 warmup；sigma、U、V 和输出头一起优化。
  每个客户端每轮新建优化器，与其他 SAM 方法一致（官方串行复用同一个 trainer）。
- P 用广播的 sigma 加本客户端的 U V，即官方每轮评估的个性化模型。G、U 用只含 sigma（论文的 global prompt）
  和输出头的全局模型，与本综述 CLIP、VLM 版 FedPGP 相同；论文的留一域泛化是各客户端个性化模型在目标域上的
  平均，本 benchmark 的 U 统一用全局模型。

对比项同时依赖全局分支和个性化分支。为避免同时保留两路计算图（显存约翻倍），分两次反传：
先对全局分支求对比项关于 h_G 的偏导（h_k 取当前值），再对个性化分支求分割损失与对比项关于 h_k 的偏导；
两次梯度之和与同时反传完全相等，代价是每步多一次不求梯度的个性化前向。
"""
import torch
import torch.nn.functional as F

from alg.SAM.fedavg_sam import FedAvgSAM
from network.SAM.sam_pgp import inject_sam_pgp, pop_mask_tokens, set_prompt_mode
from util.sam.protocol import is_unified

LOSS_COMPONENTS = ('segmentation', 'contrastive', 'cos_reference_global', 'cos_global_personal')


def is_private(name):
    """留在客户端的参数：各组 prompt 的低秩项 U、V。"""
    return name.endswith('.U') or name.endswith('.V')


def pgp_contrastive(reference, global_feat, personal_feat, temp):
    """官方的对比项：正对 (h_0, h_G)、负对 (h_G, h_k) 的余弦相似度除以温度，对第 0 项做交叉熵。"""
    pos = F.cosine_similarity(reference, global_feat, dim=-1)
    neg = F.cosine_similarity(global_feat, personal_feat, dim=-1)
    logits = torch.stack((pos, neg), dim=1) / temp
    target = torch.zeros(logits.shape[0], dtype=torch.long, device=logits.device)
    return F.cross_entropy(logits, target), pos, neg


class FedPGPSAM(FedAvgSAM):
    default_hparams = {'lr': 1e-3, 'weight_decay': 5e-4, 'prompt_tokens': 8, 'decoder_prompt_tokens': 8,
                       'pgp_rank': 4, 'pgp_mu': 1.0, 'pgp_temp': 0.5}
    fingerprint_keys = ('prompt_tokens', 'decoder_prompt_tokens', 'pgp_rank', 'pgp_mu', 'pgp_temp')
    has_private_params = True
    uses_persistent_optimizer = True

    def __init__(self, args, train_sizes):
        super().__init__(args, train_sizes)
        initial = self.global_state
        self.global_state = {k: v for k, v in initial.items() if not is_private(k)}
        # 各客户端从同一份初始 U、V 开始（官方第 0 轮所有客户端加载同一个模型）
        self.private_states = {c: {k: v.clone() for k, v in initial.items() if is_private(k)}
                               for c in self.client_weights}
        self.last_components = {}
        self._step_components = []

    def build_model(self, args):
        return inject_sam_pgp(super().build_model(args), args.prompt_tokens, args.decoder_prompt_tokens,
                              args.pgp_rank, paired_init=is_unified(args))

    def make_optimizer(self):
        if self.persist_optimizer:
            return self.unified_adamw_optimizer()
        return torch.optim.SGD([p for p in self.model.parameters() if p.requires_grad],
                               lr=self.args.lr, momentum=0.9, weight_decay=self.args.weight_decay,
                               dampening=0, nesterov=False)

    def load_client(self, client_id):
        self._load(self.global_state)
        self._load(self.private_states[client_id])
        set_prompt_mode(self.model, 'personal')

    def collect_update(self, client_id, update):
        self.private_states[client_id] = {k: v for k, v in update.items() if is_private(k)}
        self._add_weighted({k: v for k, v in update.items() if not is_private(k)},
                           self.client_weights[client_id])

    def _features(self, images, mode):
        set_prompt_mode(self.model, mode)
        logits = self.model(images)
        return logits, pop_mask_tokens(self.model)

    def train_step(self, images, labels, optimizer, round_idx, step, steps_per_round):
        mu, temp = self.args.pgp_mu, self.args.pgp_temp
        optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            reference = self._features(images, 'none')[1]
            personal_value = self._features(images, 'personal')[1]
        # 全局分支：对比项关于 h_G 的偏导，h_k 取当前值
        global_feat = self._features(images, 'global')[1]
        (mu * pgp_contrastive(reference, global_feat, personal_value, temp)[0]).backward()
        global_value = global_feat.detach()
        # 个性化分支：分割损失，加对比项关于 h_k 的偏导
        logits, personal_feat = self._features(images, 'personal')
        segmentation = self.segmentation_loss(logits, labels)
        contrastive, pos, neg = pgp_contrastive(reference, global_value, personal_feat, temp)
        loss = segmentation + mu * contrastive
        loss.backward()
        self.before_step(optimizer, round_idx, step, steps_per_round)
        optimizer.step()
        self._step_components.append(
            torch.stack((segmentation, contrastive, pos.mean(), neg.mean())).detach())
        return loss.item()

    def client_train(self, client_id, loader, round_idx):
        """FedAvgSAM 的本地训练，另记分割损失、对比项和两组余弦相似度的步均值；返回的损失为总目标。"""
        self._step_components = []
        loss = super().client_train(client_id, loader, round_idx)
        means = torch.stack(self._step_components).mean(dim=0).tolist()
        self.last_components[client_id] = dict(zip(LOSS_COMPONENTS, means))
        self._step_components = []
        return loss

    def global_model(self):
        """G、U 用的全局模型：sigma 与输出头，不含任何客户端的 U、V。"""
        self._load(self.global_state)
        set_prompt_mode(self.model, 'global')
        return self.model

    def personal_model(self, client_id):
        self.load_client(client_id)
        return self.model

    def state_dict(self):
        return {**super().state_dict(), 'private_states': self.private_states}

    def load_state_dict(self, state):
        self.private_states = state['private_states']
        super().load_state_dict(state)
