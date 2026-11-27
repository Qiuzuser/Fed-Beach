"""SAM 的 TRIP prompt 专家与无参数路由，供 TRIP-SAM† 使用。

prompt 的位置与 FedVPT-SAM†、FedPGP-SAM† 相同（按 PTSAM，见 network/SAM/sam_vpt.py）：
- 冻结 SAM 的三个组件；
- 图像编码器 12 层各有一组 prompt，在该层输入端加入图像 token 序列，同一张图的各窗口共享；
- 掩码解码器输入 token 序列末尾接一组 prompt，保留输出 token 和 no-prompt embedding。

每组 prompt 按 TRIP 官方仓库 GongShuai8210/TRIP（commit 7ddd1e5）nets/coop2_NR_data.py 换成 M 个专家，
每个专家 L 个 token，独立用 N(0, 0.02) 初始化（官方 ParameterList 重复包装同一张量，各专家共用存储，
本综述的 CLIP、VLM 版都改为独立存储）。每张图按论文式 (8) 用路由权重把专家加权求和，插入的仍是 L 个 token；
13 组 prompt 共用同一张图的一组权重。

路由无可训练参数（network/common/trip_routing.py，与 CLIP、VLM 版共用）：取不加 prompt 的冻结编码器最后一个
block 的输出（neck 之前，64×64=4096 个 token，对应官方最后一个视觉 Transformer 层、ln_post 之前的 token），
做容量约束聚类，再用 Hungarian 把簇一对一匹配到固定的正交路由键；专家权重为匹配到的簇保留的 token 数占比。
训练用容量系数 1，推理用 2。

去偏损失的教师是不加 prompt 的冻结零提示 SAM：解码器输出的 4 个低分辨率原生掩码 logits。

路由与教师都只依赖图像和冻结的 SAM，按图像内容的指纹缓存：同一张图只计算一次，之后的轮次和评估直接复用。
4096 个 token 的聚类在 CPU 上每张图要 10 秒以上，所以放在图像所在的 GPU 上做，结果与 CPU 一致。
"""
import torch
import torch.nn as nn

from network.SAM.sam_vpt import prompted_block_forward
from network.SAM.sam_seg import select_segmentation_output
from network.common.trip_routing import cluster_tokens, match_experts

EXPERT_INIT_STD = 0.02  # 官方 nn.init.normal_(std=0.02)
FINGERPRINT_SEED = 0
_fingerprint_weights = {}


def image_fingerprints(images):
    """batch 中每张图像内容的指纹（8 个整数的元组），作为路由与教师缓存的键。

    把图像的 FP32 位模式拆成高、低 16 位，分别与 4 组固定的 [0, 2^15) 随机整数做 int64 内积：不会溢出，
    结果与求和顺序无关，所以完全确定；两张不同图像的指纹相同的概率不超过 2^-60。在 GPU 上算，
    不必把整张图拷回 CPU 哈希（这台机器的 CPU 负载很高，4 张 1024×1024 的图哈希要约 0.3 秒）。
    """
    bits = images.detach().float().contiguous().view(torch.int32).flatten(1).long() & 0xFFFFFFFF
    key = (bits.shape[1], bits.device)
    if key not in _fingerprint_weights:
        generator = torch.Generator().manual_seed(FINGERPRINT_SEED)
        _fingerprint_weights[key] = torch.randint(0, 2 ** 15, (4, bits.shape[1]), generator=generator,
                                                  dtype=torch.int32).to(bits.device)
    sums = [(half * weights).sum(dim=1) for half in (bits & 0xFFFF, bits >> 16)
            for weights in _fingerprint_weights[key]]
    return [tuple(row) for row in torch.stack(sums, dim=1).tolist()]


class TRIPBlock(nn.Module):
    """SAM 图像编码器的一个 block 加本层的 M 个 prompt 专家；不给权重时就是原 block。"""

    def __init__(self, block, experts, tokens):
        super().__init__()
        self.block = block.requires_grad_(False)
        self.experts = nn.Parameter(torch.empty(experts, tokens, block.norm1.normalized_shape[0]))
        nn.init.normal_(self.experts, std=EXPERT_INIT_STD)

    def forward(self, x, weights=None):
        if weights is None:
            return self.block(x)
        return prompted_block_forward(self.block, x, torch.einsum('bm,mld->bld', weights, self.experts))


class TRIPMaskDecoder(nn.Module):
    """掩码解码器输入 token 序列末尾接按路由权重混合的 prompt；原解码器冻结。"""

    def __init__(self, mask_decoder, experts, tokens):
        super().__init__()
        self.decoder = mask_decoder.requires_grad_(False)
        self.experts = nn.Parameter(torch.empty(experts, tokens, mask_decoder.transformer_dim))
        nn.init.normal_(self.experts, std=EXPERT_INIT_STD)

    def predict_masks(self, image_embeddings, image_pe, sparse_prompt_embeddings, dense_prompt_embeddings,
                      weights=None):
        if weights is not None:
            prompt = torch.einsum('bm,mld->bld', weights, self.experts)
            sparse_prompt_embeddings = torch.cat((sparse_prompt_embeddings, prompt), dim=1)
        return self.decoder.predict_masks(
            image_embeddings=image_embeddings, image_pe=image_pe,
            sparse_prompt_embeddings=sparse_prompt_embeddings, dense_prompt_embeddings=dense_prompt_embeddings)


class TRIPSegmenter(nn.Module):
    """接管 SAMSegmenter 的组件，前向依次为：路由（不加 prompt 的冻结编码器）→ 混合专家的编码器 → 解码器 → 原生mask0。

    训练时同时取教师掩码；最近一次前向的学生掩码与教师掩码留在 last_masks、last_teacher，由训练损失取用。
    """

    def __init__(self, segmenter, experts, tokens, decoder_tokens, capacity_train, capacity_infer, seed,
                 teacher=True, cluster_iters=100):
        super().__init__()
        for component in (segmenter.image_encoder, segmenter.prompt_encoder, segmenter.mask_decoder):
            component.requires_grad_(False)
        self.image_encoder = segmenter.image_encoder
        self.image_encoder.blocks = nn.ModuleList(
            TRIPBlock(block, experts, tokens) for block in self.image_encoder.blocks)
        self.prompt_encoder = segmenter.prompt_encoder
        self.mask_decoder = TRIPMaskDecoder(segmenter.mask_decoder, experts, decoder_tokens)
        self.output_mode = getattr(segmenter, 'output_mode', 'legacy_head')
        if self.output_mode == 'legacy_head':
            self.head = segmenter.head
        self.input_normalizer = getattr(segmenter, 'input_normalizer', nn.Identity())
        self.reference_params = segmenter.reference_params
        self.num_experts = experts
        keys = torch.empty(experts, self.image_encoder.blocks[-1].block.norm1.normalized_shape[0])
        nn.init.orthogonal_(keys, generator=torch.Generator().manual_seed(seed))   # 官方 nn.init.orthogonal_
        self.register_buffer('route_keys', keys)
        self.capacity_train, self.capacity_infer = capacity_train, capacity_infer
        self.route_seed, self.cluster_iters, self.teacher = seed, cluster_iters, teacher
        self.route_eta, self.route_tol = 1e-4, 1e-4
        # 命中缓存时不做 CPU 上的张量运算：机器负载高时 CPU 上拼接几 MB 的张量就要几百毫秒
        self._routes = {}     # (图像指纹, 容量系数) -> M 个专家权重（Python 浮点数元组）
        self._teachers = {}   # 图像指纹 -> CPU 上的 4×256×256 教师掩码 logits，取用时逐个拷到 GPU 再拼接
        self.last_masks = self.last_teacher = None

    def _embed(self, images):
        encoder = self.image_encoder
        x = encoder.patch_embed(images)
        return x if encoder.pos_embed is None else x + encoder.pos_embed

    def _decode(self, embeddings, weights=None):
        batch = embeddings.shape[0]
        # 与 SAMSegmenter 相同的零提示：稀疏提示为空，稠密提示为 no_mask_embed，按 batch 扩展
        sparse, dense = self.prompt_encoder(points=None, boxes=None, masks=None)
        masks, _ = self.mask_decoder.predict_masks(
            image_embeddings=embeddings, image_pe=self.prompt_encoder.get_dense_pe(),
            sparse_prompt_embeddings=sparse.expand(batch, -1, -1),
            dense_prompt_embeddings=dense.expand(batch, -1, -1, -1), weights=weights)
        return masks

    def _route(self, tokens, capacity):
        _, centroids, counts, _ = cluster_tokens(tokens.flatten(0, 1), self.num_experts, capacity, self.route_seed,
                                                 self.cluster_iters, eta=self.route_eta, tol=self.route_tol,
                                                 device=tokens.device)
        return tuple(match_experts(centroids, self.route_keys, counts).tolist())

    @torch.no_grad()
    def route(self, x, images):
        """每张图的专家权重 (B, M)，训练时另返回教师掩码 logits；缓存里没有的图像才做一次不加 prompt 的前向。"""
        capacity = self.capacity_train if self.training else self.capacity_infer
        need_teacher = self.training and self.teacher
        prints = image_fingerprints(images)
        missing = [i for i, p in enumerate(prints)
                   if (p, capacity) not in self._routes or (need_teacher and p not in self._teachers)]
        if missing:
            tokens = x[missing]
            for block in self.image_encoder.blocks:
                tokens = block(tokens)
            if need_teacher:
                teacher = self._decode(self.image_encoder.neck(tokens.permute(0, 3, 1, 2)))
            for j, i in enumerate(missing):
                key = (prints[i], capacity)
                if key not in self._routes:
                    self._routes[key] = self._route(tokens[j], capacity)
                if need_teacher:
                    self._teachers[prints[i]] = teacher[j].cpu()
        weights = torch.tensor([self._routes[(p, capacity)] for p in prints], dtype=torch.float32, device=x.device)
        if not need_teacher:
            return weights, None
        return weights, torch.stack([self._teachers[p].to(x.device) for p in prints])

    def forward(self, images):
        images = self.input_normalizer(images)
        x = self._embed(images)
        weights, self.last_teacher = self.route(x, images)
        for block in self.image_encoder.blocks:
            x = block(x, weights)
        self.last_masks = self._decode(self.image_encoder.neck(x.permute(0, 3, 1, 2)), weights)
        return select_segmentation_output(self, self.last_masks)


def inject_sam_trip(model, prompt_tokens, decoder_prompt_tokens, experts, capacity_train, capacity_infer, seed,
                    teacher=True, tokens_per_expert=False):
    """冻结 SAMSegmenter 中 SAM 的三个组件，编码器每层与解码器各加 M 个专家；沿用模型输出模式，统一协议无任务头。

    unified: tokens_per_expert=True，两个长度均为每个专家/实际插入的长度。
    legacy: 两个长度是专家库的总长度，每个专家使用总长度/专家数个token。
    """
    if tokens_per_expert:
        if min(experts, prompt_tokens, decoder_prompt_tokens) < 1:
            raise ValueError('TRIP expert count and effective prompt lengths must be positive')
        return TRIPSegmenter(model, experts, prompt_tokens, decoder_prompt_tokens,
                             capacity_train, capacity_infer, seed, teacher)
    if experts < 1 or prompt_tokens % experts or decoder_prompt_tokens % experts:
        raise ValueError(f'prompt tokens ({prompt_tokens}, {decoder_prompt_tokens}) must split evenly '
                         f'over {experts} experts')
    return TRIPSegmenter(model, experts, prompt_tokens // experts, decoder_prompt_tokens // experts,
                         capacity_train, capacity_infer, seed, teacher)


def pop_trip_outputs(model):
    """取出并清空最近一次前向的学生掩码 logits (B, 4, 256, 256) 与教师掩码 logits（不需要教师时为 None）。"""
    masks, teacher = model.last_masks, model.last_teacher
    if masks is None:
        raise RuntimeError('no TRIP masks were recorded; run a forward pass first')
    model.last_masks = model.last_teacher = None
    return masks, teacher
