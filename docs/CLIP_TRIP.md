# TRIP-CLIP：实现、官方依据与 benchmark 适配

> 2026-10-24：保留的历史入口也已采用公共皮肤镜教师文本，删除了旧模板集成。下文官方60模板及其验证描述仅记录原发布代码与此前实现；现有代码与验证见[模板清理记录](audits/clip_text_templates_20261024/README.md)。

> 当前ISIC双骨干FP32版本见[统一Prompt框架](CLIP_UNIFIED_PROMPT.md)：4个专家×16token、统一持久AdamW和公共固定教师文本。本文件保留旧4×4预算及原发布代码的配方依据。

2026-09-24。算法名 `tripclip`，模型名 `biomedclip_trip`。实现的是 CLIP 分类版本；用户参考图中的 LLaVA 教师改造没有用于这里的分类损失。

## 训练位置与参数预算

完整 BiomedCLIP 的图像编码器、文本编码器、投影和 logit scale 冻结，并保持 eval 模式。唯一可训练参数是 `ctx[M,L,768]`，对应 M 个文本 Prompt 专家，每个 L 个 Context token。输入形式为 `[CLS] [图像对应的混合Context] 类名 . [SEP]`。

按参考图“控制总 Prompt 参数量”的示例，默认 M=4、L=4，与当前 PromptFL 的 L=16 一致：均为 12,288 个可训练参数，即 0.012288M，占完整 BiomedCLIP 的约 0.00627%。这是一项明确的参数预算适配，不是原论文主实验参数。

官方 `train.sh` 使用 M=8、L=32；本实现支持同一组合，参数量为 196,608。参考图中的“4×8”是以单 Prompt 长度32为前提的举例，本项目单 Prompt 当前长度为16。

专家是独立参数区域；仅有专家数量与token长度相乘相同，并不意味着计算量相同。TRIP需要为每张图编码其特定的类别文本。

## 官方依据

- [论文](/data/zlh/thesis/CLIP/TRIP.pdf)，§IV、式(3)–(13)、Algorithm 1；[官方仓库](https://github.com/GongShuai8210/TRIP)，本地 commit `7ddd1e5f0a720490f39f6d98f0ebbd2628d1b0bc`。
- [训练脚本](/data/zlh/code/CLIP/TRIP/train.sh)：8专家×32tokens，AdamW、lr=5e-4、wd=0.01、eps=1e-7、gamma=0.8、训练/推理容量系数1/2。
- [实际训练入口](/data/zlh/code/CLIP/TRIP/methods/FedMoeP_NR_cos.py)：betas=(0.9,0.98)；每个通信轮重新创建AdamW；lr=初始lr×gamma^round（round从0开始）；同一轮的多个local epoch共用优化器。虽然入口有warmup参数，实际`schedulers`均为0，warmup并未执行。
- [模型与损失](/data/zlh/code/CLIP/TRIP/nets/coop2_NR_data.py)：Context标准差0.02初始化，固定正交路由键，先混合专家Context、再编码类别文本；教师温度T=1，`alpha=1`。
- [路由生成](/data/zlh/code/CLIP/TRIP/utils/generate_weights_multi.py)：逐图容量约束聚类，最多100次迭代，eta=1e-4，tol=1e-4，空簇用最远点重置。使用余弦距离的Hungarian一对一匹配。
- [官方视觉输出](/data/zlh/code/CLIP/TRIP/vanilla_clip/model.py:223)：路由token位于最后一个视觉Transformer之后、最终LayerNorm/投影之前，包含CLS；ViT-B/16共197个token。
- [教师生成](/data/zlh/code/CLIP/TRIP/methods/generate_text_fixed_embeddimgs.py:220)：采用[60个模板](/data/zlh/code/CLIP/TRIP/nets/imagenet_templates.py)，先平均各模板的原始文本特征，再归一化。不是仅用单个“a photo of a”模板。

论文§V.C写lr=4e-4、损失系数0.8，而发布脚本实际为lr=5e-4、损失系数1。此处按用户要求采用代码实际生效值；lr衰减系数gamma=0.8不应误当成损失系数。

## 路由与损失

对一张图的197个冻结视觉token，先执行容量约束聚类，再将簇质心与共享固定键匹配。容量按官方代码取`floor(N/M)*capacity`后转换为整数，余数加给前面的簇。满额时只保留偏好该簇且成本最低的token，溢出token丢弃，不转派到第二选择。

Hungarian算法将M个簇一对一匹配到M个键。专家权重为该专家接收的token数除以保留下来的token总数；权重非负、和为1。

`P(x) = sum_m weight_m(x) * ctx_m`。先合成Context，再送入冻结文本编码器；没有把各专家的分类logits混合来替代这一过程。

训练目标为：

```text
teacher_prob = softmax(frozen_clip_logits)
anchor = -mean(sum(teacher_prob * log_softmax(prompt_logits)))
loss = cross_entropy(prompt_logits, labels) + trip_anchor * anchor
```

这是官方的软目标交叉熵，等于KL(teacher || student)加教师熵；梯度与该方向的KL一致，记录的loss数值保留教师熵。不是参考图中针对LLaVA讨论的反向KL。

固定键注册为buffer，用实验seed生成一次并在服务器/客户端间共享。Context之外没有可训练路由器、视觉Prompt或分类头。键和教师特征不会收到梯度，也不加入每轮专家聚合。

## 明确的实现适配

1. 基础模型为BiomedCLIP，文本隐藏维度768、PubMedBERT的CLS池化。随机Prompt初始化及整个冻结双塔符合本项目统一位置约束。
2. 预算为200轮上限、1 local epoch、batch32、非量化BF16。lr仍逐轮乘0.8，没有把官方15轮的日程拉伸到200轮；较后轮次学习率会很小。改变gamma属于新的超参数配置并改变checkpoint指纹。
3. 图像路由在线计算并保留有限CPU缓存，代替官方依赖特定数据集的预生成权重文件。使用本地图像token、固定键及固定局部RNG，不读取其他图像、标签或客户端统计。每图聚类随机初始化独立于数据顺序与评估频率；聚类及匹配用CPU FP32提高稳定性。TRIP训练进程默认将CPU PyTorch线程数限制到最多4，避免主机默认的大线程池拖慢小矩阵聚类，可用`--trip_cpu_threads`调整；实际线程数写入运行配置。
4. 所有划分均使用官方CLIP的Resize(224,bicubic)、CenterCrop(224)、ToTensor、CLIP normalization。不额外施加随机旋转/颜色增强，以保持冻结路由的可重复性；划分和标签不改变。
5. 发布快照用多个`nn.Parameter(ctx_vectors)`包装同一张量，导致专家共享底层存储。本实现采用独立专家参数区域，避免训练一个专家时覆盖其他专家。发布快照的部分视觉类还存在forward接口不一致；这里使用BiomedCLIP自身完整视觉路径，并验证全局图像特征与原生视觉前向一致。
6. 官方脚本额外维护Beta/EMA历史平均模型，其中默认Beta参数0.2；它与用于下一轮训练广播的原始FedAvg模型不同。本benchmark的G/P/U使用实际聚合并下发的原始全局专家，即论文Algorithm 1返回的模型，没有使用历史平均模型代替它，也没有据目标域结果选分支。不得将本实现称为官方脚本BMA结果的逐项复现。
7. 文本编码按chunk做activation checkpointing，并去掉被attention mask完全屏蔽的右侧padding，以降低逐图文本编码的显存占用。保留所有有效token及原位置；不改变有效batch大小。

## 联邦、评估和记录

每轮仅按可见客户端训练样本数，逐个对应专家做FedAvg；留出客户端不参与样本分母、参数求和或广播。静态键必须一致，防止专家身份被错配。各客户端类别Prompt及教师文本缓冲不参与聚合。

COVIDXR会按客户端类别及其顺序重建Prompt和教师特征，评估完服务器后恢复原类别。G用聚合全局模型，P用广播后的客户端模型，U只在留出图像上进行逐图路由与分类。TRIP没有客户端私有训练参数，在相同测试集和类别空间下G与P应相同；图像相关路由本身不等于保留私有参数。

沿用BACC、验证集X=(G_val+P_val)/2严格最大选模、独立min_delta早停，评估每5轮、patience8、最少50轮。测试U和O不参与选模。四个入口开启完整参数/数据划分/源代码快照、分项loss、评估记录及曲线，每10轮保存latest，验证严格创新高保存best。

Params分子只计专家，分母为完整BiomedCLIP。默认每客户端每轮上传49,152字节、下发49,152字节，共96 KiB（FP32参数传输）；BF16指计算精度。固定键一次初始化为每客户端12,288字节，与基础模型初始化分发一样，不在现有每轮训练通信统计内。没有把CPU路由缓存计入GPU显存；训练阶段峰值测量包含当次路由、文本编码和反向，不包含初始化阶段教师模板预计算。

checkpoint包含模型/专家/固定键、每客户端优化器、轮次和样本权重；配置指纹包含路由、教师、精度相关实现版本和超参数。缓存无需保存，可从固定模型及图像重建。

## 使用

默认与当前PromptFL匹配参数预算，运行ISIC全部留一折：

```bash
bash tools/clip/run_isic_legacy_benchmark.sh 0 tripclip all
```

官方脚本的专家数量和Context长度，使用独立输出目录区分配置：

```bash
TRIP_EXPERTS=8 TRIP_N_CTX=32 CLIP_SAVE_DIR=./CLIP_new/ISIC/TRIP_8x32 \
  bash tools/clip/run_isic_legacy_benchmark.sh 0 tripclip all
```

其他三个CLIP脚本用法相同；`all`的13种方法中包含TRIP。直接训练入口为`python main_leave_one_out.py --alg tripclip`，也可显式设置`--trip_experts`和`--n_ctx`。

## 验证范围

`tests/test_clip_trip.py`覆盖容量限制、固定键与Hungarian匹配、逐图路由独立性、梯度范围、专家存储独立性、损失方向、类别切换、通信计数、AdamW轮次重建及精确断点恢复。

另直接加载给定官方源码的函数，6组不同seed/容量的聚类输出和路由权重核对一致，60个教师模板完全相同。真实缓存BiomedCLIP在CPU FP32与RTX A5000 BF16下均通过前向/反向/单次更新检查，只有12,288个Context参数训练，固定键不变，类别由2切换为3正常，重复评估一致。这些是合成输入功能验证，不是数据集实验性能；本次未启动正式200轮实验。
