> 本文保留legacy实现与来源说明；当前双骨干v2配置、优化器和选模规则以[统一框架](VLM_UNIFIED_PROMPT.md)为准。

# TRIP-LLaVA†：冻结基座上的输入 Prompt 专家

入口 `trip_vlm`。核查前项目只有 `tripclip`（CLIP 分类版），没有 VLM TRIP；本次新增生成式 VQA 适配。† 表示原论文并未提出这一 LLaVA 组合，尤其下述生成式教师、KL 方向和参数预算属于本项目设计。

## 训练位置与参数预算

CLIP Vision Encoder、完整 multimodal projector、Mistral 的 embedding、attention/FFN、norm、lm_head 全部冻结。仅训练 `trip_prompt.experts[M,L,D]`，默认 `(4,4,4096)`，独立 Normal(std=0.02) 初始化。没有可训练路由、LoRA、KV prefix、视觉 Prompt 或私有分类器。

`--n_prompt` 在此方法中表示**所有专家合计的 token 参数预算**；每个专家 `L=n_prompt/M`，必须整除。当前 PromptFL 的 `n_prompt=16`，因此默认 TRIP 使用 `4×4`，两者均为65,536个参数（0.065536M）。图片中的 `4×8` 对应 PromptFL 长度32，可用 `--n_prompt 32 --trip_experts 4` 设置。官方 `train.sh` 是8专家×32tokens，对应此入口 `--n_prompt 256 --trip_experts 8`。不能将默认4×4说成官方主实验超参数。

每幅图先计算固定路由权重，再在输入 embedding 层合成：

```text
P(x) = sum_m pi_m(x) * E_m
指令前缀 → Image Tokens → P(x)（L个tokens）→ 问题/Assistant → 回答
```

合成的是 Prompt embeddings，不是模型输出概率。混合后序列长度为L，未将M套Prompt全部拼接；相同可训练参数量不代表相同序列长度或计算量。

## 官方依据与优化器

论文：`/data/zlh/thesis/CLIP/TRIP.pdf`，*Token-Level Prompt Mixture with Parameter-Free Routing for Federated Domain Generalization*，§IV、式(3)–(13)、Algorithm 1。

源码：`/data/zlh/code/CLIP/TRIP`，commit `7ddd1e5f0a720490f39f6d98f0ebbd2628d1b0bc`。

| 设置 | 本实现与源代码依据 |
|---|---|
| 优化器 | `train.sh` 的 AdamW |
| 初始学习率 | 5e-4 |
| betas / epsilon / weight decay | (0.9,0.98) / 1e-7 / 0.01 |
| 生命周期 | 每客户端每通信轮重新创建；不继承上一轮或其他客户端的动量 |
| 日程 | `lr(r)=5e-4×0.8^r`，r从0开始 |
| warmup / 梯度裁剪 | 无 / 无；只检查梯度有限性 |
| Anchor系数 / 温度 | 官方入口alpha=1 / T=1 |
| 训练/推理容量系数 | 1 / 2 |
| 聚类 | 最多100次，eta=1e-4，tol=1e-4，空簇以最远点重置 |
| 项目训练预算 | 最多200通信轮、每轮1本地epoch、batch16 |

`methods/FedMoeP_NR_cos.py` 在通信轮循环内部创建AdamW，并设置 `args.lr * args.gamma ** total_epochs`。虽然命令行有warmup参数，实际`schedulers`全为0，没有执行warmup。第二轮LR为4e-4；第51轮约7.14e-9；没有擅自把官方15轮的日程拉伸到200轮，后期更新可能极小。改变gamma是新的实验配置，会改变checkpoint指纹。

论文§V.C写lr=4e-4、KL系数0.8，而脚本/入口实际为5e-4、1；本次按用户要求采用代码实际配置，gamma=0.8是学习率衰减系数。

## 无训练参数的路由

复用LLaVA已经执行的冻结CLIP前向：读取最后一个视觉Transformer输出（包含CLS与patch tokens、最终pool norm和投影之前），不额外创建视觉模型。LLaVA原本送入projector的倒数第二层patch选择仍由其原生接口执行，两者不混用。

1. 每幅图单独容量约束聚类。容量按官方代码 `int(floor(N/M)*capacity)` 再分配余数；只保留每个首选簇成本最低的tokens，溢出tokens丢弃，不强行改派。
2. 用簇质心与固定正交keys构造余弦成本，执行Hungarian一对一匹配（原文OT的具体实现）。
3. 权重为分配到该专家的token数除以所有保留tokens总数；非负且和为1。

keys是FP32 buffer，从实验seed生成，在服务器/所有副本间一致，始终无梯度、不参与每轮平均。每图聚类使用固定局部RNG，独立于训练顺序及评估频率；不使用标签、问题、答案或目标域统计。推理未见图像时，仅计算该图自身的路由，没有目标域训练、全局聚类拟合或test-time优化。

沿用LLaVA的固定图像处理器；容量1用于训练，容量2用于验证/测试/生成。计算在CPU FP32完成，有容量上限的路由权重缓存可重建。CPU线程上限默认4，避免大线程池拖慢小规模聚类。

原源码多个`nn.Parameter(ctx_vectors)`引用同一底层张量，专家会相互覆盖；本实现使用一个独立存储的专家bank，保留各专家独立参数。图中的“肺部/胸壁/病灶/背景”仅是示意，算法没有这些解剖标签，不能保证每个簇具有指定医学语义。

## LLaVA 教师与 KL 方向

用户图片明确指定：

```text
L = CE(answer) + lambda * KL(p_prompt || p_base)
p_prompt(y_t | image, question, y_<t)
p_base(y_t | image, question, y_<t)  # 完全不插入soft prompt的冻结基座
```

本实现采用此方向，**与官方CLIP代码不同**：官方 `nets/coop2_NR_data.py` 用教师软目标交叉熵，对应 `KL(base || prompt)` 加教师熵；论文式(11)也是base到prompt方向。反向KL及生成式词表分布都是明确的†适配，不应宣称原损失未改动。

教师与学生复用同一套冻结基座，教师前向`no_grad`；不另加载一份7B模型。两者使用相同图像、问题及teacher-forcing回答前缀，只对真实回答（含原数据编码的结束token）计算CE和KL。图像、指令、问题、Prompt及padding均不计入损失。预测位置取回答token的前一个位置，教师和学生按监督mask对齐，避免Prompt插入导致错位。当前及未来答案无法经过因果attention泄漏到当前预测；使用历史答案 `y_<t` 是明确的teacher forcing设计。

KL的梯度只通过学生传回专家。词表logits仅在回答预测位置计算，并默认每128个回答token分块重计算反向，避免同时保存图像长序列上两份完整词表概率；这不截断词表、不抽样token、不改变loss。单元/真实小模型测试与全词表参考比较了数值和梯度。

基座非量化BF16，Prompt参数、AdamW主状态为FP32，Prompt可微转换为BF16进入LLM。冻结层保持eval；仅Mistral外层开启激活checkpoint调度，内部Dropout关闭。生成仅首步路由并插入Prompt，随后使用KV cache。

## 联邦、评估与恢复

每轮各可见SLAKE客户端完成一个完整epoch，服务器按训练问答数 `n_i/sum(n_j)` 对同编号专家逐元素聚合、广播。所有专家都是共享参数，没有私有专家。G/P/U均使用本轮实际聚合广播的专家bank和同一推理路由规则；在相同数据上G与P应一致。VQA-RAD只用于U评估，不参与训练、调参或验证选模。

官方脚本额外维护Beta/EMA历史平均模型，并使用它验证；本项目遵循论文Algorithm 1返回的原始FedAvg模型和既定“广播后P”口径，**不采用额外历史平均分支**。不能把这里的结果说成官方脚本BMA结果的原样复现。

normalized EM-ACC、SLAKE中英文、固定VQA-RAD泛化集、O=(G+P+U)/3、验证X严格最大选模及独立min_delta早停等协议保留。评估每5轮，patience8，最少50轮，上限200轮。

checkpoint保存专家、固定keys、已完成轮次/各客户端轮次、优化器记录、RNG、效率与选模状态。每轮AdamW重建，因此历史动量仅作记录，续训下一轮仍按官方规则创建空状态。best和resume均恢复keys；缺失、不合法keys或不兼容超参数均拒绝加载。共享路由函数已与CLIP版统一，CLIP的训练目标保持原来的教师软目标CE。

默认权重前缀 `trip_vlm_m4_n4_seed0`；分项`_loss_components.csv`记录任务CE、反向KL、加权正则、总loss及当前LR。沿用现有总loss曲线、metrics、结果文本；终端/结果/checkpoint记录完整TRIP配置。

## 效率与运行

默认65,536个训练参数，传输FP32专家bank：每客户端每轮上传256KiB、下发256KiB，合计512KiB。训练通信不包含静态keys的一次初始化分发（实际vision维度1024时为16KiB/客户端）、冻结基座初始化、验证/生成消息或checkpoint写盘。keys不计入可训练Params；CPU路由缓存不计入显存。Memory为客户端训练阶段最大PyTorch peak allocated，包含该阶段的教师前向与学生反向；不等于nvidia-smi全部显存占用。

```bash
# 当前原生统一配方；仅打印计划。完整用法见VLM_LAUNCHERS.md
bash run_llava_med_benchmark.sh 0 trip_vlm all --plan_only
```

上述32-token设置属于历史参考。当前`main_vlm.py --alg trip_vlm`使用统一框架规定的每样本16个有效提示token，参数与运行方式见[VLM统一Prompt](VLM_UNIFIED_PROMPT.md)。

本次只执行功能与回归测试，未运行完整7B数据集训练、未报告或保证泛化提升。测试位于 `tests/test_vlm_trip.py` 与 `tests/test_vlm_trip_integration.py`，覆盖官方聚类函数对照、固定路由、预算/专家独立性、反向KL及梯度、逐专家聚合、每轮AdamW重置、恢复、真实LLaVA FP32/BF16冻结范围、答案位置对齐和缓存生成一致性。
