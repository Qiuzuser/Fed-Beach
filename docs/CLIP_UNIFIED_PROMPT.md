# CLIP双骨干Prompt统一框架

`main_clip.py`现支持PromptFL、FedPGP、TRIP-CLIP，分别接入BiomedCLIP与OpenAI CLIP ViT-B/16。
使用`run_biomedclip_benchmark.sh`或`run_openai_clip_benchmark.sh`的`prompt`选项运行；总体数据/预处理/精度/验证协议与
[已接入的全参和LoRA](CLIP_UNIFIED_LORA.md)共用，结果按骨干和方法分目录。

## Prompt特定配置

| 项目 | 统一设置 |
|---|---|
| 可训练范围 | 仅新增文本Context、私有分解因子或提示专家；不新增分类头，全部原始双塔参数和logit_scale冻结 |
| 提示位置与长度 | 输入端浅层、类别无关Context；起始token之后、完整类别名称之前；有效长度16 |
| 原生维度 | BiomedCLIP：16×768，文本长度256；OpenAI CLIP：16×512，文本长度77 |
| 文本路径 | 插入提示后保留原生位置/类型嵌入、attention mask、池化和投影；位置编码只执行一次，类别词和结束token不截断 |
| 初始化 | Normal(0,.02)；PromptFL Context与FedPGP的σ配对初始化，U/V也采用Normal(0,.02)；TRIP各专家独立参数区域；客户端复制同一初始化 |
| 随机层与梯度 | Prompt dropout=0，冻结骨干始终eval；图像塔无梯度，文本塔保留到提示的梯度通路 |
| 文本特征 | 可学习提示文本每次重新编码；仅冻结参考文本特征允许缓存；TRIP为每幅图像重新合成Context |
| 本地优化器 | AdamW，参考lr=1e-4，betas=(.9,.999)，eps=1e-8，weight_decay=0；所有可训练参数同学习率 |
| 状态与日程 | 每客户端独立、跨轮保留一二阶矩与step；首次本地完整epoch使用lr=1e-5，此后按累计本地优化步余弦衰减至0，周期为剩余最大预算，不跨轮重启；无梯度裁剪 |
| 共同训练条件 | FP32、AMP/TF32关闭；batch32、1本地epoch、最多200轮；训练增强与其他范式一致，不由Prompt方法替换数据变换 |
| 选模和早停 | PromptFL/TRIP选G_val，FedPGP选P_val；每轮验证、最少50轮、patience40、min_delta=.001仅控制停止计数；任何严格新高立即保存 |
| 调参 | 每个骨干×方法×折搜索lr=1e-4、3e-5、3e-4；其余配置一致，只用可见validation，胜出配置最终测试一次 |
| 恢复 | 共享提示、各客户端私有因子、AdamW状态及步数、固定路由键、冻结参考特征、数据/RNG和最佳/停止状态完整恢复 |

CLIP原生文本序列分别为`[CLS] Context class_name . [SEP] [PAD]...`和
`[SOT] Context class_name . [EOT] [PAD]...`。两者使用各自预训练词嵌入；
本实现仅临时替换原生词嵌入模块的输出，不另行重写文本Transformer、BERT池化或CLIP的EOT池化。

## 三种方法

| 方法 | 参数与聚合 | 训练目标 | G/P/U模型 |
|---|---|---|---|
| PromptFL | 一组16-token Context；保留官方可见客户端等权聚合例外 | 公共八类CE | 聚合后共享提示，P=G |
| FedPGP | Tᵢ=σ+UᵢVᵢ，rank4；σ按训练图像数加权，U/V不上传、不聚合 | CE_personal＋μLcontrast，μ=1、τ=.5 | P：广播后的σ＋本地U/V；G/U：仅σ，不读或平均任何客户端U/V |
| TRIP-CLIP | 4个专家×16token；按路由权重先混合成16token，再编码文本；各专家按训练图像数对应聚合 | CE＋α×软目标CE，α=1、T=1；另记KL(教师∥学生) | 当前聚合专家＋固定逐图路由，P=G |

FedPGP的对比目标为`CE([cos(h0,hG),cos(hG,hP)]/τ, target=0)`，对8类取均值。
参考h0停止梯度；共享hG与个性化hP都对各自提示反传，分类CE只监督个性化分支。
该目标比较同一类别的提示分支，不建立batch内图文负样本、跨客户端负样本或历史队列。

FedPGP参考分支与TRIP教师统一使用对应冻结骨干和公共固定文本
`This is a dermoscopic image of {class_name}.`。
TRIP软目标CE与KL(教师∥学生)只差停止梯度的教师熵；日志分别保存`debias_ce`和`debias_kl`。

TRIP使用冻结视觉末块、最终归一化/投影之前的197个token（含CLS）做逐图容量约束聚类，
经Hungarian一对一匹配到固定正交键，由保留token数占比确定专家权重。
训练/推理容量系数1/2，最多100次迭代，eta=tol=1e-4；不根据同batch其他图像或客户端统计调整路由。
路由键与专家编号一起保存，恢复时检查一致。当前全局模型不额外采用历史模型平均。

TRIP每图需编码8组类别文本。实现以8条文本为一块并进行activation checkpointing，
保留全长77/256的原生序列；一次分类loss仍使用全部32张图像，不改变有效前向batch。

## 参数与成本

| 方法 | BiomedCLIP共享 | BiomedCLIP私有/客户端 | OpenAI CLIP共享 | OpenAI CLIP私有/客户端 |
|---|---:|---:|---:|---:|
| PromptFL | 12,288 | 0 | 8,192 | 0 |
| FedPGP | 12,288 | 3,136 | 8,192 | 2,112 |
| TRIP | 49,152 | 0 | 32,768 | 0 |

FedPGP每客户端总训练参数为15,424/10,304；两个模型的TRIP路由键均为4×768的冻结辅助状态。
统一有效提示长度，不宣称三种方法等参数量。结果包含共享/私有/总训练参数及训练到最佳和停止时的成本。
TRIP另以 `prompt_experts`、`expert_trainable_parameters`、`expert_parameters_per_expert` 显式记录专家数量、总量和每专家参数量；专家参数已经包含在共享及总训练参数中，不重复累加。
常规训练通信只计共享提示；FedPGP的G/U不需要临时上传U/V，额外评估模型参数通信为0。
冻结权重和静态键的一次性初始化分发不计入每轮参数通信；路由、教师及文本反向均包含在实际训练耗时/显存中。
结果中的`fixed_auxiliary_state`另列固定路由键、缓存参考特征的形状、dtype、元素数和字节数，
不计入可训练Params。TRIP的4×768路由键为12,288字节，8×512冻结参考特征为16,384字节。
派生的类别token/embedding缓存不重复计为checkpoint辅助参数，其显存保留在实测峰值中。

## 论文机制与统一适配

- [PromptFL官方仓库](https://github.com/PEILab-Federated-Learning/PromptFL)：16-token浅层Context、类名在后、正态初始化；
  固定commit `da401e7896d2df5e4a794a58f37d108c5d05237b`的
  [average_weights](https://github.com/PEILab-Federated-Learning/PromptFL/blob/da401e7896d2df5e4a794a58f37d108c5d05237b/utils.py#L76)
  为等权聚合，按总体设置中“保留方法特殊聚合”的规则沿用。
- [FedPGP官方仓库](https://github.com/TianyuCuiOvO/FedPGP)：共享σ、私有U/V及双分支对比。
  本地参考为`archive/reference/SAM/code/Prompt/FedPGP/trainers/fedpgp.py`，它保留原CLIP方法源码。
- [TRIP官方仓库](https://github.com/GongShuai8210/TRIP)：文本专家、固定键、容量约束聚类、Hungarian匹配和去偏目标。
  本地参考为`archive/reference/SAM/code/Prompt/TRIP/`；共用已核查的`network/common/trip_routing.py`。

本统一版本采用此前确定的AdamW、持久状态、16有效token、4个专家、公共医学类别模板与公共图像增强。
这些是统一实验的适配配置：不沿用旧PromptFL/FedPGP的SGD，或旧TRIP每轮重建AdamW/指数衰减；
不使用旧TRIP的4×4预算或60个ImageNet教师模板；不把本版本描述为原论文所有超参数的逐项复现。
旧入口和文档保留历史配方，新结果不与旧BF16实验直接合并。

## 运行与验证

使用已有`.venv-clip-unified`和已校验双骨干本地权重：

```bash
source tools/clip/activate_clip_unified_env.sh
# 两入口各18个折实验/54次LR试验，合计36/108；不启动训练
CLIP_PLAN_ONLY=1 bash run_biomedclip_benchmark.sh 0,1 prompt all
CLIP_PLAN_ONLY=1 bash run_openai_clip_benchmark.sh 2,3 prompt all
# 单折训练与完整LR搜索
python main_clip.py --backbone biomedclip --alg fedpgp --unseen 0 --search --resume
# 正式批量运行时移除CLIP_PLAN_ONLY
python tools/clip/summarize_clip_unified.py --root result/CLIP
```

结果目录：`result/CLIP/{biomedclip,openai_clip}/{promptfl,fedpgp,tripclip}/unseenN_seed0/`。
保存三档验证历史、胜出配置的完整最佳状态和G/P/U/O；测试集/U不进入轮次与LR选择。

验证覆盖两种真实骨干×三方法的三轮小样本联邦训练、实际batch32合成图像前反向、
原生文本路径一致性、梯度冻结范围、私有/共享参数、逐图路由、完整恢复及三档选型。
小样本分数和合成batch显存仅用于正确性检查，不能当作正式六折实验结果。
本次未提交正式训练；当前设置与成本核查见[统一要求复核](audits/clip_prompt_adapter_requirements_20261023.json)，
真实模型训练证据见[验证记录](audits/clip_unified_prompt_validation_20261023.json)。
