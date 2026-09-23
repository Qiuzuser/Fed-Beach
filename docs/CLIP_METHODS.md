# 当前CLIP方法清单

当前仅支持13种方法：FedAvg全参数基线，加四类微调范式各三种方法。统一清单定义在[util/clip_methods.py](../util/clip_methods.py)，训练注册、模型映射与结果汇总共用它。

| 微调范式 | Global | P | U |
|---|---|---|---|
| LoRA | FedLoRA (`fedavglora`) | FedSA-LoRA (`fedsalora`) | FedAvg + PEGO-CLIP† (`fedpego`) |
| Prompt | PromptFL (`promptfl`) | FedPGP (`fedpgp`) | TRIP-CLIP (`tripclip`) |
| Adapter | FedCLIP (`fedclip`) | FedMedCLIP (`fedmedclip`) | FedAvg + CLIP-Adapter† (`clipadapter`) |
| Selective | Selective Layer FT (`lastkblocks`) | FedSelect (`fedselect`) | FedAvg + CLIP-AST† (`clipast`) |

全参数基线为`fedavg`，更新图像编码器与文本编码器整模型。FEGO按所参考论文与仓库的正式名称写作PEGO；对应同一个`fedpego`实现，没有增加第14种方法。

†为自行实现的联邦适配组合。列名是本benchmark的方法分组，每种方法仍报告全部G/P/U/O；U列不意味着原论文都是原生联邦域泛化算法。CLIP-AST按已确认方案保留双塔原参数选择，是视觉单侧Selective范围的例外。

## 入口与设置

四个CLIP启动脚本均接受`GPU_IDS [all|方法名] [all|留出客户端编号]`；`all`按基线、LoRA、Prompt、Adapter、Selective的顺序运行上述13种方法。VLM入口与方法清单独立。

```bash
bash run_isic_benchmark.sh 0,1 all all
bash run_gdr_benchmark.sh 0 fedpego all
bash run_camelyon17_benchmark.sh 0 tripclip 2
bash run_covidxr_benchmark.sh 0 clipast all
```

方法原有优化器、学习率、结构参数和训练目标保持各自配置；本轮清理不重新调参。统一训练、选模与效率口径见[BENCHMARK_PROTOCOL.md](../BENCHMARK_PROTOCOL.md)，方法复现细节见对应文档：

- LoRA：[FedLoRA](CLIP_FedAvg_LoRA.md)、[FedSA-LoRA](CLIP_FedSA_LoRA.md)、[PEGO](CLIP_FedAvg_PEGO.md)。
- Prompt：[PromptFL](CLIP_PromptFL.md)、[TRIP](CLIP_TRIP.md)；FedPGP说明见实验协议。
- Adapter：[FedMedCLIP](CLIP_FedMedCLIP.md)；FedCLIP与CLIP-Adapter的配方见实验协议和算法源码。
- Selective：[Selective Layer FT](CLIP_Selective_Layer_FT.md)、[FedSelect](CLIP_FedSelect.md)、[CLIP-AST](CLIP_FedAvg_AST.md)。

## 退出的方法

旧CLIP Zero-shot、FFA-LoRA、FedOTP、FedAPT、FACMIC、FAA-CLIP、LP++、BitFit、Surgical FT、FedTPG，以及旧通用联邦入口已从活动代码移出。取消`extended`队列、`fedavglora_r16`和FedMedCLIP额外别名/消融入口。

保留算法的结构参数仍可通过Python入口显式覆盖，例如`fedavglora --lora_r 16`；额外实验使用独立输出目录，不自动加入主表。原始结果和权重不被删除，也不会自动转换成当前协议的结果。

文件快照、校验值和恢复说明见[清理归档](../archive/retired_clip_20260924/README.md)。
