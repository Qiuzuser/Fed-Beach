# VLM 正式实验评分约定

主表使用 Overall normalized EM 报告 G/P/U/O，分表使用相同预测、相同 checkpoint
报告 Open-EM 与 Closed-EM，并列出各自问答数量。本文的综合能力 O 与 Overall 不是同一概念。
配置见 [evaluation_protocol.json](evaluation_protocol.json)。

单个数据集的 Overall 为正确问答数除以评价问答数，也是 Open/Closed 分数按题量的加权平均，
不能将两类固定各占50%，也不能将开放题 Recall 与封闭题 Accuracy 混成总准确率。
可见客户端和四个留出折分别等权汇总。选择 checkpoint 仅使用可见 validation 的
X=(G_val+P_val)/2；分项指标不另选最佳轮次。

SLAKE、VQA-RAD 沿用来源题型标签。PathVQA 与 VQA-Med 2019 的本地 OPEN/CLOSED
为 yes/no 与其他答案的派生标签；VQA-Med 2019 另外保留官方四类问题分类。

当前数据使用 `70_10_20_seed0_no_binary_conflicts_nonempty_v3`，共57,172条问答，
隔离已确认的16组、32条同图同问 yes/no 矛盾记录，另剔除空答案QA `SLAKE-EN:train:001622`。
该空标注在四个留一折及U中均排除；其余QA划分与顺序不变。
原始标注完整保留。已知图像、像素、MedPix 与病例标识的隔离检查通过，
不等于完整患者独立性或逐条医学标注正确性已获验证。

## 实现状态

本文件记录已同意的评分协议，尚未切换当前训练入口或运行正式实验。
当前 `main_vlm.py` 已按四数据集留一清单加载；现有评价函数的总体分数和子类型结果接入状态见 evaluation_protocol.json。
`util/vlm/training.py` 的数值规范化已修正：`1.5 cm` 与 `15 cm`、`-5` 与 `5`
不再错误匹配。评分版本 `normalized_em_numeric_preserving_v1` 已写入配置、结果文本及
断点，并进入实验指纹；18项CPU回归测试通过。
完整规则、论文依据和严格EM的适用边界见[数值评分说明](ANSWER_NORMALIZATION.md)。
四库加载器和Open/Closed分项报告仍待接入。

## 文献依据

- Hartsock 与 Rasool，Frontiers in Artificial Intelligence，2024：
  [Vision-language models for medical report generation and visual question answering: a review](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2024.1430984/full)，表3报告开放与封闭题分项。
- Bioengineering，2025：
  [Large Language Models in Medical Image Analysis: A Systematic Survey and Future Directions](https://pmc.ncbi.nlm.nih.gov/articles/PMC12383295/)，表2列出 Open、Closed、Overall。
- [LLaVA-Med](https://arxiv.org/html/2306.00890v1)：开放题采用 token Recall，封闭题采用 Accuracy。
  这些指标应与本项目的统一 EM 分开标识，不能直接互换。

本项目借鉴上述报告方式；“主表与分表分开排版、统一 EM 及 G/P/U/O 汇总”是本项目的评价约定。
