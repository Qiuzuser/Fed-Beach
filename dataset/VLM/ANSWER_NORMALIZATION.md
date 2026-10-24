# 保留数值信息的 VLM Exact Match

评分版本：`normalized_em_numeric_preserving_v1`。
实现：`util/vlm/training.py::_normalize` 与 `exact_match`；实际生成评价 `eval_vlm` 调用该函数。

## 文献依据与本项目扩展

1. [VQA: Visual Question Answering，ICCV 2015](https://arxiv.org/abs/1505.00468)
   对应的[官方评估说明](https://visualqa.org/evaluation.html)明确要求保留小数点，
   并对预测和参考答案执行一致预处理。官方规则也保留冒号和撇号以避免语义改变。
2. [医学 VLM 综述，Frontiers in Artificial Intelligence，2024](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2024.1430984/full)
   §4.2.2 讨论 Exact Match，同时指出文本匹配无法完整反映医学语义正确性。

小数点保护有直接的官方规范依据。进一步保留正负号、比较符、百分号、范围、
分数和单位分隔符，是本项目为了避免信息丢失采取的保守扩展，不能写成这些规则
全部来自原 VQA 论文，也不声称这是官方 VQA 多标注者评分或 LLaVA-Med 的 Recall。

## 固定规则

- 预测和参考答案执行同一规则；沿用小写、首尾空白清理及连续空白合并。
- 小数点后为数字时保留，涵盖 `1.5` 和 `.5`；其他句号替换为空格。
- 数字之间的逗号保留，不猜测千分位或小数分隔符；其他逗号替换为空格。
- 双引号、感叹号、问号、分号和普通括号替换为空格，避免把两段文字拼接起来。
- 保留其他符号，包括 `+ - < > = % / : ^ *`、撇号和医学缩写中的符号。
- 只对明确的排版等价字符做映射：Unicode负号为 `-`，`≤/≥` 为 `<=/>=`，弯单引号为直撇号。
- 空答案或清理后为空的答案不得分。
- 不进行数值舍入、近似容差、单位换算、医学同义词归并或否定词删除。

| 预测／参考 | 判断 |
|---|---|
| `1.5 cm`／`15 cm` | 不匹配 |
| `-5`／`5` | 不匹配 |
| `<5`／`5` | 不匹配 |
| `5%`／`5` | 不匹配 |
| `1/2`／`12` | 不匹配 |
| `ER+`／`ER-` | 不匹配 |
| `YES.`／`yes` | 匹配 |
| `−5`／`-5` | 匹配 |

这是严格文本 EM，不是数学或医学等价判定。例如 `1.5 cm` 与 `15 mm`、`1.50` 与
`1.5` 仍不匹配；保留原有大小写不敏感规则，不将其解释为大小写敏感单位的语义解析。
因此应与开放／封闭分项及必要的误差分析一起解释。

## 兼容性与验证

评分版本写入实验配置、结果文本和 checkpoint，并进入实验指纹。
采用旧评分规则的断点不能直接继承原最佳分数及早停状态继续训练；历史分数如需
使用新规则，应根据原预测或重新生成的答案重新计算。

CPU 回归命令：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
python -m unittest tests.test_vlm_answer_normalization tests.test_vlm_metrics tests.test_vlm_checkpoints -q
```

验证结果：18项测试通过，覆盖语义不同的数值、排版差异、实际 `eval_vlm` 路径和断点指纹。
另检查当前四库中5种不同的含小数答案：删除数值小数点后全部被拒绝匹配。
未运行模型训练；数据标注和划分未改变。
