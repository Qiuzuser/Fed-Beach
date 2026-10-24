# 本次指定的四个 VLM 数据集

日期：2026-10-21。按本次用户要求，仅选择 SLAKE-EN、VQA-RAD、VQA-Med 2019、PathVQA。
用户写的“VOA-Med 2019”按医学问答数据集 VQA-Med 2019 处理。

| 数据集 | 问答数 | 标注入口 | 图像入口 |
| --- | ---: | --- | --- |
| SLAKE-EN | 7,033 | `SLAKE/english/{train,validation,test}.json` | `SLAKE/imgs/` |
| VQA-RAD | 2,248 | `VQA-RAD/source/VQA_RAD Dataset Public.json` | `VQA-RAD/images/` |
| VQA-Med 2019 | 15,292 | `VQA-Med-2019/original/` 中的官方格式 TXT | `VQA-Med-2019/original/` 下各划分的图像目录 |
| PathVQA | 32,632 | `PathVQA/annotations/{train,validation,test}.json` | `PathVQA/images/` |

SLAKE-EN、VQA-RAD、VQA-Med 2019 已存在，本次重新检查图像哈希、解码及问答图像引用后复用。
SLAKE 的英文标注严格等于原始数据中 `q_lang=en` 的记录，保留英文原始划分。
完整双语原始包只用于来源留档；实验入口为 `SLAKE/english/`。

PathVQA 本次新增，使用固定版本的公开 Hugging Face 镜像。
该镜像已去除重复问答并规范化文本，不能把其 32,632 条问答写成原论文版本的 32,799 条。
详细来源和校验见 [PathVQA/README.md](PathVQA/README.md)。

本次保留各来源划分，未生成新的训练/验证/测试划分或联邦客户端划分。
历史文件中的 VQA-Med 2020 不属于本次选择集合；本次没有下载其他数据集。

四个数据集的本次复核结果：[requested_dataset_report.json](requested_dataset_report.json)。
