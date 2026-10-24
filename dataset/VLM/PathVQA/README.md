# PathVQA

本目录下载自公开镜像 [flaviagiammarino/path-vqa](https://huggingface.co/datasets/flaviagiammarino/path-vqa)，
固定版本 `1685832883334b5bb5beaf4e4b333fdeecaa4ad9`。
作者旧 GitHub 仓库与 Google Drive 在本次下载时无法公开访问，因此没有将此镜像标为作者原始压缩包。

## 内容

- `source/data/*.parquet`：镜像原始文件，包含图像字节及问答。
- `source/README.md`：镜像数据卡，包含来源、版本差异及引用信息。
- `source/scripts/processing.py`：镜像维护者公开的数据处理脚本，仅存档，未执行。
- `images/<sha256>.jpg`：提取出的图像，保留原始 JPEG 字节和颜色模式。
- `annotations/{train,validation,test}.json`：问答，图像路径相对于本目录。
- `download_plan.results.json`：下载地址、固定版本、文件大小及校验值。
- `validation_report.json`、`image_inventory.csv`：提取和完整性检查结果。

原始划分问答数：train 19,654，validation 6,259，test 6,719，总计 32,632。
本次没有重新划分、修改问答或删除问答。问答引用相同图像字节时共用一个图像文件。
`qid` 是本地生成的行编号；`source_image_path` 保留镜像中的图像路径，不能当作作者原始图像 ID。

提取后按图像字节统计共 4,288 个独立文件。按划分分别为 2,599 / 832 / 858，
其中 train 与 validation 有 1 张字节完全相同的图像，因此逐划分数量之和为 4,289。
来源划分完整保留，正式实验若要求图像独立性，需要另行处理该重叠。

镜像维护者已经去除重复 image-question-answer 三元组，并对问答进行小写及空格规范化。
因此，这个版本的问答数不同于原论文的 32,799，也不同于作者更新包的 32,795。
不能混用这些版本的统计和划分。原始镜像文件完整保留，方便溯源。

复查和重新提取：

```bash
python tools/prepare_pathvqa.py
```

数据集论文：[PathVQA: 30000+ Questions for Medical Visual Question Answering](https://arxiv.org/abs/2003.10286)。

