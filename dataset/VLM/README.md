# 当前VLM医学问答数据

仅采用SLAKE-EN、VQA-RAD、VQA-Med 2019和PathVQA；固定图像/已知病例分组的7:1:2划分。

| 数据集 | 图像 | QA | 训练QA | 验证QA | 测试QA |
|---|---:|---:|---:|---:|---:|
| SLAKE-EN | 642 | 7,033 | 4,923 | 704 | 1,406 |
| VQA-RAD | 314 | 2,248 | 1,572 | 225 | 451 |
| VQA-Med 2019 | 4,200 | 15,292 | 10,705 | 1,529 | 3,058 |
| PathVQA | 4,288 | 32,600 | 22,815 | 3,261 | 6,524 |
| 合计 | 9,444 | 57,173 | 40,015 | 5,719 | 11,439 |

唯一活动实验划分：`splits/70_10_20_seed0_minimal_no_binary_conflicts/`。
该目录现已独立保存全部12份train/validation/test清单、4份留一清单及必要的排除审计，
不再引用其他划分目录。问答内容、成员归属和对应图像未因目录清理发生变化。

按数据集留一：0=SLAKE-EN，1=VQA-RAD，2=VQA-Med-2019，3=PathVQA。
每折三个可见数据集作为训练客户端，留出数据集的全部train/validation/test仅用于U。
保留原有跨库排除规则：留出VQA-RAD时源VQA-Med-2019排除156条；留出VQA-Med-2019时源VQA-RAD排除314条。
这些排除只作用于相应外层折，不改变上表的完整数据统计。
PathVQA原始镜像32,632条中有32条同图同问yes/no矛盾记录被隔离，原记录和原因保存在当前清单audit/。

原始资料位置：

- SLAKE英文标注：`SLAKE/english/`；图片：`SLAKE/imgs/`；双语来源仅供溯源：`SLAKE/source/`。
- VQA-RAD原始问答：`VQA-RAD/source/VQA_RAD Dataset Public.json`；图片：`VQA-RAD/images/`。
- VQA-Med 2019：`VQA-Med-2019/original/`，原始下载资料在其`source/`。
- PathVQA：`PathVQA/annotations/`和`PathVQA/images/`，镜像来源保留在其`source/`。
- 下载和校验来源记录：`source_metadata/`；原始许可证及说明保留在对应数据源目录。

```bash
# 当前原生统一配方；仅打印计划。完整用法见VLM_LAUNCHERS.md
bash run_llava_med_benchmark.sh 0 fedavglora_vlm all --plan_only
```

原始问答的重复采样权重保留；没有因开放式多答案而删除整组。
图像数是问答引用图像数，VQA-RAD来源额外提供的一张未引用图仍属于来源资料。
当前清单不声明未有来源证明的患者独立性。
