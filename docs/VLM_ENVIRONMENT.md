# VLM 环境与模型（H20，2026-09-25）

当前机器已有专用环境及完整模型。检查时发现 PyTorch 2.2.2 / CUDA 12.1
在 H20 的单 token FP16/BF16 线性运算中触发 `SIGFPE`，已升级并验证以下组合：

| 组件 | 路径或版本 |
| --- | --- |
| Conda 环境 | `/root/autodl-tmp/envs/vlm` |
| Python | 3.10.21 |
| PyTorch / torchvision | 2.5.1+cu124 / 0.20.1+cu124 |
| CUDA 运行时 | 12.4（PyTorch pip 配套库） |
| Transformers / Accelerate / PEFT | 4.36.2 / 0.21.0 / 0.4.0 |
| LLaVA-Med 源码 | `/root/autodl-tmp/tools/LLaVA-Med` |
| LLaVA-Med 权重 | `/root/autodl-tmp/models/llava-med-v1.5-mistral-7b`（约 15 GB） |
| CLIP 权重 | `/root/autodl-tmp/models/clip-vit-large-patch14-336`（约 1.6 GB） |

依赖版本见 [`requirements-vlm.txt`](../requirements-vlm.txt)。
LLaVA-Med 源码固定于 `30697ca50b5c29a8e955c99330b259776aef27b9`。
其上游固定依赖 `bitsandbytes==0.41.0`，没有 CUDA 12.4 预编译文件；激活脚本设置
`BNB_CUDA_VERSION=122`，使用其 CUDA 12.2 兼容二进制完成导入。
当前项目训练使用 PyTorch 优化器和 BF16 权重，本次验证不涉及 bitsandbytes 量化训练。

## 使用

在项目根目录执行：

```bash
source tools/activate_vlm_env.sh
python main_vlm.py --help
# 离线 GPU 自检：合成图像、一次 LoRA 更新和回答生成，约需 16 GiB 显存
python tools/check_vlm_env.py
```

激活脚本同时配置 `VLM_PYTHON`、`VLM_MODEL`、`VLM_CLIP_MODEL` 和
`VLM_DATA_ROOT`。请使用此脚本激活，以带上模型路径和 CUDA 兼容配置。
需要安装或恢复依赖时运行 `bash tools/setup_vlm_env.sh`；该脚本使用独立环境、
固定依赖和固定版本的 LLaVA-Med，不负责下载模型或数据。

## 验证记录

- 根据每个模型目录的 `download_manifest.json`，所有文件的大小及哈希均已通过校验。
- LLaVA-Med 模型版本：`91bb16c122001ddc9cf1fd36ce1dae09448943a2`。
- CLIP 模型版本：`ce19dc912ca5cd21c8a653c79e251e808ccabcd1`。
- `pip check` 通过。
- `python -m pytest -q -rs tests/test_vlm*.py`：133 项通过，8 项因缺少可选官方参考仓库跳过。
- 真实权重离线 GPU 自检：FedAvg+LoRA、BF16、batch=1，loss 为 6.9598，
  梯度和更新后参数有限，成功生成回答；峰值已分配显存 15.22 GiB。

本机详细记录位于 `.cache/vlm-setup/`：`model-smoke.json`、`model-smoke.log`、
`pytest.log` 及升级前后的 `pip-before.txt` / `pip-after.txt`。
此检查验证单样本训练及生成，不代表已完成默认 batch=16 的联邦实验。

## 正式实验所需数据

SLAKE 和 VQA-RAD 已于 2026-09-25 通过 `https://hf-mirror.com` 下载到
`/root/autodl-tmp/database`，原始文件、图片和 Arrow 均已准备完成。
两个数据集总共占用约 639 MiB（包含原始压缩包/Parquet 和派生文件）。

| 数据集 | 来源 | 原始 train / validation / test | 图片验证 |
| --- | --- | --- | --- |
| SLAKE | `BoKelvin/SLAKE` | 9,835 / 2,099 / 2,094 | 642 张引用图片全部成功解码 |
| VQA-RAD | `HongyiPeng/VQA-RAD` | 1,793 / — / 451 | 314 个不同图片字节内容全部成功解码 |

原始数据按 Hugging Face 文件清单校验大小及哈希；JSON/Parquet 转换成
Arrow IPC stream，保持原始记录顺序、数据划分和语言。SLAKE 按现有六组规则
保留的 train / validation / test 为 9,773 / 2,091 / 2,085 条，共 79 条在分组之外，
与 `BENCHMARK_PROTOCOL.md` 一致。VQA-RAD 的 train+test 共 2,244 条只供未见域评估。
已通过 `fed_slake_vlm` 离线加载并读取所有客户端各划分及未见域的样本批次。

来源版本和文件哈希记录于每个数据集目录的 `download_manifest.json`；
转换记录与完整检查结果分别位于数据根目录的 `vlm-data-preparation.json` 和
`vlm-data-validation.json`。需要重新准备时运行：

```bash
source tools/activate_vlm_env.sh
python tools/prepare_vlm_data.py --root /root/autodl-tmp/database --endpoint https://hf-mirror.com
```

`datautil/prepare_data_vlm.py` 使用以下本地目录结构：

```text
database/
  SLAKE/
    imgs/
    BoKelvin___slake/default/0.0.0/<版本目录>/
      slake-train.arrow
      slake-validation.arrow
      slake-test.arrow
  VQA-RAD/
    HongyiPeng___vqa-rad/default/0.0.0/<版本目录>/
      vqa-rad-train.arrow
      vqa-rad-test.arrow
```

现在可在激活环境的终端启动实验：

```bash
bash run_vlm_benchmark.sh 0 fedavglora_vlm
```

## 九方法实验队列

在已准备环境、模型和数据的机器上执行：

```bash
source tools/activate_vlm_env.sh
python -u tools/run_vlm_suite.py --root VLM_new --gpu 0
```

队列依次运行下列九个方法，每个方法写入 `VLM_new/<算法名>/`：

| 范式 | Global | P | U |
| --- | --- | --- | --- |
| LoRA | `fedavglora_vlm` | `fedsalora_vlm` | `fedpego_vlm` |
| Prompt | `promptfl_vlm` | `fedpgp_vlm` | `trip_vlm` |
| Adapter | `feddat_vlm` | `c2a_vlm` | `fedsdaf_vlm` |

公共参数为 seed=0、batch=16、最多 200 轮，每轮每客户端完整训练 1 个 epoch。
每 5 轮评估，至少训练 50 轮，连续 8 次评估未达到改善阈值 0.001 时早停。
恢复检查点每 10 轮及结束/早停时保存；验证指标改善时立即保存最佳权重。
loss、日志和 loss 曲线每轮记录。算法具体配置沿用 `run_vlm_benchmark.sh`。

每个方法目录记录启动参数 `launch.json`、实际配置 `*_config.json`、
日志 `train.log`、最佳权重 `*.pth`、恢复检查点 `*_last.pth`、
loss 数据与曲线 `*_loss.csv` / `*_loss.png`、指标 `*_metrics.csv`、
逐轮进度 `*_progress.json` / `*_progress.jsonl`、最终结果 `*_result.txt`、
汇总 `summary.json` 和设备采样 `gpu.csv`。各类文件随训练进度生成。
冻结骨干引用原始预训练模型，检查点保存方法需要的共享/私有可训练参数与状态。
代码及依赖快照保存在 `provenance/`，队列状态保存在 `queue_status.json`。

根目录的 `results.md` / `results.csv` / `results.json` 约每 30 秒更新。
G/P/U 使用 Normalized Exact-Match Accuracy（EM-ACC）；G/P 是六客户端宏平均，
P 在聚合、广播后保留方法私有参数，U 使用 VQA-RAD，O=(G+P+U)/3。
最佳轮次按验证集 X=(G_val+P_val)/2 选择，同分取较早轮次。
`Rounds` 和 `Comm.` 对应该轮次，`Comm. actual` 另记实际累计通信量，
`Params` 采用 `68.40M(0.96%)` 形式。
`Memory` 为整个运行期间客户端训练阶段的 PyTorch 峰值已分配显存；
`gpu.csv` 另记包含评估阶段的整卡占用。

队列退出后可用相同命令恢复：已完成的方法会跳过，其余从最近恢复检查点继续。
文件锁防止同目录重复启动；单个方法失败会记录错误并继续下一个方法。
`VLM_new/` 中的训练产物由 Git 忽略，保留在本机。
