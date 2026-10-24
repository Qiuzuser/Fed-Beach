# tools历史文件清理（2026-10-24）

复核31个活动工具脚本的代码调用、CLI用途、文档引用、数据生产依赖及当前环境路径。
5个过时环境/自检脚本已移出`tools`，原样归档到`archive/retired_tools_20261024/`。
当前保留26个脚本：CLIP 11、SAM 4、VLM 11；common继续保留公共工具位置。

| 移出脚本 | 原因 | 当前入口 |
|---|---|---|
| `clip/activate_clip_env.sh` | 指向当前不存在的旧`.venv`及2026-09旧服务器配置 | `clip/activate_clip_unified_env.sh` |
| `vlm/activate_vlm_env.sh` | 指向当前不存在的外部H20环境/模型路径，并设置旧bitsandbytes兼容环境变量 | `.venv-vlm-unified`和根目录两个VLM入口 |
| `vlm/setup_vlm_env.sh` | 安装旧Torch/PEFT/bitsandbytes配方，已被当前原生统一环境替代 | `vlm/setup_vlm_unified_env.sh` |
| `vlm/check_vlm_env.py` | 固定旧BF16参数、旧LoRA缩放/dropout的单样本检查，不验证当前FP32主参数协议 | 当前资产校验、原生小模型测试及统一入口smoke模式 |
| `vlm/check_vlm_training.py` | 仅通过旧算法注册器检查旧配方batch，无当前调用方 | `main_vlm.py`的数据/资产校验和smoke模式 |

这5个脚本之外没有运行代码调用它们；旧脚本相互引用、文档和CLI帮助测试已同步处理。
[retired_scripts.json](retired_scripts.json)记录原因、归档位置、清理前引用及SHA256；归档内容逐项校验一致。
原CLIP/VLM环境文档一并保存在归档中，活动环境文档现指向当前框架；旧依赖清单保留并标注历史用途。

继续保留的工具经过用途核对：

- 数据下载、源数据审计、PathVQA提取、固定划分与标签校验工具属于当前数据准备/重建链，不能因没有Python调用方就视为无用。
- 模型资产准备、当前环境安装/激活、六个模型调度与结果汇总仍用于当前实验。
- CLIP历史ISIC队列及CSV结果汇总/绘图用于历史配方复核，仍有代码调用和结果读取用途。
- FedSA精度、匹配配方对照分别提供独立对照实验，不由普通统一训练代替，保留相应脚本。
- `tools/common`目前无跨模型执行脚本，保留目录说明和包初始化。

验证：[66项检查通过](tests.txt)，覆盖六个模型入口、路径、源码快照、数据保护及保留的FedSA对照辅助。
保留的37个运行源码文件（含包初始化和六个根入口）与清理前SHA256一致；
36份受保护的数据划分记录未改变，见[verification.json](verification.json)。
本次未启动训练、安装依赖、下载资产或修改实验权重。
