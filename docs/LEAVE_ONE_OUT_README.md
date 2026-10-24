# CLIP留一域实验

当前协议见 [BENCHMARK_PROTOCOL.md](../BENCHMARK_PROTOCOL.md)，命令及结果工具见 [使用指南](USAGE_GUIDE.md)。

## 折数与数据隔离

ISIC、GDR各6折；Camelyon17为5折；COVID-XR为QU/GZ/UMontreal/RSNA四折。每折留出一个客户端，其数据不参与训练、验证选模或聚合。其余客户端的训练集用于本地训练、验证集用于选模、测试集用于G/P测试。留出客户端的全部合格数据用于U评估；COVID-XR中已隔离的原图不得重新进入U，详见[清理协议](COVIDXR_SPLIT.md)。

ISIC可见客户端保留全部原始train；原始test按随机种子打乱后，一半作validation、一半作test，约为80%/10%/10%。奇数时多出的一张归test。默认seed=0，所有方法使用相同种子得到相同划分。新划分请使用独立的`CLIP_SAVE_DIR`；旧划分checkpoint会被恢复校验拒绝。

G：当前全局模型在可见客户端测试集上的宏平均。
P：聚合广播后，保留方法私有参数的客户端模型在各自测试集上的宏平均。
U：全局模型在留出域的性能。
O=(G+P+U)/3。CLIP性能指标使用BACC。

选模只用可见验证集 X=(G_val+P_val)/2；保存每个严格新高，min_delta仅用于独立的早停判断。最终论文报告各折结果的均值及标准差；未完成折的均值只能作为进度参考。

## 运行方式

~~~bash
# ISIC全部方法全部折
bash tools/clip/run_isic_legacy_benchmark.sh 0,1 all all

# FedAvg-LoRA全部折
bash tools/clip/run_isic_legacy_benchmark.sh 0 fedavglora all

# 单独运行留出客户端2
bash tools/clip/run_isic_legacy_benchmark.sh 0 fedavglora 2

# GDR / Camelyon17 / COVID-XR具有相同参数接口
bash run_gdr_benchmark.sh --help
~~~

四个脚本逐折调用 main_leave_one_out.py，模型和方法参数已配置。无需维护额外的留一法或补跑入口。

## 输出与汇总

每折保存 *_unseenN_seedS_result.txt、*_metrics.csv 和checkpoint；默认位于 CLIP_v3/ 对应数据集目录。脚本选定任务成功结束后刷新该目录的 results.md、results.html。

~~~bash
python tools/clip/aggregate_results.py --save_dir CLIP_v3/ISIC --folds 6
~~~

旧的整组 *_final_results_seedS.txt 均值/标准差解析保留在 tools.clip.aggregate_results.parse_result_file 中，供兼容旧记录使用。当前汇总优先采用每折最终结果，缺失时回退到CSV中已记录的最佳验证checkpoint。

验证X选出的最佳轮和实际训练停止轮分别记录。通信和训练显存累计到实际停止轮；完整口径见协议。VLM采用固定泛化集，不使用这里的CLIP留一域流程。
