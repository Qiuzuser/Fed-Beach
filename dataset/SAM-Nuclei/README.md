# Nuclei 七域 SAM / MedSAM

固定清单：[mixed_group_70_10_20_seed0_v2/manifest.json](splits/mixed_group_70_10_20_seed0_v2/manifest.json)。
数据文件留在 `/public/xingyuezhao/research/icml/list/Nuclei_1024`，本目录不复制或改写图像和标签。

887张按约7:1:2固定分配，保留全部7个域。MoNuSAC、MoNuSeg及TNBC按已知患者/切片组分配；
四个PanNuke域按FedFMS二维脚本的图像级随机方式分配，seed=0，无额外前景面积分层；
**总体不宣称患者独立**。v1清单保留，当前入口默认使用v2。
每折留出一个完整域用于U，其余六个域使用固定train/validation/test。

来源证据、逐域数量、训练入口、双骨干标准化及限制详见[实验说明](../../docs/SAM_NUCLEI.md)。
