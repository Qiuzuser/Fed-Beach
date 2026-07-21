#!/bin/bash
# 一键提交全部5个VLM实验
# 用法：cd /share/public/qky/code/Fed-Beach && bash slurm/submit_all_vlm.sh
#
# 提交顺序：zero-shot 最快，FedAvg最慢，LoRA方法并行提交
# 查看任务：squeue -u $USER
# 取消任务：scancel <jobid>

set -e
WORK_DIR="/share/public/qky/code/Fed-Beach"
cd "$WORK_DIR"
mkdir -p VLM/logs

echo "=========================================="
echo " 提交 Fed-SLAKE VLM 实验"
echo " 工作目录: $WORK_DIR"
echo "=========================================="

# 1. Zero-shot（无需训练，最快）
JID1=$(sbatch --parsable slurm/job_vlm_zeroshot.sh)
echo "[1/5] Zero-shot     → job $JID1"

# 2. FedAvg + Full-FT
JID2=$(sbatch --parsable slurm/job_vlm_fedavg.sh)
echo "[2/5] FedAvg+FullFT → job $JID2"

# 3. FedLoRA
JID3=$(sbatch --parsable slurm/job_vlm_fedlora.sh)
echo "[3/5] FedLoRA       → job $JID3"

# 4. FedSA-LoRA
JID4=$(sbatch --parsable slurm/job_vlm_fedsalora.sh)
echo "[4/5] FedSA-LoRA    → job $JID4"

# 5. FFA-LoRA
JID5=$(sbatch --parsable slurm/job_vlm_ffalora.sh)
echo "[5/5] FFA-LoRA      → job $JID5"

echo ""
echo "=========================================="
echo " 全部已提交，查看状态："
echo "   squeue -u \$USER"
echo ""
echo " 实时查看日志（以FedLoRA为例）："
echo "   tail -f VLM/logs/fedlora_${JID3}.out"
echo ""
echo " 训练完成后绘制损失曲线："
echo "   python tools/plot_curves.py --all --save_dir VLM/"
echo "=========================================="
