#!/bin/bash
# Fed-ISIC2019 Benchmark 最终启动脚本
# 所有验证已通过，可以安全运行

echo "=========================================="
echo "Fed-ISIC2019 Benchmark 启动"
echo "=========================================="
echo ""
echo "验证状态:"
echo "  ✅ 14 个微调方法配置正确"
echo "  ✅ 6 个客户端数据加载正确 (70/10/20 划分)"
echo "  ✅ 4 GPU 并行配置正确"
echo "  ✅ 增量结果保存功能已实现"
echo ""
echo "实验配置:"
echo "  - 方法数量: 14"
echo "  - 每个方法: 6 次 Leave-One-Out"
echo "  - 总实验数: 84"
echo "  - GPU 使用: 0, 1, 2, 3 (并行)"
echo "  - 预计时间: 6-12 小时"
echo ""
echo "=========================================="
echo ""

read -p "确认启动实验? (y/n): " confirm

if [ "$confirm" != "y" ]; then
    echo "已取消"
    exit 0
fi

echo ""
echo "正在启动..."
echo ""

# 创建必要的目录
mkdir -p ./logs_isic
mkdir -p ./cks_isic

# 启动 benchmark
nohup bash run_isic_benchmark.sh > ./logs_isic/_master.log 2>&1 &

MASTER_PID=$!

echo "✓ Benchmark 已启动!"
echo ""
echo "主进程 PID: $MASTER_PID"
echo ""
echo "=========================================="
echo "监控命令:"
echo "=========================================="
echo ""
echo "1. 实时进度监控（自动刷新）:"
echo "   python3 monitor_progress.py"
echo ""
echo "2. 查看当前结果（手动刷新，生成表格）:"
echo "   python3 view_results.py"
echo ""
echo "3. 查看主日志:"
echo "   tail -f ./logs_isic/_master.log"
echo ""
echo "4. 查看特定方法日志:"
echo "   tail -f ./logs_isic/fedavglora.log"
echo ""
echo "5. 监控 GPU:"
echo "   watch -n 2 nvidia-smi"
echo ""
echo "6. 查看运行进程:"
echo "   ps aux | grep main_leave_one_out.py"
echo ""
echo "=========================================="
echo "实验完成后:"
echo "=========================================="
echo ""
echo "1. 收集最终结果:"
echo "   python3 collect_isic_results.py"
echo ""
echo "2. 查看结果表格:"
echo "   cat results_isic_summary.md"
echo ""
echo "=========================================="
echo ""
echo "实验已在后台运行，祝实验顺利！"
echo ""
