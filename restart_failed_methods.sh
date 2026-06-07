#!/bin/bash
# Restart failed methods

echo "Restarting failed methods..."
echo ""

DATASET=fed_isic2019
ROOT_DIR=/public/qky/datasets/
SAVE_PATH=./cks_isic/
LOG_DIR=./logs_isic/
SEED=0
COMMON="--dataset $DATASET --root_dir $ROOT_DIR --save_path $SAVE_PATH --seed $SEED"

# Kill existing processes for these methods
echo "Stopping existing processes..."
pkill -f "main_leave_one_out.py.*zeroshot"
pkill -f "main_leave_one_out.py.*promptfl"
pkill -f "main_leave_one_out.py.*fedotp"
pkill -f "main_leave_one_out.py.*fedapt"
pkill -f "main_leave_one_out.py.*fedsalora"
pkill -f "main_leave_one_out.py.*lppp"

sleep 2

echo "Restarting methods..."
echo ""

# GPU 0: promptfl (zeroshot will fail due to network)
echo "Starting PromptFL on GPU 0..."
CUDA_VISIBLE_DEVICES=0 python3 main_leave_one_out.py $COMMON \
    --alg promptfl \
    --model biomedclip_prompt \
    --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 --n_ctx 16 \
    > "${LOG_DIR}promptfl.log" 2>&1 &
echo "  PID: $!"

# GPU 1: fedotp
echo "Starting FedOTP on GPU 1..."
CUDA_VISIBLE_DEVICES=1 python3 main_leave_one_out.py $COMMON \
    --alg fedotp \
    --model biomedclip_otp \
    --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 \
    --n_ctx 8 --n_ctx_local 8 --lam_ot 0.1 --ot_eps 0.1 --ot_iters 50 \
    > "${LOG_DIR}fedotp.log" 2>&1 &
echo "  PID: $!"

# GPU 1: fedsalora
echo "Starting FedSA-LoRA on GPU 1..."
CUDA_VISIBLE_DEVICES=1 python3 main_leave_one_out.py $COMMON \
    --alg fedsalora \
    --model biomedclip_lora \
    --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 --lora_r 8 --lora_alpha 8.0 \
    > "${LOG_DIR}fedsalora.log" 2>&1 &
echo "  PID: $!"

# GPU 2: fedapt
echo "Starting FedAPT on GPU 2..."
CUDA_VISIBLE_DEVICES=2 python3 main_leave_one_out.py $COMMON \
    --alg fedapt \
    --model biomedclip_apt \
    --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-3 --batch 32 \
    --n_ctx 8 --n_ctx_local 8 --apt_heads 4 \
    > "${LOG_DIR}fedapt.log" 2>&1 &
echo "  PID: $!"

# GPU 2: lppp
echo "Starting LP++ on GPU 2..."
CUDA_VISIBLE_DEVICES=2 python3 main_leave_one_out.py $COMMON \
    --alg lppp \
    --model biomedclip_lppp \
    --device cuda \
    --iters 300 --wk_iters 1 --lr 1e-2 --batch 32 \
    > "${LOG_DIR}lppp.log" 2>&1 &
echo "  PID: $!"

echo ""
echo "All methods restarted!"
echo ""
echo "Note: Zero-shot CLIP and FedAvg+Full-FT require network access to download models."
echo "      These methods will fail if the network is unreachable."
echo ""
echo "Monitor progress with:"
echo "  python3 monitor_progress.py"
