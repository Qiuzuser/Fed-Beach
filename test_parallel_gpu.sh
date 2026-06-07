#!/bin/bash
# Test script to verify 4 GPU parallel execution

echo "Testing 4 GPU parallel execution..."
echo ""

# Create test directory
mkdir -p ./test_parallel_logs

# Launch 4 simple tasks, one per GPU
echo "Launching 4 test tasks (one per GPU)..."

CUDA_VISIBLE_DEVICES=0 python3 -c "
import torch
import time
print(f'GPU 0: Starting test...')
print(f'GPU 0: CUDA available: {torch.cuda.is_available()}')
print(f'GPU 0: Device count: {torch.cuda.device_count()}')
if torch.cuda.is_available():
    print(f'GPU 0: Device name: {torch.cuda.get_device_name(0)}')
time.sleep(5)
print(f'GPU 0: Test completed!')
" > ./test_parallel_logs/gpu0.log 2>&1 &
PID0=$!

CUDA_VISIBLE_DEVICES=1 python3 -c "
import torch
import time
print(f'GPU 1: Starting test...')
print(f'GPU 1: CUDA available: {torch.cuda.is_available()}')
print(f'GPU 1: Device count: {torch.cuda.device_count()}')
if torch.cuda.is_available():
    print(f'GPU 1: Device name: {torch.cuda.get_device_name(0)}')
time.sleep(5)
print(f'GPU 1: Test completed!')
" > ./test_parallel_logs/gpu1.log 2>&1 &
PID1=$!

CUDA_VISIBLE_DEVICES=2 python3 -c "
import torch
import time
print(f'GPU 2: Starting test...')
print(f'GPU 2: CUDA available: {torch.cuda.is_available()}')
print(f'GPU 2: Device count: {torch.cuda.device_count()}')
if torch.cuda.is_available():
    print(f'GPU 2: Device name: {torch.cuda.get_device_name(0)}')
time.sleep(5)
print(f'GPU 2: Test completed!')
" > ./test_parallel_logs/gpu2.log 2>&1 &
PID2=$!

CUDA_VISIBLE_DEVICES=3 python3 -c "
import torch
import time
print(f'GPU 3: Starting test...')
print(f'GPU 3: CUDA available: {torch.cuda.is_available()}')
print(f'GPU 3: Device count: {torch.cuda.device_count()}')
if torch.cuda.is_available():
    print(f'GPU 3: Device name: {torch.cuda.get_device_name(0)}')
time.sleep(5)
print(f'GPU 3: Test completed!')
" > ./test_parallel_logs/gpu3.log 2>&1 &
PID3=$!

echo "Launched 4 tasks:"
echo "  GPU 0: PID $PID0"
echo "  GPU 1: PID $PID1"
echo "  GPU 2: PID $PID2"
echo "  GPU 3: PID $PID3"
echo ""
echo "Waiting for all tasks to complete (5 seconds)..."

# Wait for all
wait $PID0
wait $PID1
wait $PID2
wait $PID3

echo ""
echo "All tasks completed! Checking results..."
echo ""

echo "=== GPU 0 Output ==="
cat ./test_parallel_logs/gpu0.log
echo ""

echo "=== GPU 1 Output ==="
cat ./test_parallel_logs/gpu1.log
echo ""

echo "=== GPU 2 Output ==="
cat ./test_parallel_logs/gpu2.log
echo ""

echo "=== GPU 3 Output ==="
cat ./test_parallel_logs/gpu3.log
echo ""

echo "✓ 4 GPU parallel execution test completed!"
echo ""
echo "If all 4 tasks ran simultaneously, the total time should be ~5 seconds."
echo "If they ran sequentially, it would take ~20 seconds."
