#!/bin/bash
# RDT2 ManiSkill Debugging Test Script
# Run this after setting up the environment

set -e

# Activate environment
export PATH="/opt/conda/bin:$PATH"
export HF_HOME=/workspace/.cache/huggingface
export PYTHONPATH=/workspace/VLA_Evaluation/RDT2:/workspace/VLA_Evaluation/src/evaluation:$PYTHONPATH

cd /workspace/VLA_Evaluation

echo "=============================================="
echo "RDT2 ManiSkill Inference Debugging"
echo "=============================================="

# Test 1: Check if robot moves with vae_raw approach (normalizer bypass)
echo ""
echo "[TEST 1] vae_raw approach (normalizer bypass)"
echo "----------------------------------------------"
python src/evaluation/eval_rdt2.py \
    --env-id PickCube-v1 \
    --robot panda_wristcam \
    --approach vae_raw \
    --pos-scale 0.1 \
    --rot-scale 0.1 \
    --num-traj 1 \
    --max-steps 30 \
    2>&1 | head -100

# Test 2: Try vae_delta (compute deltas from consecutive frames)
echo ""
echo "[TEST 2] vae_delta approach"
echo "----------------------------------------------"
python src/evaluation/eval_rdt2.py \
    --env-id PickCube-v1 \
    --robot panda_wristcam \
    --approach vae_delta \
    --pos-scale 1.0 \
    --rot-scale 1.0 \
    --num-traj 1 \
    --max-steps 30 \
    2>&1 | head -100

# Test 3: Direct approach with various scales
echo ""
echo "[TEST 3] direct approach with scale=0.01"
echo "----------------------------------------------"
python src/evaluation/eval_rdt2.py \
    --env-id PickCube-v1 \
    --robot panda_wristcam \
    --approach direct \
    --pos-scale 0.01 \
    --rot-scale 0.1 \
    --num-traj 1 \
    --max-steps 30 \
    2>&1 | head -100

echo ""
echo "=============================================="
echo "Tests complete. Check the output above."
echo "Look for [RAW] and [CONVERTED] debug lines."
echo "=============================================="
