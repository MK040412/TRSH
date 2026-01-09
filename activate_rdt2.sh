#!/bin/bash
cd /workspace/VLA_Evaluation
source rdt2/bin/activate
export PYTHONPATH=/workspace/VLA_Evaluation/RDT2:/workspace/VLA_Evaluation/src/evaluation:$PYTHONPATH
export HF_HOME=/workspace/.cache/huggingface
echo "RDT2 environment activated!"
echo "Run: ./run.sh PickCube-v1 rdt2 --save-video"
