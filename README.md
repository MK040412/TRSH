# VLA Evaluation - RDT2 on RunPod

## Claude Setup Instructions

> **For Claude AI**: When a user clones this repository on a new RunPod instance and asks you to set up the environment, follow the steps below.

### Quick Setup (Run this)

```bash
cd /workspace
git clone https://github.com/MK040412/TRSH.git VLA_Evaluation
cd VLA_Evaluation
chmod +x setup_runpod.sh
./setup_runpod.sh
```

### After Setup

Activate the environment:
```bash
source /workspace/VLA_Evaluation/activate_rdt2.sh
```

Run evaluation:
```bash
./run.sh PickCube-v1 rdt2 --save-video
```

---

## Detailed Setup Steps (For Claude Reference)

If `setup_runpod.sh` fails or manual setup is needed, follow these steps:

### Step 1: Install uv package manager
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

### Step 2: Set HuggingFace cache to volume storage
```bash
export HF_HOME=/workspace/.cache/huggingface
mkdir -p $HF_HOME
```

### Step 3: Clone RDT2 repository
```bash
cd /workspace/VLA_Evaluation
git clone https://github.com/thu-ml/RDT2
```

### Step 4: Create virtual environment
```bash
uv venv rdt2 --python 3.9
source rdt2/bin/activate
```

### Step 5: Install dependencies
```bash
uv pip install "transformers>=4.40" accelerate qwen-vl-utils torch torchvision
uv pip install mani_skill gymnasium numpy pillow tqdm opencv-python
uv pip install flash-attn --no-build-isolation 2>/dev/null || echo "flash-attn skipped"
```

### Step 6: Create vqvae module __init__.py files
```bash
echo "from .models.multivqvae import MultiVQVAE" > /workspace/VLA_Evaluation/RDT2/vqvae/__init__.py
echo "from .multivqvae import MultiVQVAE" > /workspace/VLA_Evaluation/RDT2/vqvae/models/__init__.py
```

### Step 7: Create symlinks for RDT2 modules
```bash
ln -sf /workspace/VLA_Evaluation/RDT2/vqvae /workspace/VLA_Evaluation/src/evaluation/vqvae
ln -sf /workspace/VLA_Evaluation/RDT2/models /workspace/VLA_Evaluation/src/evaluation/models
ln -sf /workspace/VLA_Evaluation/RDT2/utils.py /workspace/VLA_Evaluation/src/evaluation/utils.py
```

### Step 8: Set PYTHONPATH
```bash
export PYTHONPATH=/workspace/VLA_Evaluation/RDT2:/workspace/VLA_Evaluation/src/evaluation:$PYTHONPATH
```

---

## Project Structure

```
VLA_Evaluation/
├── src/
│   ├── evaluation/      # Evaluation scripts (eval_rdt2.py, eval_openvla.py, etc.)
│   ├── model/           # Model implementations
│   └── utility/         # Utility scripts
├── configs/             # Configuration files
├── setup_runpod.sh      # Main setup script for RunPod
├── activate_rdt2.sh     # Environment activation script
├── run.sh               # Main run script for evaluation
└── requirements.txt     # Python dependencies
```

---

## Available Models

- **RDT2**: Robotics Diffusion Transformer 2
- **OpenVLA**: Open Vision-Language-Action model
- **Octo**: Octo model
- **DP**: Diffusion Policy

---

## Common Commands

```bash
# Run RDT2 evaluation on PickCube task
./run.sh PickCube-v1 rdt2 --save-video

# Run OpenVLA evaluation
./run.sh PickCube-v1 openvla --save-video

# Run with specific number of episodes
./run.sh PickCube-v1 rdt2 --num-episodes 10 --save-video
```

---

## Troubleshooting

### Import errors
Make sure PYTHONPATH is set correctly:
```bash
export PYTHONPATH=/workspace/VLA_Evaluation/RDT2:/workspace/VLA_Evaluation/src/evaluation:$PYTHONPATH
```

### GPU memory issues
- Use smaller batch sizes
- Clear CUDA cache: `torch.cuda.empty_cache()`

### Disk space issues
- HuggingFace models should be cached in `/workspace/.cache/huggingface`
- Delete old container cache: `rm -rf ~/.cache/huggingface`
