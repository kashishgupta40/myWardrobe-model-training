# Independent Training Environment Setup Guide

Set up `myWardrobe-model-training` cleanly on Windows or Linux with CPU or NVIDIA CUDA GPU acceleration and Git LFS support.

---

## 💻 Hardware & Software Prerequisites

- **OS**: Windows 10/11 (PowerShell) or Linux (Ubuntu 20.04/22.04+ LTS).
- **Python**: Python 3.10, 3.11, or 3.12 (64-bit).
- **Git LFS**: Required to download and push `.pt` / `.pth` / `.onnx` checkpoints (`git lfs install`).
- **RAM**: Minimum 16 GB (32 GB recommended for full Fashionpedia dataset prep).
- **GPU (Recommended)**: NVIDIA GPU with CUDA 12.1+ (≥ 8 GB VRAM).
- **Disk Space**: 50 GB+ free SSD space for raw Fashionpedia images, cropped samples, and checkpoints.

---

## 🔧 Environment Setup

### Option A: Windows PowerShell Automated Setup
```powershell
git lfs install
.\scripts\setup\setup_environment.ps1
```

### Option B: Cross-Platform Manual Setup
```bash
git lfs install
python -m venv .venv

# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

python -m pip install --upgrade pip setuptools wheel

# Choose CPU (smoke testing/eval) or GPU CUDA 12.1 (training):
pip install -r requirements/requirements-cpu.txt
# OR:
pip install -r requirements/requirements-gpu.txt
```

---

## 🔍 Verification Commands

```bash
python scripts/setup/check_environment.py
python scripts/setup/verify_gpu.py
python tests/run_tests.py
```

---

## ⚡ PowerShell Quick Launcher

You can also launch any of the 6 models via:
```powershell
.\scripts\train\launch_training.ps1 -Model clothing_v5 -Config configs/production_baselines/clothing_v5_baseline.yaml
```
