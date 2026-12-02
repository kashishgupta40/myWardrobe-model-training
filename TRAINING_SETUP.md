# Independent Training Environment Setup Guide

This guide describes how to set up an independent model training environment on Windows or Linux (Dell, ASUS, or custom GPU workstations) without relying on hardcoded machine paths.

---

## 💻 Hardware & Operating System Requirements

- **OS**: Windows 10/11 (PowerShell) or Linux (Ubuntu 20.04/22.04 LTS).
- **Python**: Python 3.10, 3.11, or 3.12 (64-bit).
- **RAM**: Minimum 16 GB (32 GB recommended).
- **GPU (Optional for acceleration)**: NVIDIA GPU with CUDA 11.8 or 12.1+ (Minimum 8 GB VRAM).
- **Storage**: SSD with at least 50 GB free space for datasets and checkpoints.

---

## 🔧 Automated Setup Scripts

### Option A: Windows PowerShell Setup
```powershell
.\scripts\setup\setup_environment.ps1
```

### Option B: Cross-Platform Python Setup
```bash
# 1. Create Virtual Environment
python -m venv .venv

# 2. Activate Environment
# Windows:
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# 3. Upgrade pip & setuptools
python -m pip install --upgrade pip setuptools wheel

# 4. Install Dependencies
# For CPU development / testing:
pip install -r requirements/requirements-cpu.txt

# For CUDA GPU training:
pip install -r requirements/requirements-gpu.txt
```

---

## 🔍 Verification

Run the environment verification script:
```bash
python scripts/setup/check_environment.py
```
Outputs CPU cores, available RAM, PyTorch installation, CUDA availability, GPU device name, and VRAM.

Run GPU detection script:
```bash
python scripts/setup/verify_gpu.py
```
