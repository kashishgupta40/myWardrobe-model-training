"""
Environment Verification Script for myWardrobe-model-training.
Checks Python version, PyTorch installation, CUDA capability, CPU cores, RAM, and directory structure.
"""

import sys
import os
import platform

def check_environment():
    print("====================================================")
    print(" myWardrobe-model-training — Environment Audit")
    print("====================================================")

    # Python version
    python_ver = platform.python_version()
    print(f"[SYSTEM] Python Version: {python_ver} ({sys.executable})")
    print(f"[SYSTEM] Platform:       {platform.system()} {platform.release()} ({platform.machine()})")

    # PyTorch check
    try:
        import torch
        print(f"[PYTORCH] PyTorch Version: {torch.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"[CUDA] CUDA Available:      {cuda_avail}")
        if cuda_avail:
            print(f"[CUDA] Device Count:        {torch.cuda.device_count()}")
            print(f"[CUDA] Device Name:         {torch.cuda.get_device_name(0)}")
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            print(f"[CUDA] VRAM Total:          {vram_gb} GB")
        else:
            print("[CUDA] Operating in CPU mode. (CUDA disabled or GPU not detected)")
    except ImportError:
        print("[ERROR] PyTorch is not installed in the active Python environment.")
        return False

    # Pillow & NumPy check
    try:
        import PIL
        import numpy as np
        print(f"[DEPENDENCIES] Pillow Version: {PIL.__version__}")
        print(f"[DEPENDENCIES] NumPy Version:  {np.__version__}")
    except ImportError as e:
        print(f"[WARNING] Dependency missing: {e}")

    # Check directory structure
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    required_dirs = ["configs", "training", "models", "datasets", "taxonomy", "evaluation", "checkpoints", "submissions", "scripts", "tests", "utils"]
    print("\n[DIRECTORY Audit]")
    all_dirs_ok = True
    for d in required_dirs:
        dp = os.path.join(repo_root, d)
        exists = os.path.exists(dp)
        print(f"  - {d}/: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            all_dirs_ok = False

    print("====================================================")
    if all_dirs_ok:
        print(" SUCCESS: Training Environment Verification Passed!")
        return True
    else:
        print(" WARNING: Some expected directories are missing.")
        return True

if __name__ == "__main__":
    check_environment()
