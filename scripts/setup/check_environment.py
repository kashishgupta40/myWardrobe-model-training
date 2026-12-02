"""
Environment Verification Script for myWardrobe-model-training.
Checks Python version, PyTorch installation, CUDA capability, dependencies,
Git LFS status, taxonomy files, and repository directory structure.
"""

import sys
import os
import platform
import subprocess


def check_environment() -> bool:
    print("====================================================")
    print(" myWardrobe-model-training — Environment Audit")
    print("====================================================")

    python_ver = platform.python_version()
    print(f"[SYSTEM] Python Version: {python_ver} ({sys.executable})")
    print(f"[SYSTEM] Platform:       {platform.system()} {platform.release()} ({platform.machine()})")

    all_ok = True

    # Git LFS check
    try:
        lfs_res = subprocess.run(["git", "lfs", "version"], capture_output=True, text=True, timeout=5)
        if lfs_res.returncode == 0:
            print(f"[GIT-LFS] {lfs_res.stdout.strip()}")
        else:
            print("[GIT-LFS] WARNING: git-lfs returned non-zero exit code. Install Git LFS before pushing .pt weights.")
    except Exception:
        print("[GIT-LFS] WARNING: git-lfs not detected. Required to push .pt/.pth/.onnx checkpoints.")

    # PyTorch check
    try:
        import torch
        import torchvision
        print(f"[PYTORCH] PyTorch Version:     {torch.__version__}")
        print(f"[PYTORCH] TorchVision Version: {torchvision.__version__}")
        cuda_avail = torch.cuda.is_available()
        print(f"[CUDA] CUDA Available:         {cuda_avail}")
        if cuda_avail:
            print(f"[CUDA] Device Count:           {torch.cuda.device_count()}")
            print(f"[CUDA] Device Name:            {torch.cuda.get_device_name(0)}")
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
            print(f"[CUDA] VRAM Total:             {vram_gb} GB")
        else:
            print("[CUDA] Operating in CPU mode. (CUDA disabled or GPU not detected)")
    except ImportError:
        print("[ERROR] PyTorch / TorchVision is not installed in the active Python environment.")
        all_ok = False

    # Core Dependencies check
    for pkg_name, import_name in [
        ("Pillow", "PIL"),
        ("NumPy", "numpy"),
        ("PyYAML", "yaml"),
        ("Requests", "requests"),
        ("scikit-learn", "sklearn"),
    ]:
        try:
            mod = __import__(import_name)
            ver = getattr(mod, "__version__", "installed")
            print(f"[DEPENDENCIES] {pkg_name}: {ver}")
        except ImportError:
            print(f"[ERROR] Missing dependency: {pkg_name}")
            all_ok = False

    # Directory & Taxonomy audit
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    required_dirs = [
        "configs", "training", "models", "datasets",
        "taxonomy", "evaluation", "checkpoints", "submissions",
        "scripts", "tests", "utils",
    ]
    print("\n[DIRECTORY Audit]")
    for d in required_dirs:
        dp = os.path.join(repo_root, d)
        exists = os.path.exists(dp)
        print(f"  - {d}/: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            all_ok = False

    required_files = [
        "taxonomy/clothing_taxonomy.json",
        "taxonomy/clothing_v5_mapping.json",
        "models/model_registry.py",
    ]
    print("\n[TAXONOMY & REGISTRY Audit]")
    for rf in required_files:
        fp = os.path.join(repo_root, rf)
        exists = os.path.exists(fp)
        print(f"  - {rf}: {'EXISTS' if exists else 'MISSING'}")
        if not exists:
            all_ok = False

    print("====================================================")
    if all_ok:
        print(" SUCCESS: Training Environment Verification Passed!")
    else:
        print(" FAILED: One or more required dependencies or directories are missing.")
    return all_ok


if __name__ == "__main__":
    ok = check_environment()
    sys.exit(0 if ok else 1)
