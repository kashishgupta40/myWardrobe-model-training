"""
GPU & CUDA Preflight Verification Script.
"""

import torch

def verify_gpu():
    print("=== PyTorch & CUDA Hardware Diagnostics ===")
    print(f"PyTorch Version: {torch.__version__}")
    cuda_avail = torch.cuda.is_available()
    print(f"CUDA Available:  {cuda_avail}")

    if cuda_avail:
        dev_count = torch.cuda.device_count()
        print(f"CUDA Device Count: {dev_count}")
        for i in range(dev_count):
            name = torch.cuda.get_device_name(i)
            vram = round(torch.cuda.get_device_properties(i).total_memory / (1024**3), 2)
            print(f"  Device {i}: {name} ({vram} GB VRAM)")
        
        # Test tensor memory allocation
        try:
            x = torch.randn(1000, 1000, device="cuda")
            y = x @ x
            print(f"CUDA Tensor Allocation & MatMul Test: PASSED (Shape: {y.shape})")
        except Exception as e:
            print(f"CUDA Tensor MatMul Test FAILED: {e}")
    else:
        print("CUDA is NOT available. PyTorch will execute on CPU.")

if __name__ == "__main__":
    verify_gpu()
