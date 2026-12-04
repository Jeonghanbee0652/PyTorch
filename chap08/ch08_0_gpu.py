# 8.2 CPU와 GPU 사용의 차이
import time
import torch

print("torch:", torch.__version__)
print("GPU:", torch.cuda.get_device_name(0))
print("cuDNN:", torch.backends.cudnn.version())

def bench(device, n=2000, rep=20):
    a = torch.randn(n, n, device=device)
    b = torch.randn(n, n, device=device)
    torch.matmul(a, b)
    if device == 'cuda': torch.cuda.synchronize()
    t = time.time()
    for _ in range(rep):
        torch.matmul(a, b)
    if device == 'cuda': torch.cuda.synchronize()
    return time.time() - t

print(f"CPU: {bench('cpu'):.3f}초")
print(f"GPU: {bench('cuda'):.3f}초")