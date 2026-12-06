"""Print the versions and devices this project depends on. Run after setup."""
import importlib
import os
import platform
import sys

print(f"python      {sys.version.split()[0]}  ({platform.platform()})")
print(f"cpu cores   {os.cpu_count()}")

for mod in ("torch", "torchvision", "numpy", "yaml", "matplotlib", "tensorflow"):
    try:
        m = importlib.import_module(mod)
        print(f"{mod:<11} {getattr(m, '__version__', 'ok')}")
    except Exception as e:  # noqa: BLE001
        print(f"{mod:<11} MISSING ({type(e).__name__}: {e})")

try:
    import torch
    print(f"torch threads  {torch.get_num_threads()}")
    print(f"cuda available {torch.cuda.is_available()}")
    xpu = getattr(torch, "xpu", None)
    print(f"xpu available  {bool(xpu and xpu.is_available())}  (Intel Arc; needs the XPU build)")
    x = torch.randn(256, 256)
    print(f"matmul check   {(x @ x).shape}")
except Exception as e:  # noqa: BLE001
    print(f"torch check failed: {e}")
