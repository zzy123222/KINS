#!/usr/bin/env python
from __future__ import annotations
import importlib
import platform
import sys

mods = ["torch", "transformers", "datasets", "numpy", "pandas", "scipy", "sklearn", "yaml", "sympy"]
print("Python:", sys.version)
print("Platform:", platform.platform())
for m in mods:
    try:
        x = importlib.import_module(m)
        print(f"{m:15s}", getattr(x, "__version__", "OK"))
    except Exception as e:
        print(f"{m:15s} MISSING/ERROR: {e}")
try:
    import torch
    print("CUDA available:", torch.cuda.is_available())
    if torch.cuda.is_available():
        print("GPU:", torch.cuda.get_device_name(0))
        print("CUDA:", torch.version.cuda)
except Exception:
    pass
