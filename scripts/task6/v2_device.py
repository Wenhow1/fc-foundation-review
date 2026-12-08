"""Bound the CUDA allocator before the V2 model or its optimizer is constructed."""
import os
import runpy
from pathlib import Path
import torch
budget=int(os.environ['V2_GPU_BUDGET_MIB'])
total=torch.cuda.get_device_properties(0).total_memory
torch.cuda.set_per_process_memory_fraction(min((budget-1024)*2**20/total,1.),0)
runpy.run_path(str(Path(__file__).with_name("v2_train.py")),run_name="__main__")
