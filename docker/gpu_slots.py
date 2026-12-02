"""Print the GPU slot list for run_parallel.sh: one GPU index per parallel run.

GPUS="0 1" picks GPUs (default: all visible); SLOTS_PER_GPU fixes the runs per GPU
(default: memory / 18 GB, between 1 and 4; one bfloat16 run needs ~14 GB).
LOAD_4BIT=1 (smoke tests on small GPUs only, not comparable with the published runs)
lowers the minimum to 7 GB.
"""
import os
import sys

import torch

n = torch.cuda.device_count()
if n == 0:
    sys.exit("ERROR: no CUDA GPU visible. Start the container with --gpus all.")
small = os.environ.get("LOAD_4BIT") == "1"
min_gb, per_gb = (7, 9) if small else (15, 18)
gpus = [int(g) for g in os.environ.get("GPUS", "").split()] or list(range(n))
slots = []
# Kernels built for sm_XY run on any GPU of the same major version with minor >= Y (sm_86
# kernels run on an sm_89 RTX 4090), never across majors (cu126 has none for sm_120).
arches = [a for a in torch.cuda.get_arch_list() if a.startswith("sm_")]
built = [(int(a[3:-1]), int(a[-1])) for a in arches]
for g in gpus:
    major, minor = torch.cuda.get_device_capability(g)
    if not any(M == major and m <= minor for M, m in built):
        sys.exit(f"ERROR: GPU {g} ({torch.cuda.get_device_name(g)}, sm_{major}{minor}) is not supported by "
                 f"this image's PyTorch ({torch.__version__}, built for {' '.join(arches)}). "
                 "RTX 50xx / Blackwell GPUs need the cu128 image: "
                 "tamarakostova/maclf-experiments:ablation-v1-cu128")
    mem_gb = torch.cuda.get_device_properties(g).total_memory / 2**30
    if mem_gb < min_gb:
        sys.exit(f"ERROR: GPU {g} has {mem_gb:.0f} GB; MedGemma runs in bfloat16 like the "
                 f"published runs and needs at least {min_gb} GB.")
    per = int(os.environ.get("SLOTS_PER_GPU") or max(1, min(4, int(mem_gb // per_gb))))
    print(f"GPU {g}: {torch.cuda.get_device_name(g)}, {mem_gb:.0f} GB -> {per} slot(s)",
          file=sys.stderr)
    slots += [str(g)] * per
print(" ".join(slots))
