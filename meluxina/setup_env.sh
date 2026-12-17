#!/bin/bash -l
# Build (once) and check the Python environment used by meluxina/run_meluxina.sh on MeluXina (EuroHPC, LuxProvide).
# The module system only exists on the compute nodes (not on the login nodes), so this script runs as a job:
#   sbatch $PROJ/OpenSetGait/meluxina/setup_env.sh        # build (skipped if the venv exists) + GPU check
# Base: the site module PyTorch/2.9.1-foss-2025a-CUDA-12.8.0-whl (same torch as siroco); a venv with
# --system-site-packages on top adds the remaining OpenGait dependencies from PyPI.
#SBATCH -A p201773
#SBATCH -p gpu
#SBATCH -q test
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH -t 00:30:00
#SBATCH -J setup_env
#SBATCH -o /project/home/p201773/jobs/log-setup_env-%j.out
set -eo pipefail
PROJ=/project/home/p201773
VENV="$PROJ/venv_opengait"
module load env/release/2025.1 2>/dev/null || true
module load PyTorch/2.9.1-foss-2025a-CUDA-12.8.0-whl
module list 2>&1
if [ ! -x "$VENV/bin/python" ]; then
    python -m venv --system-site-packages "$VENV"
    source "$VENV/bin/activate"
    export PIP_CACHE_DIR="$PROJ/.pip_cache"
    # Keep the module's torch/torchvision/numpy: without these constraints the latest kornia/timm pull a newer torch
    # (CUDA 13) from PyPI into the venv, which shadows the module and fails with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED.
    # The module has no torchvision: add the PyPI build for torch 2.9.1 (CUDA 12.8) without dependencies.
    pip install -q --no-deps torchvision==0.24.1
    python -c "import torch, torchvision, numpy; print(f'torch=={torch.__version__}\ntorchvision=={torchvision.__version__}\nnumpy=={numpy.__version__}')" \
        | sed 's/+.*//' > "$VENV/constraints.txt"
    cat "$VENV/constraints.txt"
    pip install -q -c "$VENV/constraints.txt" opencv-python-headless kornia==0.8.2 einops==0.8.1 timm==1.0.22 \
        scikit-learn==1.7.2 tensorboard==2.20.0 imageio matplotlib pyyaml tqdm scipy
    # tensorboard pinned: 2.22 ships protos generated with protobuf 6.33.6, newer than the module's runtime (6.31.1).
    rm -rf "$PIP_CACHE_DIR"
    pip list 2>/dev/null | grep -iE "^(torch|torchvision|numpy) "
fi
source "$VENV/bin/activate"
python - <<'PYEOF'
import importlib, sys, torch
print('python', sys.version.split()[0])
for m in ['torch', 'torchvision', 'numpy', 'cv2', 'kornia', 'einops', 'timm', 'sklearn', 'scipy', 'tensorboard', 'imageio', 'matplotlib', 'yaml', 'tqdm']:
    print(m, getattr(importlib.import_module(m), '__version__', 'ok'))
print('gpu available', torch.cuda.is_available(), 'devices', torch.cuda.device_count(), 'cuda', torch.version.cuda)
if torch.cuda.is_available():
    x = torch.randn(4, 1, 10, 64, 44, device='cuda')
    w = torch.nn.Conv3d(1, 8, 3, padding=1).cuda()
    with torch.autocast('cuda', dtype=torch.float16):
        print('conv3d fp16 ok', tuple(w(x).shape))
from torch.utils.tensorboard import SummaryWriter
print('tensorboard SummaryWriter ok')
PYEOF
# Import the whole OpenGait model zoo (catches python 3.13 / numpy / opencv incompatibilities before a training job)
(cd "$PROJ/OpenSetGait/opengait" && python -c "from modeling import models; print('opengait models import ok')")
echo SETUP_OK
