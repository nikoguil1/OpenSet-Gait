#!/bin/bash
# Build (once, on the LUMI login node, which has internet) the venv used by lumi/run_lumi.sh, then check it.
# Cray python 3.11 + the official PyTorch ROCm 6.3 wheels (the system ROCm is 6.3.4). The LUMI PyTorch containers are not
# usable through the EFP access (singularity without setuid starter, user namespaces disabled).
#   bash lumi/setup_env.sh          # build (skipped if the venv exists)
#   bash lumi/setup_env.sh check    # GPU check, to run inside a GPU job
set -eo pipefail
PROJ=/scratch/project_465003871
VENV="$PROJ/venv_opengait"
if [ "$1" != "check" ] && [ ! -x "$VENV/bin/python" ]; then
    /opt/cray/pe/python/3.11.7/bin/python3 -m venv "$VENV"
    source "$VENV/bin/activate"
    pip install --no-cache-dir -q --upgrade pip
    pip install --no-cache-dir torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/rocm6.3
    pip install --no-cache-dir "numpy<2.3" opencv-python-headless kornia einops timm scikit-learn tensorboard imageio \
        matplotlib pyyaml tqdm scipy
fi
source "$VENV/bin/activate"
python - <<'PYEOF'
import importlib, torch
for m in ['torch', 'torchvision', 'numpy', 'cv2', 'kornia', 'einops', 'timm', 'sklearn', 'scipy', 'tensorboard', 'imageio', 'matplotlib', 'yaml', 'tqdm']:
    print(m, getattr(importlib.import_module(m), '__version__', 'ok'))
print('gpu available', torch.cuda.is_available(), 'devices', torch.cuda.device_count(), 'hip', torch.version.hip)
if torch.cuda.is_available():
    x = torch.randn(4, 1, 10, 64, 44, device='cuda')
    w = torch.nn.Conv3d(1, 8, 3, padding=1).cuda()
    with torch.autocast('cuda', dtype=torch.float16):
        print('conv3d fp16 ok', tuple(w(x).shape))
PYEOF
echo SETUP_OK
