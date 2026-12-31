#!/bin/bash
# OpenSet-Gait launcher for LUMI (EuroHPC, LUMI-G: 8 GCDs = 4 x MI250X per node, ROCm), modelled on picasso/run_experiments.sh.
#
# Called from a job script in $PROJ/jobs that sets its own #SBATCH lines and
#   export DATASET=SUSTech1K                 # selects the archive below
#   export CFG_FILE=configs/...yaml          # relative to the repository root
#   export PHASE=train                       # optional (default train)
#   export SMOKE=1                           # optional: 30 iterations, no test, save_name SMOKE_<name>, then delete it
#   bash $PROJ/OpenSetGait/lumi/run_lumi.sh
#
# - Runs with a plain venv ($VENV: Cray python 3.11 + PyTorch ROCm wheels, built once with lumi/setup_env.sh on the
#   login node). The LUMI PyTorch containers cannot be used through the EFP access (efp.lumi.csc.fi): singularity has no
#   setuid starter and user namespaces are disabled (max_user_namespaces = 0), on login and compute nodes alike.
# - The dataset archive (scratch) is extracted to the node's /tmp (RAM disk, no local disks on LUMI-G) at every job:
#   SUSTech1K is 1 GB, ~1 min; nothing is written to /flash.
# - Training resumes from the last checkpoint in output/<dataset>/<model>/<save_name>/checkpoints (if any).
# - The config may use the placeholder DATASET_ROOT in data_cfg.dataset_root.
set -eo pipefail
echo "NODELIST=${SLURM_NODELIST}  JOB=${SLURM_JOB_ID}  $(date '+%F %T')"

# ---- Runtime tuning (same block as ~/.bashrc on LUMI) ----
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=7200
export PYTHONUNBUFFERED=1
export PYTHONFAULTHANDLER=1
# ROCm: expandable_segments is not supported (warns, ignored), so it is not set.
# MIOpen re-searches conv kernels for every new BPE length without FAST: 4.8x slower.
export MIOPEN_FIND_MODE=FAST
export MIOPEN_USER_DB_PATH="/tmp/miopen-${USER}-${SLURM_JOB_ID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
export MIOPEN_LOG_LEVEL="${MIOPEN_LOG_LEVEL:-3}"

PROJ=/scratch/project_465003871
CODE_DIR="$PROJ/OpenSetGait"
VENV="$PROJ/venv_opengait"
PHASE="${PHASE:-train}"
DATASET="${DATASET:-SUSTech1K}"
case "$DATASET" in
    SUSTech1K) DATASET_TAR="$PROJ/datasets/SUSTech1K/SUSTech1K-sils-pkl.tar.gz"; DATASET_NFILES=25239 ;;
    Gait3D)    DATASET_TAR="$PROJ/datasets/Gait3D/Gait3D-sils-64-44-pkl.tar.gz"; DATASET_NFILES=25309 ;; # 8.7 GB extracted
    GREW)      DATASET_TAR="$PROJ/datasets/GREW/GREW-pkl.tar.gz"; DATASET_NFILES=126887 ;;              # 54 GB extracted (node RAM disk)
    CCPG)      DATASET_TAR="$PROJ/datasets/CCPG/ccpg-aligned-sils.tar.gz"; DATASET_NFILES=16365 ;;      # 6.8 GB extracted; 64x64 aligned sils (data_work/scripts/organize_ccpg_sils.py)
    *) echo "Unknown DATASET=$DATASET"; exit 1 ;;
esac

# ---- Dataset in the node's /tmp ----
LOCAL="/tmp/$USER/$SLURM_JOB_ID"
mkdir -p "$LOCAL"
DATASET_ROOT="$LOCAL/$(basename "$DATASET_TAR" | sed -E 's/\.tar(\.gz)?$//')"
echo "Extracting $DATASET_TAR into $LOCAL ..."
if command -v pigz >/dev/null; then time tar -I pigz -xf "$DATASET_TAR" -C "$LOCAL/"; else time tar -xzf "$DATASET_TAR" -C "$LOCAL/"; fi
[ "$(find "$DATASET_ROOT" -type f | wc -l)" -eq "$DATASET_NFILES" ] || { echo "Extraction incomplete"; exit 1; }

cd "$CODE_DIR"
CFG_NAME=$(basename "$CFG_FILE")
JOB_CFG="$LOCAL/$CFG_NAME"
sed "s|DATASET_ROOT|$DATASET_ROOT|" "$CFG_FILE" > "$JOB_CFG"

# ---- Environment ----
export OMP_NUM_THREADS=7                            # 56 usable cores / 8 GCDs
export PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3      # RCCL over the Slingshot interfaces (single node: shared memory)
source "$VENV/bin/activate"
PY() { "$@"; }

N_GPUS="${SLURM_GPUS_ON_NODE:-8}"
echo "Detected $N_GPUS GPUs (GCDs); MIOPEN_FIND_MODE=${MIOPEN_FIND_MODE:-<MIOpen default>}"

if [ "${SMOKE:-0}" = "1" ]; then
    PY python - "$JOB_CFG" <<'PYEOF'
import os, sys, yaml
p = sys.argv[1]; c = yaml.safe_load(open(p))
c['trainer_cfg'].update(total_iter=int(os.environ.get('SMOKE_ITERS', 30)), log_iter=10, with_test=False, save_iter=100000,
                        save_name='SMOKE_' + c['trainer_cfg']['save_name'])
yaml.safe_dump(c, open(p, 'w'), sort_keys=False)
PYEOF
elif [ "$PHASE" = "train" ]; then
    SAVE_NAME=$(awk '/^trainer_cfg:/{t=1} t && /^  save_name:/{print $2; exit}' "$JOB_CFG")
    LAST_CKPT=$(ls output/*/*/"$SAVE_NAME"/checkpoints/"$SAVE_NAME"-*.pt 2>/dev/null \
                | awk -F- '{n=$NF; sub(/\.pt$/,"",n); print n+0, $0}' | sort -n | tail -1 | cut -d' ' -f2- || true)
    if [ -n "$LAST_CKPT" ]; then
        RESTORE=$((10#$(basename "$LAST_CKPT" .pt | sed 's/.*-//')))
        PY python - "$JOB_CFG" "$RESTORE" <<'PYEOF'
import sys, yaml
p, it = sys.argv[1], int(sys.argv[2]); c = yaml.safe_load(open(p))
c['trainer_cfg'].update(restore_hint=it, optimizer_reset=False, scheduler_reset=False, restore_ckpt_strict=True)
# OpenRatioLoss memory bank: not saved in checkpoints and its call counter restarts at 0, so shift bank_start_iter by
# the restored iteration, and wait at least one visit period (num_classes / identities per batch) for the bank to refill
for l in c.get('loss_cfg', []):
    if l.get('memory_bank') and l.get('bank_start_iter', 0):
        refill = -(-int(l['num_classes']) // int(c['trainer_cfg']['sampler']['batch_size'][0]))
        l['bank_start_iter'] = max(int(l['bank_start_iter']) - it, refill)
        print(f"OpenRatioLoss bank_start_iter -> {l['bank_start_iter']} (resume at {it}, refill {refill})")
yaml.safe_dump(c, open(p, 'w'), sort_keys=False)
PYEOF
        echo "Resuming from $LAST_CKPT (iteration $RESTORE)"
    fi
fi
grep -n "dataset_root\|restore_hint\|save_name\|total_iter" "$JOB_CFG"

# ---- cudnn.deterministic ----
# opengait's init_seeds() sets torch.backends.cudnn.deterministic=True. On ROCm this restricts MIOpen to deterministic
# solvers, and the backward of the P3D 2D convolutions falls back to naive_conv_*: 85 % of GPU time, 2.9 s/it for
# DeepGaitV2-B16x8 30f vs 0.24 s/it with deterministic=False (profiling 2026-12-18). CUDNN_DETERMINISTIC=0 (default here)
# runs main.py through a wrapper that sets deterministic=False after init_seeds() and keeps benchmark=False
# (benchmark=True makes MIOpen search kernels for > 30 min). CUDNN_DETERMINISTIC=1 runs main.py unchanged.
MAIN="opengait/main.py"
if [ "${CUDNN_DETERMINISTIC:-0}" = "0" ]; then
    MAIN="$LOCAL/main_nondet.py"
    cat > "$MAIN" <<'PYEOF'
import os, sys, runpy
sys.path.insert(0, os.path.join(os.getcwd(), 'opengait'))
import torch, utils
_init_seeds = utils.init_seeds
def init_seeds(seed=0, cuda_deterministic=True):
    _init_seeds(seed, cuda_deterministic)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = False
utils.init_seeds = init_seeds
sys.argv[0] = 'opengait/main.py'
runpy.run_path('opengait/main.py', run_name='__main__')
PYEOF
fi
echo "CUDNN_DETERMINISTIC=${CUDNN_DETERMINISTIC:-0} -> $MAIN"

# ---- Run ----
echo "Running $PHASE with $CFG_FILE on $N_GPUS GCDs"
time PY python -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node "$N_GPUS" \
    "$MAIN" --cfgs "$JOB_CFG" --phase "$PHASE" --log_to_file

if [ "${SMOKE:-0}" = "1" ]; then
    rm -rf output/*/*/SMOKE_*
    echo "SMOKE_OK"
fi
rm -rf "$LOCAL" # dataset lives in the node RAM disk
echo "Done $(date '+%F %T')"
