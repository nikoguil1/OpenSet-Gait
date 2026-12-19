#!/bin/bash
# OpenSet-Gait launcher for MeluXina (EuroHPC, LuxProvide; GPU node: 4 x A100-SXM4-40GB, 128 cores, 480 GB),
# modelled on lumi/run_lumi.sh and picasso/run_experiments.sh.
#
# Called from a job script in $PROJ/jobs that sets its own #SBATCH lines (-A p201773 -p gpu -q default|short|test,
# --gpus-per-node=4) and
#   export DATASET=SUSTech1K                 # Gait3D | GREW | SUSTech1K | SUSTech1K_pose (selects the archive below)
#   export CFG_FILE=configs/...yaml          # relative to the repository root
#   export PHASE=train                       # optional (default train)
#   export SMOKE=1                           # optional: 30 iterations, no test, save_name SMOKE_<name>, then delete it
#   bash $PROJ/OpenSetGait/meluxina/run_meluxina.sh
#
# - Environment: the site module PyTorch/2.9.1-foss-2025a-CUDA-12.8.0-whl plus the venv $VENV built on top of it by
#   meluxina/setup_env.sh (modules only exist on the compute nodes; the login nodes have internet, the GPU nodes
#   have no access to download.pytorch.org).
# - The dataset archive (project storage) is extracted at every job to the node local SSD ($LOCALSCRATCH, 1.8 TB),
#   falling back to /tmp (tmpfs, RAM) if the SSD is not writable. Nothing is extracted to /project (file quota).
# - Training resumes from the last checkpoint in output/<dataset>/<model>/<save_name>/checkpoints (if any).
# - The config may use the placeholder DATASET_ROOT in data_cfg.dataset_root.
set -eo pipefail
echo "NODELIST=${SLURM_NODELIST}  JOB=${SLURM_JOB_ID}  $(date '+%F %T')"

PROJ=/project/home/p201773
CODE_DIR="$PROJ/OpenSetGait"
VENV="$PROJ/venv_opengait"
PHASE="${PHASE:-train}"
DATASET="${DATASET:-SUSTech1K}"
case "$DATASET" in
    Gait3D)    DATASET_TAR="$PROJ/datasets/Gait3D/Gait3D-sils-64-44-pkl.tar.gz"; DATASET_NFILES=25309 ;;
    GREW)      DATASET_TAR="$PROJ/datasets/GREW/GREW-pkl.tar.gz"; DATASET_NFILES=126887 ;;
    SUSTech1K) DATASET_TAR="$PROJ/datasets/SUSTech1K/SUSTech1K-sils-pkl.tar.gz"; DATASET_NFILES=25239 ;;
    SUSTech1K_pose) DATASET_TAR="$PROJ/datasets/SUSTech1K/SUSTech1K-vitpose-limb4-pkl.tar.gz"; DATASET_NFILES=25239 ;;
    *) echo "Unknown DATASET=$DATASET"; exit 1 ;;
esac

# ---- Dataset on the node's local disk ----
# $LOCALSCRATCH = /mnt/tier0/project/<project> (docs.lxp.lu, managing_data), cleaned by the system when the job ends.
TIER0="${LOCALSCRATCH:-/mnt/tier0/project/p201773}"
if mkdir -p "$TIER0/$SLURM_JOB_ID" 2>/dev/null && [ -w "$TIER0/$SLURM_JOB_ID" ]; then
    LOCAL="$TIER0/$SLURM_JOB_ID"
else
    LOCAL="/tmp/$USER/$SLURM_JOB_ID"; mkdir -p "$LOCAL"
fi
trap 'rm -rf "$LOCAL"' EXIT
DATASET_ROOT="$LOCAL/$(basename "$DATASET_TAR" | sed -E 's/\.tar(\.gz)?$//')"
echo "Extracting $DATASET_TAR into $LOCAL ..."
if command -v pigz >/dev/null; then time tar -I pigz -xf "$DATASET_TAR" -C "$LOCAL/"; else time tar -xzf "$DATASET_TAR" -C "$LOCAL/"; fi
[ "$(find "$DATASET_ROOT" -type f | wc -l)" -eq "$DATASET_NFILES" ] || { echo "Extraction incomplete"; exit 1; }

cd "$CODE_DIR"
CFG_NAME=$(basename "$CFG_FILE")
JOB_CFG="$LOCAL/$CFG_NAME"
sed "s|DATASET_ROOT|$DATASET_ROOT|" "$CFG_FILE" > "$JOB_CFG"

# ---- Environment ----
module load env/release/2025.1 2>/dev/null || true
module load PyTorch/2.9.1-foss-2025a-CUDA-12.8.0-whl
source "$VENV/bin/activate"
export OMP_NUM_THREADS=8
export PYTHONUNBUFFERED=1
PY() { "$@"; }

N_GPUS="${SLURM_GPUS_ON_NODE:-4}"
echo "Detected $N_GPUS GPUs"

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
import os, sys, yaml
p, it = sys.argv[1], int(sys.argv[2]); c = yaml.safe_load(open(p))
c['trainer_cfg'].update(restore_hint=it, optimizer_reset=False, scheduler_reset=False, restore_ckpt_strict=True)
yaml.safe_dump(c, open(p, 'w'), sort_keys=False)
PYEOF
        echo "Resuming from $LAST_CKPT (iteration $RESTORE)"
    fi
fi
grep -n "dataset_root\|restore_hint\|save_name\|total_iter" "$JOB_CFG"

# ---- Run ----
echo "Running $PHASE with $CFG_FILE on $N_GPUS GPUs"
time PY python -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node "$N_GPUS" \
    opengait/main.py --cfgs "$JOB_CFG" --phase "$PHASE" --log_to_file

if [ "${SMOKE:-0}" = "1" ]; then
    rm -rf output/*/*/SMOKE_*
    echo "SMOKE_OK"
fi
echo "Done $(date '+%F %T')"
