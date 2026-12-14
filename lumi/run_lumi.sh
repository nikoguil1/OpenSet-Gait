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

PROJ=/scratch/project_465003871
CODE_DIR="$PROJ/OpenSetGait"
VENV="$PROJ/venv_opengait"
PHASE="${PHASE:-train}"
DATASET="${DATASET:-SUSTech1K}"
case "$DATASET" in
    SUSTech1K) DATASET_TAR="$PROJ/datasets/SUSTech1K/SUSTech1K-sils-pkl.tar.gz"; DATASET_NFILES=25239 ;;
    *) echo "Unknown DATASET=$DATASET"; exit 1 ;;
esac

# ---- Dataset in the node's /tmp ----
LOCAL="/tmp/$USER/$SLURM_JOB_ID"
mkdir -p "$LOCAL"
DATASET_ROOT="$LOCAL/$(basename "$DATASET_TAR" | sed -E 's/\.tar(\.gz)?$//')"
echo "Extracting $DATASET_TAR into $LOCAL ..."
time tar -xzf "$DATASET_TAR" -C "$LOCAL/"
[ "$(find "$DATASET_ROOT" -type f | wc -l)" -eq "$DATASET_NFILES" ] || { echo "Extraction incomplete"; exit 1; }

cd "$CODE_DIR"
CFG_NAME=$(basename "$CFG_FILE")
JOB_CFG="$LOCAL/$CFG_NAME"
sed "s|DATASET_ROOT|$DATASET_ROOT|" "$CFG_FILE" > "$JOB_CFG"

# ---- Environment ----
export MIOPEN_USER_DB_PATH="$LOCAL/miopen"        # per-job MIOpen cache (the default in $HOME is shared and can lock)
export MIOPEN_CUSTOM_CACHE_DIR="$MIOPEN_USER_DB_PATH"
mkdir -p "$MIOPEN_USER_DB_PATH"
export OMP_NUM_THREADS=7                            # 56 usable cores / 8 GCDs
export PYTHONUNBUFFERED=1
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3      # RCCL over the Slingshot interfaces (single node: shared memory)
source "$VENV/bin/activate"
PY() { "$@"; }

N_GPUS="${SLURM_GPUS_ON_NODE:-8}"
echo "Detected $N_GPUS GPUs (GCDs)"

if [ "${SMOKE:-0}" = "1" ]; then
    PY python - "$JOB_CFG" <<'PYEOF'
import sys, yaml
p = sys.argv[1]; c = yaml.safe_load(open(p))
c['trainer_cfg'].update(total_iter=30, log_iter=10, with_test=False, save_iter=100000,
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
yaml.safe_dump(c, open(p, 'w'), sort_keys=False)
PYEOF
        echo "Resuming from $LAST_CKPT (iteration $RESTORE)"
    fi
fi
grep -n "dataset_root\|restore_hint\|save_name\|total_iter" "$JOB_CFG"

# ---- Run ----
echo "Running $PHASE with $CFG_FILE on $N_GPUS GCDs"
time PY python -m torch.distributed.run --standalone --nnodes 1 --nproc_per_node "$N_GPUS" \
    opengait/main.py --cfgs "$JOB_CFG" --phase "$PHASE" --log_to_file

if [ "${SMOKE:-0}" = "1" ]; then
    rm -rf output/*/*/SMOKE_*
    echo "SMOKE_OK"
fi
rm -rf "$LOCAL"
echo "Done $(date '+%F %T')"
