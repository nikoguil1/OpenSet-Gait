#!/bin/bash
# DeepV2-B8x16-OP and then DeepV2-B8x16-OR on CASIA-B (siroco, 4 GPUs, 60k each, same recipe as the noOSL checkpoint).
# OR starts only if OP finished cleanly (exit 0 and 60k checkpoint written).
cd /home/nico/gait/OpenSet-Gait
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OPENSET_JOBS=8   # open-set splits of the 10k tests in parallel (identical results)
mkdir -p logs_casiab
for V in OpenPair_v2a OpenRatio; do
    CFG=configs/deepgaitv2/DeepGaitV2_casiab_${V}_B8x16.yaml
    NAME=DeepGaitV2_CASIAB_${V}_B8x16
    LOG=logs_casiab/train_${NAME}_$(date +%Y%m%d_%H%M).log
    echo "[$(date '+%F %T')] START $NAME -> $LOG"
    ./.venv/bin/torchrun --nproc_per_node=4 --master_port=29651 opengait/main.py --cfgs $CFG --phase train > $LOG 2>&1
    RC=$?
    CK=output/CASIA-B/DeepGaitV2/$NAME/checkpoints/$NAME-60000.pt
    echo "[$(date '+%F %T')] END $NAME exit=$RC ckpt60k=$([ -f $CK ] && echo yes || echo no)"
    if [ $RC -ne 0 ] || [ ! -f $CK ]; then echo "ABORT: $NAME failed, not starting the next run"; exit 1; fi
done
echo "ALL DONE"
