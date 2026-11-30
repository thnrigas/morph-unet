#!/usr/bin/env bash
#
# On the Colab VM, from the repo root: download + preprocess MSD Task08_HepaticVessel into /content/data, OUTSIDE the
# repo, so a later `colab-run.zsh up` (which recreates /content/morph-unet) keeps it. Safe to re-run: it skips what
# is already done. Started detached by `zsh run/colab-run.zsh data`; log: /content/prep.log.
#
set -euo pipefail
export PATH=/usr/local/bin:$PATH
REPO=$(pwd)
DATA=/content/data
HV=$DATA/Task08_HepaticVessel
mkdir -p "$DATA"

echo "[data] $(date +%H:%M:%S) python deps"
python3 -m pip install -q medpy nibabel SimpleITK batchgenerators==0.21

if [ -f "$HV/splits.pkl" ]; then
    echo "[data] already preprocessed"
else
    if [ ! -f "$DATA/.hv_extracted" ]; then             # marker: written only after a complete extraction
        echo "[data] $(date +%H:%M:%S) downloading Task08_HepaticVessel.tar (public MSD bucket)"
        cd "$DATA"
        curl -sS -O https://msd-for-monai.s3-us-west-2.amazonaws.com/Task08_HepaticVessel.tar
        echo "[data] $(date +%H:%M:%S) extracting"
        tar -xf Task08_HepaticVessel.tar
        rm Task08_HepaticVessel.tar
        touch "$DATA/.hv_extracted"
        cd "$REPO"
    fi
    echo "[data] $(date +%H:%M:%S) preprocessing ($(nproc) CPUs)"
    DATA_DIR=$HV TASK=Task08_HepaticVessel python3 run_preprocessing.py
fi
echo "[data] $(date +%H:%M:%S) DATA READY: $(ls "$HV/preprocessed" | wc -l) preprocessed cases in $HV"
