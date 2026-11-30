#!/usr/bin/env bash
#
# On the Colab VM, from the repo root: the HepaticVessel wall-clock comparison, TIMING_EPOCHS (default 3) epochs each
# with the real data loader, batch size and validation (every 3rd epoch) of train_eval.py:
#   timing_unet      plain U-Net (--morph-unet none): the floor, same data pipeline, no morphology
#   timing_attn_cu   morph attention with the fused CUDA kernels
#   timing_attn_pt   morph attention with the original PyTorch code (MORPH_NO_CUDA=1)
# Each run is stopped right after it prints "trained N ep in ... (s/ep)", so the slow test-set evaluation is skipped.
# Then: the CUDA and PyTorch training curves side by side, and run/colab_parity.sh (timing_attn_cu's checkpoint on the
# test set, with vs without the kernels; TIMING_PARITY=0 skips it).
# Started detached by `zsh run/colab-run.zsh timing`; log: /content/timing.log; per-run logs + summary: /content/timing/
#
set -u
set -m                                   # job control: every run gets its own process group (data-loader workers too)
export PATH=/usr/local/bin:/usr/local/cuda/bin:$PATH
export DATA_DIR=/content/data/Task08_HepaticVessel
export TASK=Task08_HepaticVessel
EPOCHS=${TIMING_EPOCHS:-3}
OUT=/content/timing
mkdir -p "$OUT"
SUMMARY=$OUT/summary.txt
if [ ! -f "$DATA_DIR/splits.pkl" ]; then
    echo "[timing] no preprocessed data in $DATA_DIR: run 'zsh run/colab-run.zsh data' first"
    exit 1
fi

{
    echo "HepaticVessel timing, $EPOCHS epochs per run, $(date '+%Y-%m-%d %H:%M')"
    echo "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) | $(nproc) CPUs | torch $(python3 -c 'import torch; print(torch.__version__)')"
} | tee "$SUMMARY"

one() {                                  # one <tag> <env prefix or ""> <train_eval.py model flags...>
    local tag=$1 prefix=$2
    shift 2
    local log=$OUT/$tag.log
    echo "[timing] $(date +%H:%M:%S) $tag: started" | tee -a "$SUMMARY"
    nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits -l 2 > "$OUT/${tag}_gpu.csv" 2>&1 &
    local smi=$!
    env $prefix python3 -u train_eval.py --tag "$tag" --epochs "$EPOCHS" --fast-eval "$@" > "$log" 2>&1 &
    local pid=$!
    while kill -0 "$pid" 2>/dev/null && ! grep -q "] trained " "$log"; do sleep 5; done
    kill -TERM -- "-$pid" 2>/dev/null     # skip the test-set evaluation (the timing line is already written)
    wait "$pid" 2>/dev/null
    kill "$smi" 2>/dev/null
    if grep -q "] trained " "$log"; then
        grep -h "] trained " "$log" | tee -a "$SUMMARY"
        grep -E "^epoch " "$log" | sed 's/^/  /' | tee -a "$SUMMARY"
        awk -F', *' 'NR > 10 { u += $1; if ($2 > m) m = $2; n++ }
                     END { if (n) printf "  GPU utilization %.0f%% (mean), peak memory %.1f GB\n", u / n, m / 1024 }' \
            "$OUT/${tag}_gpu.csv" | tee -a "$SUMMARY"
    else
        echo "  $tag FAILED, last lines of $log:" | tee -a "$SUMMARY"
        tail -n 15 "$log" | tee -a "$SUMMARY"
    fi
}

one timing_unet    ""               --morph-unet none
one timing_attn_cu ""               --morph-unet none --morph-attn --morph-k 3
one timing_attn_pt "MORPH_NO_CUDA=1" --morph-unet none --morph-attn --morph-k 3

# training curves side by side (close, not identical: bf16 autocast, nondeterministic atomics, data-loader workers)
python3 - "$OUT/timing_attn_cu.log" "$OUT/timing_attn_pt.log" <<'EOF' | tee -a "$SUMMARY"
import re, sys

def curve(path):
    d = {}
    try:
        for line in open(path):
            m = re.match(r"epoch\s+(\d+)/\d+\s+train=(-?[\d.]+)(?:\s+val_fgDice=(-?[\d.]+))?", line)
            if m:
                d[int(m[1])] = (float(m[2]), float(m[3]) if m[3] else None)
    except OSError:
        pass
    return d

cu, pt = curve(sys.argv[1]), curve(sys.argv[2])
fmt = lambda v: f"{v:.4f}" if v is not None else "   -  "
print("\nmorph attention per epoch, CUDA vs PyTorch (expect close, not identical)")
print("  epoch | train loss CUDA  PyTorch   diff | val fg-Dice CUDA  PyTorch")
for e in sorted(set(cu) | set(pt)):
    tc, vc = cu.get(e, (None, None))
    tp, vp = pt.get(e, (None, None))
    diff = f"{tc - tp:+.4f}" if tc is not None and tp is not None else "   -   "
    print(f"  {e:5d} |           {fmt(tc)}   {fmt(tp)} {diff} |             {fmt(vc)}   {fmt(vp)}")
EOF

# same checkpoint, test set, with vs without the kernels (TIMING_PARITY=0 skips it)
if [ "${TIMING_PARITY:-1}" != 0 ]; then
    echo | tee -a "$SUMMARY"
    bash run/colab_parity.sh 2>&1 | tee -a "$SUMMARY"
fi
echo "[timing] $(date +%H:%M:%S) TIMING DONE" | tee -a "$SUMMARY"
