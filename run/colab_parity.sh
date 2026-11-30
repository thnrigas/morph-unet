#!/usr/bin/env bash
#
# On the Colab VM, from the repo root: same checkpoint, same test set, with vs without the fused kernels.
# The best checkpoint of PARITY_TAG (default timing_attn_cu, written by colab_timing.sh) is evaluated twice with
# train_eval.py --test-only --fast-eval (Dice/precision/recall): once with the CUDA kernels, once with the original
# PyTorch code (MORPH_NO_CUDA=1). No training noise here, so the per-case Dice must agree.
# --num-workers 1 keeps the case order identical in both runs (the score JSON lists cases without names).
# Runs at the end of colab_timing.sh, or alone via `zsh run/colab-run.zsh parity`. Output: /content/timing/parity/
#
set -u
export PATH=/usr/local/bin:/usr/local/cuda/bin:$PATH
export DATA_DIR=/content/data/Task08_HepaticVessel
export TASK=Task08_HepaticVessel
TAG=${PARITY_TAG:-timing_attn_cu}
FLAGS=${PARITY_FLAGS:---morph-unet none --morph-attn --morph-k 3}
RES=results/$TASK
OUT=${PARITY_OUT:-/content/timing/parity}
mkdir -p "$OUT"
if [ ! -f "$RES/${TAG}_f0_best.pth" ] && [ ! -f "$RES/${TAG}_f0_last.pth" ]; then
    echo "[parity] no checkpoint $RES/${TAG}_f0_best.pth: run the timing first"
    exit 1
fi

for mode in cuda pytorch; do
    prefix=""
    [ "$mode" = pytorch ] && prefix="MORPH_NO_CUDA=1"
    echo "[parity] $(date +%H:%M:%S) test set, checkpoint $TAG, $mode"
    start=$(date +%s)
    env $prefix python3 -u train_eval.py --tag "$TAG" $FLAGS --test-only --fast-eval --num-workers 1 \
        > "$OUT/test_$mode.log" 2>&1
    rc=$?
    echo "[parity]   $mode: exit $rc after $(( $(date +%s) - start )) s"
    if [ $rc -ne 0 ]; then
        tail -n 20 "$OUT/test_$mode.log"
        exit 1
    fi
    cp "$RES/${TAG}_f0_scores.json" "$OUT/scores_$mode.json"
done

python3 - "$OUT/scores_cuda.json" "$OUT/scores_pytorch.json" <<'EOF' | tee "$OUT/parity.txt"
import json, math, sys

ra, rb = (json.load(open(p))["results"] for p in sys.argv[1:3])
A, B = ra["all"], rb["all"]
print(f"same checkpoint, test set: {len(A)} cases with CUDA | {len(B)} with PyTorch")
for lab in sorted(ra["mean"]):
    ma, mb = ra["mean"][lab]["Dice"], rb["mean"][lab]["Dice"]
    d = []
    for a, b in zip(A, B):
        if lab in a and lab in b:
            x, y = a[lab]["Dice"], b[lab]["Dice"]
            if x is not None and y is not None and not (math.isnan(x) or math.isnan(y)):
                d.append(abs(x - y))
    line = f"  label {lab}: mean Dice CUDA {ma:.6f} | PyTorch {mb:.6f} | |diff| {abs(ma - mb):.1e}"
    if d:
        line += (f";  per case: max |diff| {max(d):.1e}, mean {sum(d) / len(d):.1e}, "
                 f"cases with |diff| > 1e-3: {sum(v > 1e-3 for v in d)}/{len(d)}")
    print(line)
EOF
echo "[parity] $(date +%H:%M:%S) PARITY DONE"
