#!/usr/bin/env bash
#
# On the Colab VM, from the repo root: gradient-health diagnostics of the attention-grid models (fold 0).
#   Test A  run/colab_grad_health.py on the two trained checkpoints (morph_self, baseline): per-block gradient
#           error of float32 / float64-rerun / float64-CUDA / bf16 vs float64 PyTorch, gradient norms vs the
#           clip, pre-norm biases, InstanceNorm input variances
#   Test B  short trainings with train_eval.py --grad-log: the global gradient norm before clipping at every
#           step and how often the clip (5) fires, per arm: from scratch (HEALTH_EPOCHS_SCRATCH, default 10)
#           and warm-started from the trained checkpoint (HEALTH_EPOCHS_TRAINED, default 5); constant beta
#           (scratch 10 as at the start of the real run, warm-started: the checkpoint's own beta), 2 val cases
#           at the end only, no test
# Everything is printed (and saved in /content/health/); exits 0 once it has run, 1 only if a prerequisite
# (data, checkpoints, CUDA kernels) is missing, so `zsh run/colab-run.zsh cmd 'bash run/colab_health.sh' down`
# stops the session after a run but keeps it for a fix.
#
#   HEALTH_CK_MORPH=/content/grid_morph_self_fv_f0_best.pth   HEALTH_CK_BASE=/content/grid_baseline_fv_f0_best.pth
#   HEALTH_BATCHES=10   HEALTH_EPOCHS_SCRATCH=10   HEALTH_EPOCHS_TRAINED=5
#
set -uo pipefail
export PATH=/usr/local/bin:/usr/local/cuda/bin:$PATH
export DATA_DIR=${DATA_DIR:-/content/data/Task08_HepaticVessel}
export TASK=Task08_HepaticVessel
OUT=/content/health
CK_MORPH=${HEALTH_CK_MORPH:-/content/grid_morph_self_fv_f0_best.pth}
CK_BASE=${HEALTH_CK_BASE:-/content/grid_baseline_fv_f0_best.pth}
BATCHES=${HEALTH_BATCHES:-10}
EP_SCRATCH=${HEALTH_EPOCHS_SCRATCH:-10}
EP_TRAINED=${HEALTH_EPOCHS_TRAINED:-5}
mkdir -p "$OUT"
say() { echo "[health] $(date +%H:%M:%S) $*"; }

# prerequisites (exit 1: the session stays up for a fix)
ok=1
[ -f "$DATA_DIR/splits.pkl" ] || { say "no preprocessed data in $DATA_DIR: run 'zsh run/colab-run.zsh data' first"; ok=0; }
for f in "$CK_MORPH" "$CK_BASE"; do
    [ -f "$f" ] || { say "missing checkpoint $f (colab upload it, see the commands)"; ok=0; }
done
ext=$(python3 -c 'from networks import morph_cuda; print(morph_cuda._load_ext() is not None)' 2>&1 | tail -n 1)
[ "$ext" = True ] || { say "fused CUDA kernels not loaded ($ext): run 'zsh run/colab-run.zsh build' first"; ok=0; }
[ "$ok" = 1 ] || exit 1
say "$(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) | $(nproc) CPUs | torch $(python3 -c 'import torch; print(torch.__version__)')"

# ---- Test A
say "Test A: gradient health of the trained checkpoints, $BATCHES batches (~10 min)"
python3 -u run/colab_grad_health.py --batches "$BATCHES" "morph_self:$CK_MORPH" "baseline:$CK_BASE" 2>&1 \
    | tee "$OUT/test_a.txt"
say "Test A exit code ${PIPESTATUS[0]}"

# ---- Test B
say "Test B: gradient norm before clipping at every step (~20 min)"
for arm in morph_self baseline; do
    case $arm in
        morph_self) FLAGS="--morph-unet none --morph-attn --morph-attn-src self"; CK=$CK_MORPH ;;
        baseline)   FLAGS="--morph-unet none"; CK=$CK_BASE ;;
    esac
    for start in scratch trained; do
        if [ "$start" = scratch ]; then EP=$EP_SCRATCH; INIT=""; else EP=$EP_TRAINED; INIT="--finetune-from $CK"; fi
        TAG=gh_${arm}_${start}
        rm -f "$OUT/b_$TAG.csv"
        say "Test B: $TAG ($EP epochs)"
        python3 -u train_eval.py --tag "$TAG" $FLAGS --fold 0 --epochs "$EP" --patience 0 --val-cases 2 \
            --val-every 100000 --morph-beta-final 10 --grad-log "$OUT/b_$TAG.csv" --skip-test $INIT 2>&1 \
            | tee "$OUT/b_$TAG.log" \
            | grep --line-buffered -E "warm-started|epoch +[0-9]+/|grad norm before|trained [0-9]+ ep|Traceback|Error|rror"
        say "Test B: $TAG exit code ${PIPESTATUS[0]}"
    done
done

# ---- Test B summary over all steps
say "Test B summary (all steps of each run)"
python3 - "$OUT" <<'EOF'
import csv, glob, os, sys
def q(v, p):
    s = sorted(v)
    return s[min(len(s) - 1, int(p * len(s)))] if s else float("nan")
print(f"  {'run':26s}{'steps':>7s}{'median':>10s}{'p90':>10s}{'max':>10s}{'clipped':>9s}{'w/o pre-norm b: median':>24s}{'over clip':>10s}")
for path in sorted(glob.glob(os.path.join(sys.argv[1], "b_gh_*.csv"))):
    rows = list(csv.DictReader(open(path)))
    if not rows:
        continue
    t = [float(r["norm"]) for r in rows]
    w = [float(r["norm_without_prenorm_bias"]) for r in rows]
    c = sum(int(r["clipped"]) for r in rows)
    over = sum(x > 5.0 for x in w)
    name = os.path.basename(path)[2:-4]
    print(f"  {name:26s}{len(t):7d}{q(t, .5):10.3g}{q(t, .9):10.3g}{max(t):10.3g}{100 * c / len(t):8.0f}%"
          f"{q(w, .5):24.3g}{100 * over / len(w):9.0f}%")
EOF
(cd /content && python3 -m zipfile -c health.zip health) && say "all outputs: /content/health.zip"
say "done"
exit 0
