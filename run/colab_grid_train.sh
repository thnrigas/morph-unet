#!/usr/bin/env bash
#
# On the Colab VM, from the repo root: one attention-grid arm on MSD Task08, fold 0, as scripts/attn_grid.sh runs it,
# on the fused CUDA kernels: training (GRID_EPOCHS, default 300) and then the test-set inference with the full
# metrics (Dice, HD95/ASSD in mm, NSD 3 mm). Every output line is time-stamped into /content/grid/<tag>.log;
# train_eval.py saves <tag>_f0_last.pth every epoch and <tag>_f0_best.pth on every val improvement, then the learning
# curve (<tag>_f0_train.json) and the test scores (<tag>_f0_scores.json), all in results/Task08_HepaticVessel/.
# Resumes from <tag>_f0_last.pth when it exists (a new session after `zsh run/colab-run.zsh grid-restore`).
#
# Started inside the Colab kernel by `zsh run/colab-run.zsh grid` (a busy kernel keeps the session alive and the run
# does not depend on the ssh connection); `zsh run/colab-run.zsh grid-sync` mirrors every output to the Mac.
#
#   GRID_ARM=morph_self     baseline | morph_self | morph_cross | lin_self | lin_cross (scripts/attn_grid.sh's arms)
#   GRID_EPOCHS=300         maximum epochs
#   GRID_PATIENCE=50        early-stopping patience in epochs (since the last val improvement), 0 = none
#   GRID_VAL_CASES=         validation volumes: empty = config.py's 15 (no tag suffix), 0 = all (~61, tag "_fv")
#   GRID_PARITY=1           then the same best checkpoint on the test set with the CUDA kernels and with the original
#                           PyTorch code (MORPH_NO_CUDA=1), per-case Dice compared -> /content/grid/<tag>_parity.txt,
#                           and forward + backward of the trained model on one real batch, CUDA vs PyTorch, in
#                           float64 / float32 / bf16 -> /content/grid/<tag>_grad_parity.txt
#
set -uo pipefail
export PATH=/usr/local/bin:/usr/local/cuda/bin:$PATH
export DATA_DIR=${DATA_DIR:-/content/data/Task08_HepaticVessel}
export TASK=Task08_HepaticVessel
ARM=${GRID_ARM:-morph_self}
EPOCHS=${GRID_EPOCHS:-300}
PATIENCE=${GRID_PATIENCE:-50}
VAL_CASES=${GRID_VAL_CASES:-}
[ "$VAL_CASES" = default ] && VAL_CASES=""          # colab-run.zsh passes "default" for "not set"
SUFFIX=""
EXTRA=""
if [ -n "$VAL_CASES" ]; then
    if [ "$VAL_CASES" = 0 ]; then SUFFIX="_fv"; else SUFFIX="_v$VAL_CASES"; fi
    EXTRA="--val-cases $VAL_CASES"
fi
case "$ARM" in
    baseline)    FLAGS="--morph-unet none" ;;
    morph_self)  FLAGS="--morph-unet none --morph-attn --morph-attn-src self" ;;
    morph_cross) FLAGS="--morph-unet none --morph-attn --morph-attn-src cross" ;;
    lin_self)    FLAGS="--morph-unet none --lin-attn --lin-attn-heads 4 --lin-attn-gamma-init 0.5 --lin-attn-src self" ;;
    lin_cross)   FLAGS="--morph-unet none --lin-attn --lin-attn-heads 4 --lin-attn-gamma-init 0.5 --lin-attn-src cross" ;;
    *)           echo "[grid] unknown GRID_ARM=$ARM"; exit 1 ;;
esac
TAG=grid_${ARM}${SUFFIX}
RES=results/$TASK
OUT=/content/grid
mkdir -p "$OUT" "$RES"
LOG=$OUT/$TAG.log
STATUS=$OUT/$TAG.status

stamp() { while IFS= read -r line; do printf '%(%Y-%m-%d %H:%M:%S)T %s\n' -1 "$line"; done; }

# already finished (e.g. restored into a new session by colab-run.zsh grid-restore): nothing to redo
if [ -f "$RES/${TAG}_f0_scores.json" ] && grep -q '^DONE' "$STATUS" 2> /dev/null; then
    echo "[grid] $TAG is already done ($(cat "$STATUS")): skipped" | stamp | tee -a "$LOG"
    exit 0
fi

if [ ! -f "$DATA_DIR/splits.pkl" ]; then
    echo "[grid] no preprocessed data in $DATA_DIR: run 'zsh run/colab-run.zsh data' first" | stamp | tee -a "$LOG"
    echo "FAILED no data" > "$STATUS"
    exit 1
fi
RESUME=""
[ -f "$RES/${TAG}_f0_last.pth" ] && RESUME="--resume"

{
    echo "[grid] $TAG, fold 0: up to $EPOCHS epochs, patience $PATIENCE, val cases ${VAL_CASES:-config (15)}${RESUME:+, resuming from ${TAG}_f0_last.pth}"
    echo "[grid] $(nvidia-smi --query-gpu=name,memory.total --format=csv,noheader) | $(nproc) CPUs | torch $(python3 -c 'import torch; print(torch.__version__)')"
    echo "[grid] fused CUDA kernels loaded: $(python3 -c 'from networks import morph_cuda; print(morph_cuda._load_ext() is not None)' 2>&1 | tail -n 1)"
    echo "[grid] python3 -u train_eval.py --tag $TAG $FLAGS --fold 0 --epochs $EPOCHS --patience $PATIENCE $EXTRA $RESUME"
} | stamp | tee -a "$LOG"
echo "RUNNING since $(date '+%Y-%m-%d %H:%M:%S')" > "$STATUS"
T0=$(date +%s)
python3 -u train_eval.py --tag "$TAG" $FLAGS --fold 0 --epochs "$EPOCHS" --patience "$PATIENCE" $EXTRA $RESUME \
    2>&1 | stamp | tee -a "$LOG"
RC=${PIPESTATUS[0]}
T1=$(date +%s)

# timing + results summary (also in the log)
python3 - "$LOG" "$RES/${TAG}_f0_train.json" "$RES/${TAG}_f0_scores.json" "$T0" "$T1" "$RC" <<'EOF' | stamp | tee -a "$LOG"
import datetime as dt, json, os, sys

log, trj, scj = sys.argv[1:4]
t0, t1, rc = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
ts = lambda line: dt.datetime.strptime(line[:19], "%Y-%m-%d %H:%M:%S").timestamp()
t_trained = t_scores = None
for line in open(log):
    if "] trained " in line:
        t_trained = ts(line)
    if "mean scores written" in line:
        t_scores = ts(line)
print(f"[grid] ===== summary (exit code {rc}) =====")
print(f"[grid] wall clock of this session's run: {(t1 - t0) / 3600:.2f} h (startup + training + test)")
if os.path.exists(trj):
    tr = json.load(open(trj))
    print(f"[grid] training: {tr['stopped_epoch']}/{tr['max_epochs']} epochs, {tr['seconds'] / 3600:.2f} h this session, "
          f"{tr['sec_per_epoch']} s/epoch, best val fg-Dice {tr['best_fg_dice']} @ epoch {tr['best_epoch']}")
if t_trained and t_scores:
    print(f"[grid] test-set inference + metrics: {(t_scores - t_trained) / 60:.1f} min")
if os.path.exists(scj):
    for label, d in json.load(open(scj))["results"]["mean"].items():
        print(f"[grid] test {label}: " + ", ".join(f"{k} {v:.4f}" for k, v in d.items() if isinstance(v, (int, float))))
EOF
# same checkpoint, CUDA vs PyTorch on the test set (Dice only, --num-workers 1 for an identical case order). That
# writes the fast-eval scores over <tag>_f0_scores.json, so the full-metric scores are kept aside and put back.
if [ "$RC" = 0 ] && [ "${GRID_PARITY:-1}" != 0 ] && [[ "$ARM" == morph_* ]]; then
    echo "[grid] parity: best checkpoint on the test set, CUDA kernels vs original PyTorch code" | stamp | tee -a "$LOG"
    SC=$RES/${TAG}_f0_scores.json
    cp "$SC" "$SC.full"
    env -u MORPH_NO_CUDA PARITY_TAG=$TAG PARITY_FLAGS="$FLAGS" PARITY_OUT=$OUT/${TAG}_parity bash run/colab_parity.sh 2>&1 | stamp | tee -a "$LOG"
    cp "$OUT/${TAG}_parity/parity.txt" "$OUT/${TAG}_parity.txt" 2> /dev/null
    mv -f "$SC.full" "$SC"
    # forward + backward of the trained model on one real batch, CUDA vs PyTorch
    echo "[grid] gradient parity: trained model, one real batch, CUDA vs PyTorch" | stamp | tee -a "$LOG"
    env -u MORPH_NO_CUDA python3 -u run/colab_grad_parity.py "$TAG" "${ARM#morph_}" 2>&1 \
        | tee "$OUT/${TAG}_grad_parity.txt" | stamp | tee -a "$LOG"
fi
if [ "$RC" = 0 ]; then echo "DONE $(date '+%Y-%m-%d %H:%M:%S')" > "$STATUS"; else echo "FAILED exit $RC $(date '+%Y-%m-%d %H:%M:%S')" > "$STATUS"; fi
exit "$RC"
