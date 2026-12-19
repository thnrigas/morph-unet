#!/usr/bin/env bash
#
# Skip-attention grid on MSD Task08: baseline + {linear, morph} x {cross, self}, 5 folds.
# =========================================================================================
# All arms share the residual U-Net backbone (--morph-unet none) and the config.py defaults
# (patch 128, batch 12, val-batch 4, seed 42; see the settings below). Only the skip gate differs:
#
#   grid_baseline     no gate
#   grid_lin_cross    linear attention, query = upsampled decoder feature, gamma0 = 0.5
#   grid_lin_self     linear attention, query = the skip itself,          gamma0 = 0.5
#   grid_morph_self   2*sigmoid(W[tophat(x); bothat(x)]) * x, identity init, k = 3
#   grid_morph_cross  2*sigmoid(W[tophat(g); bothat(g)]) * x, identity init, k = 3 (g = decoder)
#   grid_morph_ctx    2*sigmoid(psi(relu(W_h[tophat(x); bothat(x)] + W_g g + b))) * x, hidden width F = C,
#                     psi = 0 at init (identity), k = 3: the Attention-U-Net-style morph cross gate.
#                     Not in the default set: select it with ARMS, e.g. ARMS="morph_ctx" or
#                     ARMS="baseline morph_self morph_ctx" (finished runs are skipped)
#   grid_morph_ctxlin 2*sigmoid(W_h[tophat(x); bothat(x)] + W_g g + b) * x, one 1x1 conv, zero at init, k = 3:
#                     morph_self plus a linear decoder term (ctx without the hidden layer). Also selected
#                     only with ARMS, e.g. ARMS="baseline morph_self morph_ctxlin"
#
# The morph gates use the fixed morphology (neutral border padding, reflected SE): the defaults.
#
# Usage (inside tmux, with `conda activate morph-unet`, from anywhere):
#   bash scripts/attn_grid.sh smoke <gpu-id>    # 3 epochs, fold 0. ctx runs focused CUDA tests first and skips test-set scoring
#   bash scripts/attn_grid.sh quick-smoke <gpu-id> # 50 updates, fold 0, validation only
#   bash scripts/attn_grid.sh grid  <gpu-id>    # 5 arms x 5 folds, fold by fold; full metrics
#   bash scripts/attn_grid.sh status            # which runs are done / partial / missing
#
# <gpu-id> is the nvidia-smi index of ONE free GPU (one GPU per student). The script refuses a GPU
# with a compute process or more than 1 GB in use; FORCE=1 overrides that check.
#
# The grid is restartable: a run whose _scores.json exists is skipped, an interrupted run continues
# from its _last.pth (--resume), and a failed run is retried (up to MAX_TRIES attempts), then
# reported, and the grid moves on.
# Logs: logs/attn_grid/<tag>_f<fold>.log (one per run).
#
# Settings (environment variables):
#   PATIENCE=100     early-stopping patience in epochs (default: config.py, 30)
#   MIN_FREE_GB=5    a run starts only with at least this much free space on the results disk
#   MAX_TRIES=3      attempts per run; each waits for disk space and a free GPU first
#   POLL=300         seconds between checks while waiting
#   MORPH_NO_CKPT=1  morph arms train without gradient checkpointing (identical maths, faster, more
#                    VRAM); if such an attempt fails (e.g. out of memory), the run's next tries go
#                    back to checkpointing. With the fused CUDA kernels the morph gate does not
#                    checkpoint anyway (MORPH_FORCE_CKPT=1 forces it)
#   MORPH_NO_CUDA=1  the morph ops use the PyTorch reference instead of the fused CUDA kernels
#                    (networks/morph_cuda.py). The two agree to ~1e-6 but are not bit-identical: keep
#                    one backend for all arms of a comparison (each run prints which one it got)
#   ARMS="baseline morph_self"   run only these arms (names without "grid_"; default: the first five
#                    above, i.e. every arm except morph_ctx and morph_ctxlin)
#   GATE_DIAG_EVERY=50   ctx diagnostics before the first update (epoch 0) and every 50 steps
#                    (--gate-diag-every; default 0 = off). Passed to morph_ctx and morph_ctxlin only, in smoke and
#                    grid; not in the tags, since only the logging changes. One row per epoch and level in
#                    results/<task>/<tag>_f<fold>_gate_diag.csv (utilities/gate_train_diag.py)
#   GATE_DIAG_PIXELS=256 positions per image and level (Task08: 128 uniform, up to 64 per foreground class)
#   DRY=1            smoke / grid only print the train_eval.py commands they would run: no GPU check, no
#                    training, no fold means or comparison
#   SEED=1           passed as --seed; adds "_s1" to the tags (default: no flag, seed 42, no suffix)
#   VAL_CASES=0      passed as --val-cases (0 = all validation volumes); adds "_fv" (0) or "_v<N>"
#                    to the tags (default: no flag, config.py's 15, no suffix)
#   LAYOUT=axial     train and test on the axial data (data/<task>/preprocessed_axial, made once by
#                    `LAYOUT=axial python3 run_preprocessing.py`); adds "_ax" to the tags
#                    (default: the original x, y, z data, no suffix)
#   PATCH=512        passed as --patch-size; adds "_p<PATCH>" to the tags (default: config.py, 128)
#   BATCH=2          passed as --batch-size; adds "_b<BATCH>" to the tags (default: config.py, 12)
#   VAL_BATCH=2      passed as --val-batch; not in the tags, it changes no result (default: 4)
#   VAL_METRIC=case  passed as --val-metric: select the checkpoint (and drive the LR plateau and early
#                    stopping) on the per-case mean validation Dice, every case weighted equally as in
#                    the test set; adds "_pc" to the tags (default: global pooled Dice, no suffix)
#   ELASTIC=0        passed as --no-elastic: training augmentation without the elastic deformation
#                    (as nnU-Net); adds "_ne" to the tags (default: elastic on, no suffix)
# LAYOUT, PATCH, BATCH, SEED, VAL_CASES, VAL_METRIC and ELASTIC are part of the tag, so such runs never collide with the
# seed-42 grid; PATIENCE is not (the patience-100 runs continued the patience-30 ones under the same
# tags). The smoke mode takes the same variables (tags smoke_<arm><suffix>). Examples:
#   ARMS="baseline morph_self" SEED=1 VAL_CASES=0 PATIENCE=50 MORPH_NO_CKPT=1 bash scripts/attn_grid.sh grid 1
#   -> grid_baseline_s1_fv_f0 ... ; status / fold-means / compare take the same variables.
#   LAYOUT=axial PATCH=512 BATCH=2 VAL_BATCH=2 ARMS="baseline morph_self" VAL_CASES=2 bash scripts/attn_grid.sh smoke 1
#   -> smoke_baseline_ax_p512_b2_v2_f0, smoke_morph_self_ax_p512_b2_v2_f0 (VRAM and s/epoch at full slices)
#   LAYOUT=axial PATCH=512 BATCH=2 VAL_BATCH=2 VAL_CASES=0 VAL_METRIC=case ELASTIC=0 PATIENCE=50 SEED=1 \
#     ARMS="morph_ctx" GATE_DIAG_EVERY=50 GATE_DIAG_PIXELS=256 bash scripts/attn_grid.sh grid 1
#   -> grid_morph_ctx_ax_p512_b2_s1_fv_pc_ne_f0 ... with results/<task>/<stem>_gate_diag.csv
# Before every run the GPU is re-checked (no compute process, < 1 GB in use; FORCE=1 skips this),
# and the script waits until both the disk and the GPU are free. Inside a run, train_eval.py saves
# checkpoints atomically and waits while less than 1 GB is free (--min-free-gb).
# At the end of a grid: the fold means of each arm and a comparison of the arms, written to
# logs/attn_grid/compare<suffix>.log for the default arm set and to compare<suffix>_<arm>+<arm>.log when
# ARMS is given, so a run of a subset never overwrites the comparison of another set.
#
set -uo pipefail
cd "$(dirname "$0")/.."

MODE=${1:-}
GPU=${2:-}
FOLDS=(0 1 2 3 4)
DEFAULT_ARMS=(grid_baseline grid_lin_cross grid_lin_self grid_morph_self grid_morph_cross)   # ARMS unset
CTX_ARMS=(grid_morph_ctx grid_morph_ctxlin)                   # decoder-conditioned morph gates (fused kernels, diagnostics)
ALL_ARMS=("${DEFAULT_ARMS[@]}" "${CTX_ARMS[@]}")                                            # ARMS may name any
is_ctx() { [[ " ${CTX_ARMS[*]} " == *" $1 "* ]]; }
ARMS_GIVEN=0
if [[ -n "${ARMS:-}" ]]; then
  ARMS_GIVEN=1
  read -r -a _sel <<< "$ARMS"; ARMS=()
  for a in "${_sel[@]}"; do
    [[ " ${ALL_ARMS[*]} " == *" grid_${a#grid_} "* ]] || { echo "!! unknown arm '$a' (choose from: ${ALL_ARMS[*]#grid_})"; exit 1; }
    ARMS+=("grid_${a#grid_}")
  done
else
  ARMS=("${DEFAULT_ARMS[@]}")
fi
DRY=${DRY:-0}
# training diagnostics of the ctx gates: off unless GATE_DIAG_EVERY > 0, only for grid_morph_ctx, not in the tag
GATE_DIAG_EVERY=${GATE_DIAG_EVERY:-0}
GATE_DIAG_PIXELS=${GATE_DIAG_PIXELS:-256}
[[ "$GATE_DIAG_EVERY" =~ ^[0-9]+$ ]] \
  || { echo "!! GATE_DIAG_EVERY must be a whole number >= 0 (0 = off), not '$GATE_DIAG_EVERY'"; exit 1; }
[[ "$GATE_DIAG_PIXELS" =~ ^[0-9]+$ ]] \
  || { echo "!! GATE_DIAG_PIXELS must be a whole number > 0, not '$GATE_DIAG_PIXELS'"; exit 1; }
GATE_DIAG_EVERY=$((10#$GATE_DIAG_EVERY)); GATE_DIAG_PIXELS=$((10#$GATE_DIAG_PIXELS))
[[ "$GATE_DIAG_PIXELS" -gt 0 ]] || { echo "!! GATE_DIAG_PIXELS must be > 0"; exit 1; }
DIAG_FLAGS=""
if [[ "$GATE_DIAG_EVERY" -gt 0 ]]; then
  DIAG_FLAGS=" --gate-diag-every $GATE_DIAG_EVERY --gate-diag-pixels $GATE_DIAG_PIXELS"
  DIAG_NOTE="before first update and every $GATE_DIAG_EVERY steps, $GATE_DIAG_PIXELS positions/image/level (ctx arms only)"
else
  DIAG_NOTE="off"
fi
# tag suffix and extra flags from LAYOUT / PATCH / BATCH / VAL_BATCH / SEED / VAL_CASES / VAL_METRIC / ELASTIC (empty when
# unset: the seed-42 grid's tags). config.py reads LAYOUT from the environment itself, and
# train_eval.py refuses an axial run whose tag lacks "_ax" (and the reverse)
SUFFIX=""; EXTRA=""
case "${LAYOUT:-xyz}" in
  xyz)   ;;
  axial) SUFFIX+="_ax" ;;
  *)     echo "!! LAYOUT must be xyz or axial, not '$LAYOUT'"; exit 1 ;;
esac
if [[ -n "${PATCH:-}" ]]; then SUFFIX+="_p$PATCH"; EXTRA+=" --patch-size $PATCH"; fi
if [[ -n "${BATCH:-}" ]]; then SUFFIX+="_b$BATCH"; EXTRA+=" --batch-size $BATCH"; fi
if [[ -n "${VAL_BATCH:-}" ]]; then EXTRA+=" --val-batch $VAL_BATCH"; fi
if [[ -n "${SEED:-}" ]]; then SUFFIX+="_s$SEED"; EXTRA+=" --seed $SEED"; fi
if [[ -n "${VAL_CASES:-}" ]]; then
  [[ "$VAL_CASES" == "0" ]] && SUFFIX+="_fv" || SUFFIX+="_v$VAL_CASES"
  EXTRA+=" --val-cases $VAL_CASES"
fi
case "${VAL_METRIC:-global}" in
  global) ;;
  case)   SUFFIX+="_pc"; EXTRA+=" --val-metric case" ;;
  *)      echo "!! VAL_METRIC must be global or case, not '$VAL_METRIC'"; exit 1 ;;
esac
case "${ELASTIC:-1}" in
  1) ;;
  0) SUFFIX+="_ne"; EXTRA+=" --no-elastic" ;;
  *) echo "!! ELASTIC must be 1 or 0, not '$ELASTIC'"; exit 1 ;;
esac
flags() {   # train_eval.py flags of an arm
  case "$1" in
    grid_baseline)    echo "--morph-unet none" ;;
    grid_lin_cross)   echo "--morph-unet none --lin-attn --lin-attn-heads 4 --lin-attn-gamma-init 0.5 --lin-attn-src cross" ;;
    grid_lin_self)    echo "--morph-unet none --lin-attn --lin-attn-heads 4 --lin-attn-gamma-init 0.5 --lin-attn-src self" ;;
    grid_morph_self)  echo "--morph-unet none --morph-attn --morph-attn-src self" ;;
    grid_morph_cross) echo "--morph-unet none --morph-attn --morph-attn-src cross" ;;
    grid_morph_ctx)   echo "--morph-unet none --morph-attn --morph-attn-src ctx$DIAG_FLAGS" ;;
    grid_morph_ctxlin) echo "--morph-unet none --morph-attn --morph-attn-src ctx_lin$DIAG_FLAGS" ;;
  esac
}

RESULTS="results/$(python3 -c 'import config; print(config.TASK)')"
LOGS=logs/attn_grid
mkdir -p "$LOGS" "$RESULTS"

MIN_FREE_GB=${MIN_FREE_GB:-5}
MAX_TRIES=${MAX_TRIES:-3}
POLL=${POLL:-300}
PATIENCE_FLAG=${PATIENCE:+--patience $PATIENCE}

usage() { awk 'NR == 1 { next } /^#/ { print; next } { exit }' "$0"; exit 1; }   # the header comment

free_gb() {   # whole GB free on the disk that holds the results
  df -Pk "$RESULTS" | awk 'NR == 2 { printf "%d", $4 / 1048576 }'
}

gpu_busy() {   # prints why GPU $GPU is taken (memory in use / compute processes); nothing if free
  [[ "${FORCE:-0}" == "1" ]] && return
  local used uuid nproc apps
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU") || return 1
  uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "$GPU") || return 1
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) || return 1
  nproc=$(grep -Fxc -- "$uuid" <<< "$apps")
  if [[ "$used" -gt 1000 || "$nproc" -gt 0 ]]; then
    echo "${used} MiB in use, ${nproc} compute process(es)"
  fi
}

wait_ready() {   # block until the disk has MIN_FREE_GB free and GPU $GPU is free
  local free why
  while :; do
    free=$(free_gb)
    why=$(gpu_busy) || { echo "!! Could not query GPU $GPU"; exit 1; }
    [[ "$free" -ge "$MIN_FREE_GB" && -z "$why" ]] && return
    echo "   waiting: disk ${free} GB free (need ${MIN_FREE_GB})${why:+; GPU $GPU taken: $why}  $(date '+%F %T')"
    sleep "$POLL"
  done
}

check_gpu() {
  [[ -n "$GPU" ]] || { echo "!! give a GPU index: bash scripts/attn_grid.sh $MODE <gpu-id>"; exit 1; }
  local why info
  info=$(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader -i "$GPU") \
    || { echo "!! Could not query GPU $GPU"; exit 1; }
  why=$(gpu_busy) || { echo "!! Could not query GPU $GPU"; exit 1; }
  echo "GPU $GPU: $info"
  if [[ -n "$why" ]]; then
    echo "!! GPU $GPU is busy ($why)."
    exit 1
  fi
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU"
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  python3 -c "import torch, sys; ok = torch.cuda.is_available(); \
print('torch', torch.__version__, '| CUDA visible:', ok, '|', torch.cuda.get_device_name(0) if ok else '-'); \
sys.exit(0 if ok else 1)" || { echo "!! torch sees no GPU: is the morph-unet env active?"; exit 1; }
  local fused
  fused=$(python3 -c 'from networks import morph_cuda; print(morph_cuda.cuda_morph_available())') || exit 1
  echo "fused morph CUDA kernels loaded: $fused"
  local arm
  for arm in "${ARMS[@]}"; do
    if is_ctx "$arm" && [[ "${MORPH_NO_CUDA:-0}" != 1 && "$fused" != True ]]; then
      echo "!! $arm requires the fused kernels for this comparison. Check the build with python3 networks/morph_cuda.py --verbose"
      exit 1
    fi
  done
}

verify_quick_smoke() {
  python3 - "$@" <<'PY'
import csv
import math
import re
import sys
from pathlib import Path

log, diagnostics, period, steps = sys.argv[1:]
text = Path(log).read_text()
metrics = re.search(r"^epoch\s+1/1\s+train=(\S+)\s+val_fgDice=(\S+)", text, re.M)
if not metrics or not all(math.isfinite(float(value)) for value in metrics.groups()):
    sys.exit(f"!! Missing or non-finite train loss / validation Dice in {log}")
if re.search(r"\b(?:CUDA OOM|out of memory)\b", text, re.I):
    sys.exit(f"!! Out of memory reported in {log}")
if diagnostics:
    with open(diagnostics, newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected_steps = {"0": 1}
    if int(steps) >= int(period):
        expected_steps["1"] = int(steps) // int(period)
    expected_rows = {(epoch, f"att{level}") for epoch in expected_steps for level in range(1, 5)}
    if len(rows) != len(expected_rows) or {(r["epoch"], r["level"]) for r in rows} != expected_rows:
        sys.exit(f"!! Missing or duplicate diagnostic rows in {diagnostics}")
    for row in rows:
        required = ["gate_mean", "delta_decoder", "delta_morph", "vessel_n_positions", "tumour_n_positions"]
        for region in ("vessel", "tumour"):
            if int(row[f"{region}_n_positions"]) > 0:
                required.extend(f"{region}_{metric}" for metric in ("gate_mean", "delta_decoder", "delta_morph"))
        if (int(row["n_steps"]) != expected_steps[row["epoch"]] or int(row["n_positions"]) <= 0
                or not all(row.get(key) for key in required)
                or not all(math.isfinite(float(v)) for key, v in row.items() if key != "level" and v)):
            sys.exit(f"!! Invalid diagnostic counts or values in {diagnostics}")
        if row["epoch"] == "0" and float(row["gate_mean"]) != 1.0:
            sys.exit(f"!! Gate is not at identity before the first update in {diagnostics}")
    print(f"  Diagnostics verified: {diagnostics}")
print(f"  Finite loss and validation Dice verified: {log}")
PY
}

case "$MODE" in
  smoke|quick-smoke)
    [[ "$DRY" == "1" ]] || check_gpu
    smoke_prefix=smoke
    smoke_epochs=3
    smoke_steps=50
    smoke_flags=(--epochs 3 --val-every 3)
    if [[ "$MODE" == "quick-smoke" ]]; then
      smoke_prefix=smoke_quick
      smoke_epochs=1
      smoke_flags=(--epochs 1 --val-every 1 --iters-per-epoch "$smoke_steps")
      [[ "$DRY" == "1" ]] || wait_ready
    fi
    echo "############ $MODE: $smoke_epochs epoch(s), fold 0, ${#ARMS[@]} arms  $(date '+%F %T') ############"
    echo "   tag suffix: '${SUFFIX}' | extra flags:${EXTRA:- none} | gate diagnostics: ${DIAG_NOTE}"
    SUMMARY=()          # one line per arm, same order as ARMS
    failed=0
    total=0             # sum of seconds/epoch over the arms that ran
    for ARM in "${ARMS[@]}"; do
      TAG="${smoke_prefix}_${ARM#grid_}${SUFFIX}"; LOG="$LOGS/${TAG}_f0.log"
      eval_flag=--fast-eval
      if [[ "$MODE" == "quick-smoke" ]]; then
        eval_flag=--skip-test
      elif is_ctx "$ARM"; then
        eval_flag=--skip-test
        if [[ "${MORPH_NO_CUDA:-0}" != 1 ]]; then
          # the focused CUDA tests of this gate only ("ctx" alone would also select the ctx_lin ones)
          if [[ "$ARM" == grid_morph_ctxlin ]]; then sel="ctx_lin"; else sel="ctx and not ctx_lin"; fi
          checks=(python3 -m pytest -q tests/test_attention_grid.py tests/test_models.py -k "$sel")
          if [[ "$DRY" == "1" ]]; then
            echo "   DRY: ${checks[*]}"
          else
            "${checks[@]}" || exit 1
          fi
        fi
      fi
      if [[ "$DRY" == "1" ]]; then
        echo "   DRY: python3 -u train_eval.py --tag $TAG --fold 0$EXTRA $(flags "$ARM")" \
             "${smoke_flags[*]} $eval_flag > $LOG"
        continue
      fi
      echo "== $TAG ($(date '+%T'))"
      python3 -u train_eval.py --tag "$TAG" --fold 0 $EXTRA $(flags "$ARM") \
          "${smoke_flags[@]}" "$eval_flag" > "$LOG" 2>&1
      rc=$?
      if [[ $rc -eq 0 && "$MODE" == "quick-smoke" ]]; then
        diag_path=""
        if is_ctx "$ARM" && [[ "$GATE_DIAG_EVERY" -gt 0 ]]; then
          diag_path="$RESULTS/${TAG}_f0_gate_diag.csv"
        fi
        verify_quick_smoke "$LOG" "$diag_path" "$GATE_DIAG_EVERY" "$smoke_steps"
        rc=$?
      fi
      if [[ $rc -ne 0 ]]; then
        failed=1
        SUMMARY+=("FAILED (exit $rc), see $LOG")
        echo "   FAILED (exit $rc). Last lines of $LOG:"; tail -n 15 "$LOG" | sed 's/^/   | /'
        continue
      fi
      sec=$(grep -oE '\([0-9.]+s/ep\)' "$LOG" | tail -1 | grep -oE '[0-9.]+')
      vram=$(grep -oE 'vram train=[^ ]+( val=[^ ]+)?' "$LOG" | tail -1)
      SUMMARY+=("${sec:-?} s/epoch | ${vram:-vram n/a}")
      [[ -n "$sec" ]] && total=$(python3 -c "print($total + $sec)")
      echo "   ok: ${SUMMARY[${#SUMMARY[@]}-1]}"
    done
    [[ "$DRY" == "1" ]] && { echo "DRY=1: nothing was started"; exit 0; }
    [[ "$MODE" == "quick-smoke" ]] && exit "$failed"
    echo
    echo "############ SMOKE SUMMARY ############"
    for i in "${!ARMS[@]}"; do
      printf "  %-18s %s\n" "${ARMS[$i]}" "${SUMMARY[$i]}"
    done
    echo
    echo "  Time for ONE fold of all arms, per 100 epochs each: $(python3 -c "print(f'{$total*100/3600:.1f} h')")"
    echo "  Full grid (5 folds) at 100 / 200 / 400 epochs per run (early stopping usually ends sooner):"
    python3 -c "t=$total; print('    ' + ' / '.join(f'{t*e*5/3600/24:.1f} days' for e in (100, 200, 400)))"
    echo "  Smoke outputs are in $RESULTS/smoke_* and $LOGS/smoke_*"
    exit "$failed"
    ;;

  grid)
    [[ "$DRY" == "1" ]] || check_gpu
    echo "############ GRID: ${#ARMS[@]} arms x ${#FOLDS[@]} folds, fold by fold  $(date '+%F %T') ############"
    echo "   patience: ${PATIENCE:-config default} | min free disk: ${MIN_FREE_GB} GB | tries per run: ${MAX_TRIES}"
    echo "   arms: ${ARMS[*]} | tag suffix: '${SUFFIX}' | extra flags:${EXTRA:- none}"
    echo "   gate diagnostics: ${DIAG_NOTE}"
    FAILED=()
    for F in "${FOLDS[@]}"; do
      for ARM in "${ARMS[@]}"; do
        TAG="${ARM}${SUFFIX}"; STEM="${TAG}_f${F}"; LOG="$LOGS/${STEM}.log"
        if [[ -f "$RESULTS/${STEM}_scores.json" ]]; then
          echo "== $STEM done -> skip"; continue
        fi
        nockpt=""
        [[ "${MORPH_NO_CKPT:-0}" == "1" && "$ARM" == grid_morph_* ]] && nockpt="--morph-no-checkpoint"
        if [[ "$DRY" == "1" ]]; then
          echo "   DRY: python3 -u train_eval.py --tag $TAG --fold $F --resume ${PATIENCE_FLAG}${EXTRA}" \
               "${nockpt:+$nockpt }$(flags "$ARM")"
          continue
        fi
        for (( try = 1; try <= MAX_TRIES; try++ )); do
          wait_ready
          [[ -f "$RESULTS/${STEM}_last.pth" ]] && note=" (resuming from _last.pth)" || note=""
          echo "############ $STEM$note  try $try/$MAX_TRIES${nockpt:+, no checkpointing}  $(date '+%F %T')"
          python3 -u train_eval.py --tag "$TAG" --fold "$F" --resume $PATIENCE_FLAG $EXTRA $nockpt $(flags "$ARM") 2>&1 | tee -a "$LOG"
          rc=${PIPESTATUS[0]}
          [[ $rc -eq 0 ]] && break
          echo "!!! $STEM failed (exit $rc), see $LOG"
          [[ -n "$nockpt" ]] && { nockpt=""; echo "   next tries use gradient checkpointing again"; }
        done
        if [[ $rc -ne 0 ]]; then
          echo "!!! $STEM FAILED $MAX_TRIES times -- continuing"; FAILED+=("$STEM")
        fi
      done
    done
    [[ "$DRY" == "1" ]] && { echo "DRY=1: nothing was started"; exit 0; }
    echo "############ GRID DONE  $(date '+%F %T') ############"
    if [[ ${#FAILED[@]} -gt 0 ]]; then
      echo "!!! failed runs: ${FAILED[*]} (re-run the same command to retry them)"
      exit 1  # Never report a partial grid as a five-fold result.
    fi
    MEANS=()
    for ARM in "${ARMS[@]}"; do
      TAG="${ARM}${SUFFIX}"
      python3 train_eval.py --fold-mean "$TAG" 2>&1 | tee "$LOGS/${TAG}_mean.log" || exit 1
      MEANS+=("${TAG}_mean_scores.json")
    done
    # the default set keeps the old name; an explicit ARMS gets its own file, so a subset never overwrites
    # the comparison of another set with the same suffix
    CMP="$LOGS/compare${SUFFIX}.log"
    [[ "$ARMS_GIVEN" == "1" ]] && CMP="$LOGS/compare${SUFFIX}_$(IFS=+; echo "${ARMS[*]#grid_}").log"
    if [[ ${#MEANS[@]} -ge 2 ]]; then
      python3 train_eval.py --compare "${MEANS[@]}" | tee "$CMP" || exit 1
    fi
    ;;

  status)
    printf "%-36s" "arm \\ fold"; for F in "${FOLDS[@]}"; do printf " %-8s" "f$F"; done; echo
    for ARM in "${ARMS[@]}"; do
      TAG="${ARM}${SUFFIX}"
      printf "%-36s" "$TAG"
      for F in "${FOLDS[@]}"; do
        S="$RESULTS/${TAG}_f${F}"
        if   [[ -f "${S}_scores.json" ]]; then st="done"
        elif [[ -f "${S}_last.pth"    ]]; then st="partial"
        else st="-"; fi
        printf " %-8s" "$st"
      done; echo
    done
    ;;

  *) usage ;;
esac
