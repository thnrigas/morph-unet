#!/usr/bin/env bash
#
# Wait for a free GPU, then start the attention grid on it.
# ==========================================================
# Every POLL seconds the script checks the GPUs in GPUS (nvidia-smi indices). A GPU counts as free when no
# compute process runs on it and less than FREE_MIB MiB of its memory is in use. When one has been free at
# NEED checks in a row, the script runs `bash scripts/attn_grid.sh <mode> <gpu>` on it and stops watching.
# It takes ONE GPU only (one GPU per student); if several qualify at once, the first one in GPUS wins.
# Once the grid runs, attn_grid.sh itself waits before each run if the GPU is taken in between.
#
# Usage (inside tmux, with `conda activate morph-unet`, from anywhere; every attn_grid.sh variable such
# as LAYOUT, PATCH, ARMS, ELASTIC, GATE_DIAG_EVERY passes through unchanged):
#   GPUS="1 2 3" LAYOUT=axial ... bash scripts/wait_free_gpu.sh grid
#   GPUS="1 2 3" POLL=600 NEED=2 bash scripts/wait_free_gpu.sh smoke-grid
#   smoke-grid runs a short smoke on the selected GPU, then starts the grid there if it passes.
#   DRY=1 POLL=5 bash scripts/wait_free_gpu.sh grid      # only report which GPU it would take
#
# Settings (environment variables):
#   GPUS="1 2 3"   GPUs to watch (default: the three RTX 3060s on Kalymnos). GPU 0, the 2080 Ti, is left
#                  out: it has no native bf16 (training autocasts to bf16) and the CUDA kernels were not
#                  tested on it
#   POLL=600       seconds between checks (default: 10 minutes)
#   NEED=2         checks in a row at which a GPU must be free (2: free at two checks POLL apart;
#                  3: free for 2 * POLL)
#   FREE_MIB=500   at most this many MiB in use for a GPU to count as free (an idle GPU shows ~40)
#   DRY=1          report the GPU it would take, start nothing
#
set -u
MODE=${1:-}
if [[ "$MODE" != "grid" && "$MODE" != "smoke" && "$MODE" != "smoke-grid" ]]; then
  awk 'NR == 1 { next } /^#/ { print; next } { exit }' "$0"   # the header comment
  exit 1
fi
cd "$(dirname "$0")/.." || exit 1

read -r -a WATCH <<< "${GPUS:-1 2 3}"
POLL=${POLL:-600}; NEED=${NEED:-2}; FREE_MIB=${FREE_MIB:-500}

# nvidia-smi numbers the GPUs by PCI bus. CUDA, and so CUDA_VISIBLE_DEVICES in attn_grid.sh, must count in
# the same order, or the run could land on another user's GPU (the Kalymnos GPUs are of two kinds)
export CUDA_DEVICE_ORDER=PCI_BUS_ID

declare -A streak                      # GPU -> checks in a row at which it was free
for g in "${WATCH[@]}"; do streak[$g]=0; done

echo "watching GPUs ${WATCH[*]} every ${POLL}s; a GPU is taken after ${NEED} free checks in a row" \
     "(no compute process, < ${FREE_MIB} MiB in use)"
while :; do
  apps=$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader) \
    || { echo "!! nvidia-smi failed"; exit 1; }
  report=""; pick=""
  for g in "${WATCH[@]}"; do
    line=$(nvidia-smi --query-gpu=uuid,memory.used --format=csv,noheader,nounits -i "$g") \
      || { echo "!! nvidia-smi does not know GPU $g"; exit 1; }
    uuid=${line%%,*}; used=${line##*, }
    nproc=$(grep -c -- "$uuid" <<< "$apps")
    if [[ "$nproc" -eq 0 && "$used" -lt "$FREE_MIB" ]]; then
      streak[$g]=$(( ${streak[$g]} + 1 ))
    else
      streak[$g]=0
    fi
    report+=" | GPU $g: ${used} MiB, ${nproc} proc, free ${streak[$g]}/${NEED}"
    if [[ -z "$pick" && "${streak[$g]}" -ge "$NEED" ]]; then pick=$g; fi
  done
  echo "$(date '+%F %T')$report"
  if [[ -n "$pick" ]]; then
    echo ">> Selected GPU $pick for $MODE after $NEED free checks in a row."
    [[ "${DRY:-0}" == "1" ]] && exit 0
    if [[ "$MODE" == "smoke-grid" ]]; then
      if ! VAL_CASES=2 bash scripts/attn_grid.sh quick-smoke "$pick"; then
        echo "!! Quick smoke failed. The grid was not started."
        exit 1
      fi
      echo ">> Quick smoke passed. Starting the grid on GPU $pick."
      exec bash scripts/attn_grid.sh grid "$pick"
    fi
    exec bash scripts/attn_grid.sh "$MODE" "$pick"
  fi
  sleep "$POLL"
done
