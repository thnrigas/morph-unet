#!/usr/bin/env zsh
#
# The steps of run/morph-cuda-colab.ipynb and the attention-grid run, from the Mac terminal, on a Colab GPU through
# the colab CLI. Run it from this checkout (it zips and uploads the repo it lives in). Every remote output is also
# saved to ~/Desktop/colab-logs/<step>_<MMDD-HHMM>.log (nothing is overwritten).
#
#   zsh run/colab-run.zsh up          # zip the repo, new session (or reuse), upload, unzip, ninja/pytest, C++20 fix
#   zsh run/colab-run.zsh env         # GPU, PyTorch, CUDA, nvcc versions
#   zsh run/colab-run.zsh build       # compile the extension (once per session, ~7 min)
#   zsh run/colab-run.zsh test        # correctness tests: parity, gradcheck, edge cases, whole models, grid gates
#   zsh run/colab-run.zsh bench       # speed / memory, PyTorch vs CUDA (~10 min)
#   zsh run/colab-run.zsh data        # MSD Task08 download + preprocessing into /content/data (~5-15 min)
#   zsh run/colab-run.zsh down        # stop the session (stops the compute-unit billing; the VM is wiped)
#
#   attention-grid runs (fold 0; each arm: training, then test-set inference with the full metrics), the arms of
#   GRID_ARMS one after the other (default: morph_self on the fused kernels, then the plain U-Net baseline):
#   zsh run/colab-run.zsh grid        # starts them INSIDE the Colab kernel: keeps the session alive, does not depend on
#                                     #   this terminal; Ctrl-C / a dropped connection leaves the job running on the VM
#   zsh run/colab-run.zsh grid-sync   # (2nd terminal) every SYNC_EVERY s (300) mirrors what changed, per arm: _best.pth
#                                     #   (~130 MB, on every val improvement), log, _train.json, _scores.json, parity;
#                                     #   _last.pth (~380 MB, the state --resume needs) at most every LAST_EVERY s (1200;
#                                     #   0 = never). To ~/Desktop/colab-logs/grid/<tag>/; stops when every arm is done
#   zsh run/colab-run.zsh night       # ONE terminal, unattended: grid + grid-sync together, then `down` once every arm
#                                     #   is finished and on the Mac (or a run fails). Keeps the Mac awake; run it again
#                                     #   after a sleep/disconnect and it re-attaches to the running job:
#                                     #   GRID_VAL_CASES=0 COLAB_GPU=A100 zsh run/colab-run.zsh up build data night
#   zsh run/colab-run.zsh grid-status # status of every arm, running process, last log lines, GPU use
#   zsh run/colab-run.zsh grid-restore# new session after a crash: upload what the Mac has; then grid/night skips the
#                                     #   finished arms and resumes the interrupted one from its _last.pth
#   settings: GRID_ARMS="morph_self baseline" (any of baseline morph_self morph_cross lin_self lin_cross)
#             GRID_EPOCHS=300 GRID_PATIENCE=50 (epochs without a val improvement; 0 = no early stopping)
#             GRID_VAL_CASES= (empty: config's 15; 0: all ~61 validation volumes, tags "_fv")
#             GRID_PARITY=1 (after the test: same checkpoint, CUDA vs PyTorch: per-case test Dice, and the
#                            gradients on one real batch; 0 = skip)
#             SYNC_EVERY=300 (seconds between syncs) LAST_EVERY=1200 (seconds between _last.pth copies, 0 = never)
#
#   zsh run/colab-run.zsh all         # up env build test bench, then down
#   zsh run/colab-run.zsh up build test             # several steps in a row (stops at the first failure)
#   zsh run/colab-run.zsh cmd 'python3 -m pytest tests/test_attention_grid.py -v -s'    # any command in the repo
#   zsh run/colab-run.zsh push run/colab_grid_train.sh   # upload changed files only (no zip, no wipe)
#   zsh run/colab-run.zsh ab | ab-get | timing | timing-get | parity | split | shell | status | build-verbose | clean-build
#   COLAB_SESSION=<name> COLAB_GPU=A100 zsh run/colab-run.zsh up      # session name (default morph) / GPU (default L4)
#
# Colab allows ONE `colab ssh` connection per session at a time; long jobs launched with ssh die when the command
# ends, so everything here runs in the foreground, except `grid`, which runs in the Jupyter kernel.
# A new VM forgets everything: after a session ends start again from `up`.
#
setopt pipefail

ROOT=${0:A:h:h}                          # the repo (this file lives in run/)
SESSION=${COLAB_SESSION:-morph}
GPU=${COLAB_GPU:-L4}
ZIP=~/Desktop/${ROOT:t}-colab.zip
LOGDIR=~/Desktop/colab-logs
REMOTE=/content/morph-unet
RES=$REMOTE/results/Task08_HepaticVessel
LAST_LOG=""

# keep the Mac from system sleep (the display may still turn off) for as long as this script runs, across all its
# steps: one caffeinate for the whole run, so there is no gap between steps (a sleeping Mac loses the Colab session).
# -i: no idle sleep (also on battery, lid open); -s: no system sleep at all (on AC power only); -m: no disk sleep.
(( $+commands[caffeinate] )) && caffeinate -ims -w $$ &!

# remote <log-name> <shell line>: run the line in the repo on the VM, stream it here and save it to a log
remote() {
    mkdir -p "$LOGDIR"
    LAST_LOG="$LOGDIR/${1}_$(date +%m%d-%H%M).log"
    colab ssh -s "$SESSION" -- "export PATH=/usr/local/bin:/usr/local/cuda/bin:\$PATH && cd $REMOTE && $2" \
        2>&1 | tee "$LAST_LOG"
    local rc=$?
    print "[colab-run] log: $LAST_LOG"
    return $rc
}

step_up() {
    mkdir -p "$LOGDIR"
    print "[colab-run] zipping $ROOT -> $ZIP"
    (cd "$ROOT" && zip -qr -FS "$ZIP" . -x '.git' '.git/*' 'papers/*' 'docs/*' 'results/*' 'figs/*' 'data/*' \
        'logs/*' '*__pycache__*' '.pytest_cache/*' 'run/*.ipynb') || return 1
    if colab sessions 2>/dev/null | grep -q "^\[$SESSION\]"; then
        print "[colab-run] session '$SESSION' is already running: reusing it"
        # never recreate the repo under a running grid job (re-running `up build data night` after a disconnect)
        if colab ssh -s "$SESSION" -- "pgrep -f '[c]olab_grid_train[.]sh' > /dev/null && echo GRID_RUNNING" 2> /dev/null | grep -q GRID_RUNNING; then
            print "[colab-run] a grid run is going on '$SESSION': repo left untouched (nothing uploaded)"
            return 0
        fi
    else
        colab new -s "$SESSION" --gpu "$GPU" || return 1
    fi
    colab upload -s "$SESSION" "$ZIP" /content/morph-unet-colab.zip || return 1
    # newer PyTorch (e.g. 2.14) needs C++20: drop the old -std=c++17 flag (no-op if it is already gone).
    # The repo is recreated; /content/data, /content/grid and the build cache are kept.
    colab ssh -s "$SESSION" -- 'cd /content && rm -rf morph-unet && mkdir morph-unet && cd morph-unet && unzip -q ../morph-unet-colab.zip && python3 -m pip install -q ninja pytest && sed -i "s/, \"-std=c++17\"//" networks/morph_cuda.py setup.py && echo "[colab-run] repo ready in $(pwd)"'
}

step_env() {
    remote env 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader && nproc && python3 -c "import torch; print(torch.__version__, torch.version.cuda)" && nvcc --version | tail -n 2'
}

step_build() {
    remote build 'python3 networks/morph_cuda.py' || return 1
    grep -q "morph_cuda loaded: True" "$LAST_LOG" && return 0
    print "[colab-run] BUILD FAILED. Compiler errors: zsh run/colab-run.zsh build-verbose"
    print "[colab-run] (if an interrupted build hangs: zsh run/colab-run.zsh clean-build, then build again)"
    return 1
}

step_ab() {
    local opts=""
    [[ -n $AB_K ]] && opts="-k \"$AB_K\""
    local steps=""
    [[ -n $AB_STEPS ]] && steps="MORPH_AB_STEPS=$AB_STEPS"
    remote ab "rm -rf ab_plots ab.log ab_plots.zip; MORPH_AB_PLOTS=ab_plots $steps python3 -m pytest tests/test_training_ab.py -m slow -s -v $opts 2>&1 | tee ab.log"
}

step_ab_get() {
    colab ssh -s "$SESSION" -- "cd $REMOTE && python3 -m zipfile -c ab_plots.zip ab_plots ab.log" || return 1
    local dest="$LOGDIR/ab_$(date +%m%d-%H%M)"
    mkdir -p "$dest"
    colab download -s "$SESSION" "$REMOTE/ab_plots.zip" "$dest/ab_plots.zip" || return 1
    (cd "$dest" && unzip -q ab_plots.zip && rm ab_plots.zip) || return 1
    print "[colab-run] A/B results: $dest"
}

step_timing_get() {
    colab ssh -s "$SESSION" -- "cd /content && python3 -m zipfile -c timing.zip timing \$(ls timing.log parity.log 2> /dev/null)" || return 1
    local dest="$LOGDIR/timing_$(date +%m%d-%H%M)"
    mkdir -p "$dest"
    colab download -s "$SESSION" /content/timing.zip "$dest/timing.zip" || return 1
    (cd "$dest" && unzip -q timing.zip && rm timing.zip) || return 1
    print "[colab-run] timing results: $dest"
    cat "$dest/timing/summary.txt" 2>/dev/null || true
}

step_push() {                            # step_push <repo-relative files...>: upload them to the same path on the VM
    (( $# )) || { print "[colab-run] push: name the files, e.g. push run/colab_grid_train.sh"; return 1; }
    local f
    for f in "$@"; do
        [[ -f $ROOT/$f ]] || { print "[colab-run] push: no such file $ROOT/$f"; return 1; }
        colab upload -s "$SESSION" "$ROOT/$f" "$REMOTE/$f" || return 1
    done
}

# ------------------------------------------------------------------------------------------- attention-grid run
grid_arms() { print -r -- ${=GRID_ARMS:-morph_self baseline}; }   # the arms, in the order they run

grid_tag() {                             # grid_tag <arm>: the tag colab_grid_train.sh builds from the same settings
    local suffix=""
    if [[ -n $GRID_VAL_CASES ]]; then
        if [[ $GRID_VAL_CASES == 0 ]]; then suffix="_fv"; else suffix="_v$GRID_VAL_CASES"; fi
    fi
    print -r -- "grid_${1}$suffix"
}

grid_tags() { local a; for a in $(grid_arms); do grid_tag $a; done; }

grid_check() {                           # 0: ready to start, 2: a grid run is already going, 1: not possible
    local out
    out=$(colab ssh -s "$SESSION" -- "if pgrep -f '[c]olab_grid_train[.]sh' > /dev/null; then echo RUNNING; elif [ ! -f /content/data/Task08_HepaticVessel/splits.pkl ]; then echo NODATA; else echo READY; fi" 2> /dev/null) \
        || { print "[colab-run] session '$SESSION' not reachable"; return 1; }
    case $out in
        *RUNNING*) print "[colab-run] a grid run is already running on the VM"; return 2 ;;
        *NODATA*)  print "[colab-run] no preprocessed data on the VM: zsh run/colab-run.zsh data"; return 1 ;;
        *READY*)   return 0 ;;
        *)         print "[colab-run] unexpected answer from the VM: $out"; return 1 ;;
    esac
}

grid_launch() {                          # the arms one after the other, inside the Colab kernel (blocks, streams output)
    print "[colab-run] starting in the Colab kernel, one after the other: $(grid_tags | tr '\n' ' ')" \
          "(up to ${GRID_EPOCHS:-300} epochs each, patience ${GRID_PATIENCE:-50}, val cases ${GRID_VAL_CASES:-config (15)})"
    colab exec -s "$SESSION" --timeout 0 \
        --env "GRID_ARMS=${GRID_ARMS:-morph_self baseline}" --env "GRID_EPOCHS=${GRID_EPOCHS:-300}" \
        --env "GRID_PATIENCE=${GRID_PATIENCE:-50}" --env "GRID_VAL_CASES=${GRID_VAL_CASES:-default}" \
        --env "GRID_PARITY=${GRID_PARITY:-1}" -f "$ROOT/run/colab_kernel_grid.py"
}

step_grid() {
    grid_check
    case $? in
        0) ;;
        2) print "[colab-run] see it with: zsh run/colab-run.zsh grid-status"; return 1 ;;
        *) return 1 ;;
    esac
    print "[colab-run] this terminal shows the run while it stays connected; Ctrl-C or a dropped connection leaves the run going on the VM"
    print "[colab-run] in a second terminal: zsh run/colab-run.zsh grid-sync   (mirrors checkpoints, logs and scores to $LOGDIR/grid/<tag>/)"
    grid_launch
}

# unattended: start the arms in the kernel (or attach to the job already running), mirror them here, and stop the
# session once every arm is finished and on the Mac, so nothing bills after the run. Keeps the Mac awake (plugged in,
# lid open).
step_night() {
    mkdir -p "$LOGDIR/grid"
    local pids=()
    grid_check
    case $? in
        0) local klog=$LOGDIR/grid/kernel_$(date +%m%d-%H%M).log
           grid_launch > "$klog" 2>&1 &
           pids+=($!)
           print "[night] $(grid_tags | tr '\n' ' ')started in the Colab kernel (raw output: $klog)"
           sleep 60 ;;
        2) print "[night] attaching to the grid job that is already going" ;;
        *) return 1 ;;
    esac
    step_grid_sync
    local rc=$?
    case $rc in
        0) print "[night] every arm finished and is mirrored to $LOGDIR/grid: stopping the session"
           colab stop -s "$SESSION" ;;
        2) print "[night] at least one arm FAILED or the job stopped (logs + checkpoints in $LOGDIR/grid)"
           if [[ -n $NIGHT_KEEP ]]; then print "[night] NIGHT_KEEP set: session left running"; else colab stop -s "$SESSION"; fi ;;
        3) print "[night] the session is gone; what was mirrored is in $LOGDIR/grid. To continue (finished arms are skipped):"
           print "        GRID_VAL_CASES=${GRID_VAL_CASES:-} COLAB_GPU=A100 zsh run/colab-run.zsh up build data grid-restore night" ;;
    esac
    (( ${#pids} )) && kill $pids 2> /dev/null
    return 0
}

step_grid_status() {
    local cmd="pgrep -af '[t]rain_eval.py' | cut -c1-150; nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader" tag
    for tag in $(grid_tags); do
        cmd+="; echo \"== $tag: \$(cat /content/grid/$tag.status 2> /dev/null || echo 'not started')\"; tail -n 3 /content/grid/$tag.log 2> /dev/null"
    done
    colab ssh -s "$SESSION" -- "$cmd"
}

step_grid_sync() {
    local every=${SYNC_EVERY:-300} last_every=${LAST_EVERY:-1200} fails=0 dead=0
    local root=$LOGDIR/grid tags=($(grid_tags))
    local state=$root/.sync_state        # "remote-path size mtime" of what is already here (survives a restart)
    local tag name size mtime line listing st last f
    typeset -A seen owner last_at
    local files=()
    for tag in $tags; do
        mkdir -p "$root/$tag"
        for f in $RES/${tag}_f0_last.pth $RES/${tag}_f0_best.pth $RES/${tag}_f0_train.json $RES/${tag}_f0_scores.json \
                 /content/grid/$tag.log /content/grid/$tag.status /content/grid/${tag}_parity.txt \
                 /content/grid/${tag}_grad_parity.txt; do
            files+=($f)
            owner[$f]=$tag
        done
    done
    if [[ -f $state ]]; then
        while read -r name size mtime; do seen[$name]="$size $mtime"; done < "$state"
    fi
    # _last.pth (~380 MB: weights + Adam state + scheduler + epoch, what --resume needs) changes every epoch; copy it
    # at most every LAST_EVERY s per arm. _best.pth (weights only, the model the test uses) whenever it changes.
    # A download lands in a hidden .part file first and replaces the copy only once complete; a broken .part is simply
    # overwritten by the next attempt.
    print "[grid-sync] mirroring ${tags[*]} to $root/<tag>/ every ${every}s, _last.pth at most every ${last_every}s" \
          "(0 = never) (Ctrl-C stops only the sync; run it again to continue)"
    while true; do
        listing=$(colab ssh -s "$SESSION" -- "stat -c '%n %s %Y' ${files[*]} 2> /dev/null; pgrep -f '[c]olab_grid_train[.]sh' > /dev/null && echo __ALIVE__; true" 2> /dev/null)
        if (( $? != 0 )); then
            fails=$((fails + 1))
            # gone only on a valid listing without it: with no network `colab sessions` fails too, and then we wait
            if (( fails >= 10 )); then
                local sl
                sl=$(colab sessions 2>&1)
                if (( $? == 0 )) && [[ $sl != *"[$SESSION]"* && $sl != *rror* && $sl != *raceback* ]]; then
                    print "[grid-sync] $(date +%H:%M:%S) session '$SESSION' no longer exists; local copies are in $root"
                    return 3
                fi
            fi
            print "[grid-sync] $(date +%H:%M:%S) VM not reachable (or another ssh connection is open), retrying in 60 s"
            sleep 60
            continue
        fi
        fails=0
        local got=()
        for line in ${(f)listing}; do
            read -r name size mtime <<< "$line"
            [[ $name == /* && $size == <-> && $mtime == <-> && -n ${owner[$name]} ]] || continue
            [[ ${seen[$name]} == "$size $mtime" ]] && continue
            tag=${owner[$name]}
            if [[ $name == *_last.pth ]]; then                          # not yet: stays "changed", retried later
                (( last_every == 0 || $(date +%s) - ${last_at[$tag]:-0} < last_every )) && continue
            fi
            if colab download -s "$SESSION" "$name" "$root/$tag/.${name:t}.part" > /dev/null 2>&1; then
                mv -f "$root/$tag/.${name:t}.part" "$root/$tag/${name:t}"   # replace only once the copy is complete
                seen[$name]="$size $mtime"
                got+=(${name:t})
                [[ $name == *_last.pth ]] && last_at[$tag]=$(date +%s)
            fi
        done
        : > "$state"
        for name in ${(k)seen}; do print -r -- "$name ${seen[$name]}" >> "$state"; done
        print "[grid-sync] $(date +%H:%M:%S) new: ${got[*]:-nothing}"
        local finished=1 failed=0
        for tag in $tags; do
            st=$(cat "$root/$tag/$tag.status" 2> /dev/null)
            last=$(grep -E '\] trained |epoch +[0-9]+/' "$root/$tag/$tag.log" 2> /dev/null | tail -n 1 | cut -c21-130)
            print "            $tag: ${st:-waiting}${last:+ | $last}"
            [[ $st == DONE* || $st == FAILED* ]] || finished=0
            [[ $st == FAILED* ]] && failed=1
        done
        if (( finished )); then
            for tag in $tags; do
                print "[grid-sync] ===== $tag ($root/$tag)"
                grep '\[grid\]' "$root/$tag/$tag.log" | tail -n 10
            done
            (( failed )) && return 2 || return 0
        fi
        # the job is gone without finishing every arm (kernel stopped?): 3 checks in a row, to ride over the short
        # gap between two arms
        if [[ $listing == *__ALIVE__* ]]; then dead=0; else dead=$((dead + 1)); fi
        if (( dead >= 3 )); then
            print "[grid-sync] the grid job is no longer running on the VM but not every arm has finished"
            return 2
        fi
        sleep "$every"
    done
}

step_grid_restore() {                    # new session after a crash: put back what the Mac has, then grid/night resumes
    local tag f n=0 root=$LOGDIR/grid
    colab ssh -s "$SESSION" -- "mkdir -p $RES /content/grid" || return 1
    for tag in $(grid_tags); do
        for f in ${tag}_f0_last.pth ${tag}_f0_best.pth ${tag}_f0_train.json ${tag}_f0_scores.json; do
            [[ -f $root/$tag/$f ]] || continue
            colab upload -s "$SESSION" "$root/$tag/$f" "$RES/$f" || return 1
            n=$((n + 1))
        done
        for f in $tag.log $tag.status ${tag}_parity.txt ${tag}_grad_parity.txt; do
            [[ -f $root/$tag/$f ]] && { colab upload -s "$SESSION" "$root/$tag/$f" "/content/grid/$f" || return 1; }
        done
    done
    (( n > 0 )) || { print "[colab-run] nothing to restore in $root"; return 1; }
    print "[colab-run] restored $n file(s): finished arms are skipped, an interrupted one resumes from its _last.pth"
}

(( $# )) || { sed -n '3,46p' "$0"; exit 0; }
AUTO_DOWN=0                              # only `all` stops the session when a step fails (nothing to lose there)
[[ $1 == all ]] && { set -- up env build test bench down; AUTO_DOWN=1; }
[[ " $* " == *" night "* ]] && AUTO_DOWN=1   # unattended: a failed up/build/data must not leave the GPU billing

while (( $# )); do
    case $1 in
        up)            step_up ;;
        env)           step_env ;;
        build)         step_build ;;
        build-verbose) remote build-verbose 'python3 networks/morph_cuda.py --verbose' ;;
        clean-build)   remote clean-build 'rm -rf ~/.cache/torch_extensions/*/_morph_cuda && echo cleaned' ;;
        test)          remote test 'python3 -m pytest tests -m "not slow" -v' ;;
        bench)         remote bench 'python3 -u tests/bench.py' ;;
        data)          remote data 'bash run/colab_data.sh' ;;
        grid)          step_grid ;;
        grid-sync)     step_grid_sync; (( $? == 0 || $? == 2 )) ;;
        night)         step_night ;;
        grid-status)   step_grid_status ;;
        grid-restore)  step_grid_restore ;;
        ab)            step_ab ;;
        ab-get)        step_ab_get ;;
        timing)        remote timing "rm -rf /content/timing; ${TIMING_EPOCHS:+TIMING_EPOCHS=$TIMING_EPOCHS} bash run/colab_timing.sh 2>&1 | tee /content/timing.log" ;;
        timing-get)    step_timing_get ;;
        parity)        remote parity 'bash run/colab_parity.sh 2>&1 | tee /content/parity.log' ;;
        split)         remote split 'mkdir -p /content/timing && python3 -u run/colab_split.py 2>&1 | tee /content/timing/split.txt' ;;
        push)          shift; step_push "$@"; rc=$?; set -- push; (( rc == 0 )) ;;
        cmd)           remote cmd "$2"; rc=$?; shift; (( rc == 0 )) ;;
        shell)         colab ssh -s "$SESSION" || true ;;
        status)        colab sessions; colab usage || true ;;
        down)          colab stop -s "$SESSION" ;;
        *)             print "[colab-run] unknown step '$1' (run without arguments for the list)"; false ;;
    esac
    if (( $? != 0 )); then
        print "[colab-run] step '$1' failed: stopping here"
        if (( AUTO_DOWN )); then
            colab stop -s "$SESSION"
        elif [[ $* == *down* ]]; then    # e.g. `timing-get down` while timing still runs: keep the VM and its results
            print "[colab-run] the session is still running (not stopped, its results would be lost): zsh run/colab-run.zsh down"
        fi
        exit 1
    fi
    shift
done
