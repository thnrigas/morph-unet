"""Runs run/colab_grid_train.sh inside the Colab Jupyter kernel (sent by `zsh run/colab-run.zsh grid` / `night`
through `colab exec`), once per arm of GRID_ARMS (default "morph_self baseline"), one after the other; a failed arm
does not stop the next. The kernel stays busy for the whole run, which is what keeps a Colab session alive, and the
run does not depend on an ssh connection or on the Mac staying connected. The output streams back to `colab exec`
while it is connected; the full time-stamped logs are /content/grid/<tag>.log. GRID_* settings arrive as kernel
environment variables (colab exec --env)."""
import os
import subprocess

for arm in os.environ.get("GRID_ARMS", "morph_self baseline").split():
    proc = subprocess.Popen(["bash", "run/colab_grid_train.sh"], cwd="/content/morph-unet",
                            env=dict(os.environ, GRID_ARM=arm), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    for line in proc.stdout:
        print(line, end="", flush=True)
    print(f"[grid] {arm}: colab_grid_train.sh finished, exit code {proc.wait()}", flush=True)
