"""Short A/B training on synthetic data (marked slow): same initial weights, data and seed, 300 AdamW steps with the
fused CUDA kernels and 300 with the original PyTorch path. The loss curves must start identical and end at the same
level. For the attention model the learned att1 gate maps of the trained network are also compared.

    python -m pytest tests/test_training_ab.py -m slow -s                  # all models (~30+ min on an L4)
    python -m pytest tests/test_training_ab.py -m slow -s -k attention     # a subset
    MORPH_AB_PLOTS=ab_plots python -m pytest ...                           # also save the plots as PNGs
    MORPH_AB_STEPS=100 python -m pytest ...                                # shorter runs
"""
import contextlib
import copy
import os
import time

import pytest
import torch
import torch.nn.functional as F

from networks.morph_attention import MorphAttentionUNet
from networks.morph_unet import MorphUNet
from tests.helpers import force_pytorch_fallback, rel_err

STEPS = int(os.environ.get("MORPH_AB_STEPS", "300"))
PLOT_DIR = os.environ.get("MORPH_AB_PLOTS")
B, HW = 8, 128

# name -> (builder, step-0 tolerance). StrictMorph models round their bf16 GEMMs differently from the PyTorch
# reference (the CUDA result is the one closer to fp32), hence the looser step-0 tolerance.
CONFIGS = {
    "balanced-fast-k5": (lambda: MorphUNet(num_classes=3, in_channels=1, config="balanced", impl="fast", k=5), 1e-3),
    "attention-balanced-k3": (lambda: MorphAttentionUNet(num_classes=3, in_channels=1, config="balanced", k=3), 1e-3),
    "attention-none-warm0": (lambda: MorphAttentionUNet(num_classes=3, in_channels=1, config="none", k=3,
                                                        attn_warm=0.0), 1e-3),
    "attention-none-warm0.5": (lambda: MorphAttentionUNet(num_classes=3, in_channels=1, config="none", k=3,
                                                          attn_warm=0.5), 1e-3),
    "paper-balanced-k5": (lambda: MorphUNet(num_classes=3, in_channels=1, config="balanced", impl="paper", k=5), 5e-3),
    "convmpm-heavy-fs13": (lambda: MorphUNet(num_classes=3, in_channels=1, fs=13, config="heavy", impl="convmpm",
                                             k=3), 5e-3),
}

# palette: categorical slots 1/2 (series), neutral midpoint, one-hue light->dark ramp for magnitudes
BLUE, ORANGE, NEUTRAL, INK = "#2a78d6", "#eb6834", "#e6e5e1", "#3d3d3a"


def make_batch(step, dev):
    """Deterministic per step: bright disks = class 1, dark disks = class 2, plus noise."""
    yy, xx = torch.meshgrid(torch.arange(HW, device=dev), torch.arange(HW, device=dev), indexing="ij")
    g = torch.Generator(device=dev).manual_seed(1000 + step)
    img = torch.zeros(B, HW, HW, device=dev)
    lab = torch.zeros(B, HW, HW, dtype=torch.long, device=dev)
    for cls, val in ((1, 1.0), (2, -1.0)):
        for _ in range(4):
            cy = torch.randint(8, HW - 8, (B, 1, 1), generator=g, device=dev)
            cx = torch.randint(8, HW - 8, (B, 1, 1), generator=g, device=dev)
            r = torch.randint(3, 12, (B, 1, 1), generator=g, device=dev)
            m = (yy - cy) ** 2 + (xx - cx) ** 2 <= r ** 2
            img[m] = val
            lab[m] = cls
    img = img + 0.5 * torch.randn(B, HW, HW, generator=g, device=dev)
    return img.unsqueeze(1), lab


def train(model, cuda_kernels, dev):
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4)
    losses = []
    with (contextlib.nullcontext() if cuda_kernels else force_pytorch_fallback()):
        torch.cuda.synchronize()
        t0 = time.time()
        for s in range(STEPS):
            x, y = make_batch(s, dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        torch.cuda.synchronize()
    return losses, time.time() - t0


def _gate_map(att, e):
    tophat, bothat = att.morph.tophat_bothat(e)
    z = att.gate(torch.cat([tophat, bothat], dim=1))
    return 1.0 + att.g * torch.tanh(z) if att.warm > 0 else 2.0 * torch.sigmoid(z)


def _plot_curves(name, l_cu, l_pt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(PLOT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(l_pt, color=BLUE, lw=2, label="PyTorch (original)")
    ax.plot(l_cu, color=ORANGE, lw=2, ls="--", label="fused CUDA")
    ax.set_yscale("log")
    ax.set_title(name)
    ax.set_xlabel("step")
    ax.set_ylabel("cross-entropy")
    ax.grid(True, color="#ecebe7")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"ab_{name}.png"), dpi=110)
    plt.close(fig)


def _plot_gate_maps(name, x, lab, g_cu, g_pt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize, TwoSlopeNorm
    c = int((g_cu[0] - 1).flatten(1).std(dim=1).argmax())          # the most active gate channel
    gc, gp = g_cu[0, c].cpu().numpy(), g_pt[0, c].cpu().numpy()
    diff = abs(gc - gp)
    span = max(float(abs(gc - 1).max()), float(abs(gp - 1).max()), 1e-6)
    gate_cmap = LinearSegmentedColormap.from_list("gate", [BLUE, NEUTRAL, ORANGE])     # diverging around 1
    gate_norm = TwoSlopeNorm(vmin=1 - span, vcenter=1.0, vmax=1 + span)
    panels = [  # (image, title, colormap, norm, colorbar)
        (x[0, 0].cpu().numpy(), "input image", "gray", None, False),
        (lab[0].cpu().numpy(), "label (blue = bright disk, orange = dark disk)",
         ListedColormap([NEUTRAL, BLUE, ORANGE]), Normalize(vmin=-0.5, vmax=2.5), False),
        (gc, f"att1 gate, channel {c}: fused CUDA", gate_cmap, gate_norm, True),
        (gp, f"att1 gate, channel {c}: PyTorch", gate_cmap, gate_norm, True),
        (diff, f"|CUDA - PyTorch|, max {float(diff.max()):.1e}",
         LinearSegmentedColormap.from_list("diff", ["#cde2fb", "#0d366b"]), None, True),
    ]
    fig, axs = plt.subplots(1, 5, figsize=(22, 4.6))
    for ax, (img, title, cmap, norm, cbar) in zip(axs, panels):
        im = ax.imshow(img, cmap=cmap, norm=norm, interpolation="nearest")
        ax.set_title(title, fontsize=10)
        ax.axis("off")
        if cbar:
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("gate > 1 (orange) amplifies the skip, gate < 1 (blue) suppresses it", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(PLOT_DIR, f"attn_maps_{name}.png"), dpi=110)
    plt.close(fig)


@pytest.mark.slow
@pytest.mark.parametrize("name", list(CONFIGS))
def test_training_ab(dev, name):
    build, first_tol = CONFIGS[name]
    torch.backends.cuda.matmul.allow_tf32 = True          # as in real training (restored by conftest)
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    torch.manual_seed(0)
    base = build().to(dev).train()
    m_cu = copy.deepcopy(base)
    l_cu, t_cu = train(m_cu, True, dev)
    l_pt, t_pt = train(copy.deepcopy(base), False, dev)

    first = abs(l_cu[0] - l_pt[0]) / abs(l_pt[0])
    early = max(abs(a - b) / abs(b) for a, b in zip(l_cu[:10], l_pt[:10]))
    n_end = min(50, STEPS)
    end_cu, end_pt = sum(l_cu[-n_end:]) / n_end, sum(l_pt[-n_end:]) / n_end
    end_rel = (end_cu - end_pt) / end_pt
    print(f"\n{name}: step-0 rel diff {first:.1e} | max rel diff steps 0-9 {early:.1e} | "
          f"last-{n_end} loss CUDA {end_cu:.4f} vs PyTorch {end_pt:.4f} ({end_rel:+.1%}) | "
          f"train time CUDA {t_cu:.0f}s vs PyTorch {t_pt:.0f}s ({t_pt / t_cu:.1f}x)")
    if PLOT_DIR:
        _plot_curves(name, l_cu, l_pt)

    if isinstance(m_cu, MorphAttentionUNet):
        # the learned att1 gate maps of the CUDA-trained model, computed both ways from the same weights (fp32)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        m_cu.eval()
        x, lab = make_batch(10_000, dev)
        grab = {}
        hook = m_cu.att1.register_forward_hook(lambda mod, inp, out: grab.__setitem__("e1", inp[0].detach()))
        with torch.no_grad():
            m_cu(x)
        hook.remove()
        with torch.no_grad():
            with force_pytorch_fallback():
                g_pt = _gate_map(m_cu.att1, grab["e1"])
            g_cu = _gate_map(m_cu.att1, grab["e1"])
        map_err = rel_err(g_cu - 1, g_pt - 1)
        print(f"{name}: trained att1 gate maps (gate - 1) rel err {map_err:.1e}")
        if PLOT_DIR:
            _plot_gate_maps(name, x, lab, g_cu, g_pt)
        assert map_err < 1e-4, f"att1 gate maps differ: rel err {map_err:.1e}"

    early_tol = 2e-2 if first_tol <= 1e-3 else 5e-2
    assert first < first_tol, f"step-0 loss differs by {first:.1e}"
    assert early < early_tol, f"steps 0-9 differ by up to {early:.1e}"
    assert abs(end_rel) < 0.10, f"final loss differs by {end_rel:+.1%}"
