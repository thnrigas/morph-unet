"""Small CPU checks for the ctx / ctx_lin gates and training diagnostics. CUDA parity lives in the grid/model tests."""
import csv
from copy import deepcopy

import pytest
import torch
import torch.nn.functional as F

from networks.morph_attention import MorphAttentionGate, MorphAttentionUNet
from networks.morph_unet import MorphUNet
from utilities.gate_train_diag import GateTrainDiag, summary_line


def test_ctx_identity_then_both_branches_learn():
    torch.manual_seed(0)
    gate = MorphAttentionGate(4, source="ctx")
    x, g = (torch.randn(2, 4, 8, 8, requires_grad=True) for _ in range(2))
    y = gate(x, g)
    assert torch.equal(y, x)
    y.square().mean().backward()
    assert gate.gate.weight.grad.abs().sum() > 0
    for grad in (gate.ctx_in.weight.grad, gate.ctx_in.bias.grad, gate.morph.se.grad, g.grad):
        assert torch.count_nonzero(grad) == 0

    torch.optim.SGD(gate.parameters(), lr=0.1).step()
    gate.zero_grad()
    gate(x, g).square().mean().backward()
    wh, wg = gate.ctx_in.weight.grad.split((8, 4), dim=1)
    for grad in (wh, wg, gate.morph.se.grad, g.grad):
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_ctx_requires_matching_decoder_and_identity_init():
    gate = MorphAttentionGate(4, source="ctx")
    x = torch.randn(1, 4, 8, 8)
    with pytest.raises(ValueError, match="decoder"):
        gate(x)
    with pytest.raises(ValueError, match="shape"):
        gate(x, x[:, :3])
    with pytest.raises(ValueError, match="warm"):
        MorphAttentionGate(4, source="ctx", warm=0.5)


def test_ctx_matches_baseline_at_init_and_keeps_legacy_checkpoints():
    kw = dict(num_classes=3, fs=4, config="none")
    torch.manual_seed(1)
    baseline = MorphUNet(**kw).eval()
    torch.manual_seed(1)
    net = MorphAttentionUNet(**kw, attn_src="ctx").eval()
    net.set_beta(17.5)
    x = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(net(x), baseline(x), rtol=0, atol=0)
    for c, gate in zip((4, 8, 16, 32), (net.att1, net.att2, net.att3, net.att4)):
        assert gate.morph.beta == 17.5
        assert gate.ctx_in.weight.shape == (c, 3 * c, 1, 1)
        assert gate.gate.weight.shape == (c, c, 1, 1)
        assert sum(p.numel() for p in gate.parameters()) == 4 * c * c + 11 * c
    MorphAttentionUNet(**kw, attn_src="ctx").load_state_dict(net.state_dict(), strict=True)
    for source in ("self", "cross"):
        legacy = MorphAttentionGate(4, source=source)
        assert set(legacy.state_dict()) == {"morph.se", "morph.beta", "gate.weight", "gate.bias"}
        with pytest.raises(RuntimeError):
            legacy.load_state_dict(net.att1.state_dict(), strict=True)


def measured_step(model, diag, step, *inputs, target=None):
    model.zero_grad()
    diag.arm(step, target)
    try:
        y = model(*inputs)
    finally:
        diag.disarm()
    y.square().mean().backward()
    diag.after_backward()
    return y


def test_ctx_forward_and_diagnostics_against_full_maps():
    torch.manual_seed(2)
    gate = MorphAttentionGate(4, source="ctx")
    with torch.no_grad():
        for p in (gate.morph.se, gate.ctx_in.bias, gate.gate.weight, gate.gate.bias):
            p.normal_(std=0.3)
    x, g = torch.randn(2, 2, 4, 8, 9)
    diag = GateTrainDiag(gate, every=1, pixels=100, verbose=False)
    diag.begin_epoch(2)
    y = measured_step(gate, diag, 1, x, g)
    row, = diag.end_epoch(2)
    diag.close()
    assert row["n_positions"] == 2 * 8 * 9

    # Compare sampled linear operations with independent full-resolution convolutions.
    with torch.no_grad():
        th, bh = gate.morph.tophat_bothat(x)
        wh, wg = gate.ctx_in.weight.split((8, 4), dim=1)
        h = F.conv2d(torch.cat((th, bh), dim=1), wh)
        d = F.conv2d(g, wg)
        b = gate.ctx_in.bias.view(1, -1, 1, 1)
        q = gate.gate(torch.relu(h + d + b))
        alpha = 2 * q.sigmoid()
        torch.testing.assert_close(y, x * alpha)
        no_g = 2 * gate.gate(torch.relu(h + b)).sigmoid()
        no_h = 2 * gate.gate(torch.relu(d + b)).sigmoid()
        gw = gate.ctx_in.weight.grad
        for key, v in (("rms_th", th), ("rms_bh", bh), ("rms_g", g), ("rms_h_proj", h),
                       ("rms_g_proj", d), ("grad_rms_wh", gw[:, :8]), ("grad_rms_wg", gw[:, 8:]),
                       ("grad_rms_psi", gate.gate.weight.grad)):
            assert row[key] == pytest.approx(v.square().mean().sqrt().item(), rel=1e-5)
        for key, v in (("delta_decoder", (alpha - no_g).abs()), ("delta_morph", (alpha - no_h).abs()),
                       ("relu_switch_g_frac", ((h + d + b > 0) ^ (h + b > 0)).float()),
                       ("gate_mean", alpha), ("logit_mean", q)):
            assert row[key] == pytest.approx(v.mean().item(), abs=1e-6)


@pytest.mark.parametrize("checkpoint", [True, False])
def test_ctx_sampling_preserves_rng_output_and_gradients(checkpoint):
    torch.manual_seed(3)
    net = MorphAttentionUNet(num_classes=3, fs=4, config="none", attn_src="ctx", checkpoint=checkpoint)
    with torch.no_grad():
        for gate in (net.att1, net.att2, net.att3, net.att4):
            gate.gate.weight.normal_(std=0.1)
    ref = deepcopy(net)
    x = torch.randn(2, 1, 32, 32)
    expected = ref(x)
    expected.square().mean().backward()

    target = torch.zeros(2, 1, 32, 32, dtype=torch.long)
    target[0, 0, 7, 7] = 1  # a single vessel pixel must survive down to att4
    diag = GateTrainDiag(net, every=2, pixels=8, verbose=False)
    diag.begin_epoch(2)
    rng = torch.get_rng_state()
    actual = measured_step(net, diag, 2, x, target=target)
    rows = diag.end_epoch(2)
    diag.close()
    assert torch.equal(rng, torch.get_rng_state())
    assert [r["level"] for r in rows] == ["att1", "att2", "att3", "att4"]
    for level, row in enumerate(rows):
        assert row["n_steps"] == 1 and row["n_positions"] == 8
        assert row["vessel_n_images"] == 1 and row["vessel_n_positions"] == 2
        assert row["vessel_coverage"] == 1 / 4**level
        assert row["tumour_n_positions"] == 0 and row.get("tumour_gate_mean") is None
    assert torch.equal(actual, expected)
    for p, q in zip(net.parameters(), ref.parameters()):
        assert torch.equal(p.grad, q.grad)


def test_ctx_foreground_is_separate_from_uniform():
    gate = MorphAttentionGate(1, source="ctx")
    with torch.no_grad():
        gate.ctx_in.weight.zero_()
        gate.ctx_in.weight[:, 2] = 1
        gate.gate.weight.fill_(1)
    labels = torch.zeros(1, 1, 32, 32, dtype=torch.long)
    labels[0, 0, 0, :2] = torch.tensor([1, 2])
    diag = GateTrainDiag(gate, every=1, pixels=256, verbose=False)
    diag.begin_epoch(2)
    measured_step(gate, diag, 1, torch.ones_like(labels).float(), labels.float(), target=labels)
    row, = diag.end_epoch(2)
    diag.close()
    assert row["n_positions"] == 128 and row["gate_mean"] < 1.05
    assert row["background_gate_mean"] == 1
    for label, region in enumerate(("vessel", "tumour"), 1):
        assert row[f"{region}_n_positions"] == 64
        assert row[f"{region}_gate_mean"] == pytest.approx(2 * torch.sigmoid(torch.tensor(float(label))).item())


@pytest.mark.parametrize("every", [1, 2, 50])
def test_ctx_initial_snapshot_schedule_and_resume(tmp_path, every):
    torch.manual_seed(4)
    path = tmp_path / "diag.csv"
    gate = MorphAttentionGate(4, source="ctx", beta=12.5)
    x, g = torch.randn(2, 2, 4, 8, 8)
    diag = GateTrainDiag(gate, every=every, pixels=7, csv_path=path, verbose=False)
    diag.begin_epoch(1)
    assert [i for i in range(1, 251) if diag.wants(i)] == sorted({1, *range(every, 251, every)})
    measured_step(gate, diag, 1, x, g)
    with path.open() as f:
        initial, = csv.DictReader(f)
    assert initial["epoch"] == "0" and float(initial["beta"]) == 12.5
    assert float(initial["gate_mean"]) == 1 and float(initial["grad_rms_psi"]) > 0
    for key in ("grad_rms_wh", "grad_rms_wg", "delta_decoder", "delta_morph"):
        assert float(initial[key]) == 0
    torch.optim.SGD(gate.parameters(), lr=0.1).step()
    measured_step(gate, diag, max(2, every), x, g)
    row, = diag.end_epoch(1, beta=12.5)
    assert row["n_steps"] == (2 if every == 1 else 1)
    assert row["n_positions"] == 14 * row["n_steps"]
    assert row["delta_decoder"] > 0 and row["delta_morph"] > 0
    diag.begin_epoch(2)
    assert diag.wants(1) == (every == 1)
    measured_step(gate, diag, every, x, g)
    diag.end_epoch(2)
    diag.close()

    resumed = GateTrainDiag(gate, every=every, csv_path=path, verbose=False)
    resumed.prepare_csv(resumed=True, start_epoch=2)
    with path.open() as f:
        assert [r["epoch"] for r in csv.DictReader(f)] == ["0", "1"]
    resumed.close()


# ----- ctx_lin: the self gate plus a linear decoder term ------------------------------------------------------------
def test_ctx_lin_starts_at_identity_and_learns_both_blocks_at_once():
    torch.manual_seed(5)
    gate = MorphAttentionGate(4, source="ctx_lin")
    assert set(gate.state_dict()) == {"morph.se", "morph.beta", "gate.weight", "gate.bias"}
    assert gate.gate.weight.shape == (4, 12, 1, 1) and torch.count_nonzero(gate.gate.weight) == 0
    x, g = (torch.randn(2, 4, 8, 8, requires_grad=True) for _ in range(2))
    y = gate(x, g)
    assert torch.equal(y, x)
    y.square().mean().backward()
    wh, wg = gate.gate.weight.grad.split((8, 4), dim=1)
    assert wh.abs().sum() > 0 and wg.abs().sum() > 0          # no zero psi in front: both blocks learn at step 1
    for grad in (gate.morph.se.grad, g.grad):                 # the zero conv still blocks the paths into the inputs
        assert torch.count_nonzero(grad) == 0
    with pytest.raises(ValueError, match="warm"):
        MorphAttentionGate(4, source="ctx_lin", warm=0.5)
    with pytest.raises(ValueError, match="decoder"):
        gate(x)
    with pytest.raises(ValueError, match="shape"):
        gate(x, g[:, :3])


def test_ctx_lin_is_the_self_gate_plus_a_decoder_term():
    torch.manual_seed(6)
    self_gate = MorphAttentionGate(4, source="self").double()
    with torch.no_grad():
        for p in (self_gate.morph.se, self_gate.gate.weight, self_gate.gate.bias):
            p.normal_(std=0.3)
    lin = MorphAttentionGate(4, source="ctx_lin").double()
    with torch.no_grad():
        lin.morph.se.copy_(self_gate.morph.se)
        lin.gate.bias.copy_(self_gate.gate.bias)
        lin.gate.weight[:, :8].copy_(self_gate.gate.weight)
    x, g = torch.randn(2, 2, 4, 8, 9, dtype=torch.float64)
    torch.testing.assert_close(lin(x, g), self_gate(x, g))     # W_g = 0: exactly the self gate
    with torch.no_grad():
        lin.gate.weight[:, 8:].normal_(std=0.3)
        th, bh = lin.morph.tophat_bothat(x)
        wh, wg = lin.gate.weight.split((8, 4), dim=1)
        z = F.conv2d(torch.cat((th, bh), dim=1), wh) + F.conv2d(g, wg) + lin.gate.bias.view(1, -1, 1, 1)
    torch.testing.assert_close(lin(x, g), x * 2 * torch.sigmoid(z))
    assert not torch.allclose(lin(x, g), self_gate(x, g))


def test_ctx_lin_unet_parameters_baseline_start_and_strict_loading():
    kw = dict(num_classes=3, fs=4, config="none")
    torch.manual_seed(1)
    baseline = MorphUNet(**kw).eval()
    torch.manual_seed(1)
    net = MorphAttentionUNet(**kw, attn_src="ctx_lin").eval()
    x = torch.randn(2, 1, 32, 32)
    with torch.no_grad():
        torch.testing.assert_close(net(x), baseline(x), rtol=0, atol=0)
    for c, gate in zip((4, 8, 16, 32), (net.att1, net.att2, net.att3, net.att4)):
        assert gate.gate.weight.shape == (c, 3 * c, 1, 1)
        assert sum(p.numel() for p in gate.parameters()) == 3 * c * c + 10 * c
    MorphAttentionUNet(**kw, attn_src="ctx_lin").load_state_dict(net.state_dict(), strict=True)
    for other in ("self", "ctx"):                              # a ctx_lin checkpoint never loads as another arm
        with pytest.raises(RuntimeError):
            MorphAttentionUNet(**kw, attn_src=other).load_state_dict(net.state_dict(), strict=True)
    full = MorphAttentionUNet(num_classes=3, fs=64, config="none", attn_src="ctx_lin")
    assert sum(p.numel() for p in full.parameters()) == 32_084_803


def test_ctx_lin_diagnostics_against_full_maps():
    torch.manual_seed(7)
    gate = MorphAttentionGate(4, source="ctx_lin")
    with torch.no_grad():
        for p in (gate.morph.se, gate.gate.weight, gate.gate.bias):
            p.normal_(std=0.3)
    x, g = torch.randn(2, 2, 4, 8, 9)
    diag = GateTrainDiag(gate, every=1, pixels=100, verbose=False)
    diag.begin_epoch(2)
    y = measured_step(gate, diag, 1, x, g)
    row, = diag.end_epoch(2)
    diag.close()
    assert row["n_positions"] == 2 * 8 * 9
    assert row["relu_active_frac"] is None and row["relu_switch_g_frac"] is None and row["grad_rms_psi"] is None
    assert (row["n_grad_steps_wh"], row["n_grad_steps_wg"], row["n_grad_steps_psi"]) == (1, 1, 0)
    assert "relu" not in summary_line([row])
    with torch.no_grad():
        th, bh = gate.morph.tophat_bothat(x)
        wh, wg = gate.gate.weight.split((8, 4), dim=1)
        h = F.conv2d(torch.cat((th, bh), dim=1), wh)
        d = F.conv2d(g, wg)
        b = gate.gate.bias.view(1, -1, 1, 1)
        alpha = 2 * (h + d + b).sigmoid()
        torch.testing.assert_close(y, x * alpha)
        gw = gate.gate.weight.grad
        for key, v in (("rms_h_proj", h), ("rms_g_proj", d), ("grad_rms_wh", gw[:, :8]), ("grad_rms_wg", gw[:, 8:])):
            assert row[key] == pytest.approx(v.square().mean().sqrt().item(), rel=1e-5)
        for key, v in (("delta_decoder", (alpha - 2 * (h + b).sigmoid()).abs()),
                       ("delta_morph", (alpha - 2 * (d + b).sigmoid()).abs()),
                       ("gate_mean", alpha), ("logit_mean", h + d + b)):
            assert row[key] == pytest.approx(v.mean().item(), abs=1e-6)


def test_ctx_lin_initial_snapshot(tmp_path):
    torch.manual_seed(8)
    path = tmp_path / "diag.csv"
    gate = MorphAttentionGate(4, source="ctx_lin")
    x, g = torch.randn(2, 2, 4, 8, 8)
    diag = GateTrainDiag(gate, every=50, pixels=7, csv_path=path, verbose=False)
    diag.begin_epoch(1)
    measured_step(gate, diag, 1, x, g)
    diag.close()
    with path.open() as f:
        row, = csv.DictReader(f)
    assert row["epoch"] == "0" and float(row["gate_mean"]) == 1
    assert float(row["delta_decoder"]) == 0 and float(row["delta_morph"]) == 0
    assert float(row["grad_rms_wh"]) > 0 and float(row["grad_rms_wg"]) > 0   # unlike ctx: learns from step 1
    assert row["grad_rms_psi"] == "" and row["relu_active_frac"] == "" and row["relu_switch_g_frac"] == ""
