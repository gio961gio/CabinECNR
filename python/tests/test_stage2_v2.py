import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from data import CLIP_SAMPLES, SCENARIO_DT, SCENARIO_FE_ST, create_automotive_mix, run_stage1_cpp_batch
from dsp import HOP_SIZE, SAMPLE_RATE
from model import (
    DF_BINS,
    DF_ORDER,
    V2_INPUT_DIM,
    DeepFilterEcnr,
    EcnrLoss,
    export_deepfilter_bin,
    extract_v2_features,
    load_deepfilter_bin,
    run_deepfilter_numpy,
)


def _ensure_cpp_cli() -> Path:
    cli = ROOT / "cpp" / "build" / "cabin_ecnr_pbfdaf.exe"
    if not cli.exists():
        subprocess.run(["mingw32-make", "-C", str(ROOT / "cpp")], check=True)
    assert cli.exists()
    return cli


def test_deepfilter_param_count_and_strict_causality() -> None:
    model = DeepFilterEcnr().eval()
    n_params = model.count_parameters()
    assert 350_000 < n_params < 500_000, f"Unexpected v2 parameter count: {n_params}"

    # 1. Verify frame-level feature extraction + RNN/DF causality with 0 lookahead
    torch.manual_seed(0)
    k0 = 20
    t0 = k0 * HOP_SIZE  # 2560 samples
    n_samples = 40 * HOP_SIZE

    e_a = torch.randn(2, n_samples) * 0.1
    x_a = torch.randn(2, n_samples) * 0.1
    yh_a = torch.randn(2, n_samples) * 0.1

    e_b = e_a.clone()
    x_b = x_a.clone()
    yh_b = yh_a.clone()
    e_b[:, t0:] += 2.0 * torch.randn_like(e_b[:, t0:])
    x_b[:, t0:] += 2.0 * torch.randn_like(x_b[:, t0:])
    yh_b[:, t0:] += 2.0 * torch.randn_like(yh_b[:, t0:])

    with torch.no_grad():
        fa = extract_v2_features(model._stft(e_a), model._stft(x_a), model._stft(yh_a), model.fb_forward)
        fb = extract_v2_features(model._stft(e_b), model._stft(x_b), model._stft(yh_b), model.fb_forward)
        assert fa.shape[-1] == V2_INPUT_DIM
        feat_diff = float(torch.max(torch.abs(fa[:, :k0, :] - fb[:, :k0, :])).item())
        assert feat_diff == 0.0, f"Feature lookahead leakage detected: {feat_diff}"

        wav_a, _ = model(e_a, x_a, yh_a)
        wav_b, _ = model(e_b, x_b, yh_b)

    # Full end-to-end waveform samples < t0 - hop cannot see future samples at >= t0
    wav_diff = float(torch.max(torch.abs(wav_a[:, : t0 - HOP_SIZE] - wav_b[:, : t0 - HOP_SIZE])).item())
    assert wav_diff == 0.0, f"End-to-end DeepFilter waveform leakage detected: {wav_diff}"


def test_deepfilter_streaming_matches_batch() -> None:
    model = DeepFilterEcnr().eval()
    torch.manual_seed(42)
    feats = torch.randn(1, 30, V2_INPUT_DIM)

    with torch.no_grad():
        g_b, dw_b, wy_b, _, _ = model.forward_frame_params(feats)
        h1, h2 = None, None
        gs, dws, wys = [], [], []
        for t in range(feats.shape[1]):
            g_t, dw_t, wy_t, h1, h2 = model.forward_step(feats[0, t], h1, h2)
            gs.append(g_t)
            dws.append(dw_t)
            wys.append(wy_t)
        g_s = torch.stack(gs, dim=0)
        dw_s = torch.stack(dws, dim=0)
        wy_s = torch.stack(wys, dim=0)

    assert float(torch.max(torch.abs(g_b.squeeze(0) - g_s)).item()) < 1e-5
    assert float(torch.max(torch.abs(dw_b.squeeze(0) - dw_s)).item()) < 1e-5
    assert float(torch.max(torch.abs(wy_b.squeeze(0) - wy_s)).item()) < 1e-5


def test_v2_bin_export_and_numpy_parity(tmp_path: Path) -> None:
    model = DeepFilterEcnr().eval()
    bin_path = tmp_path / "deepfilter_v2.bin"
    nbytes = export_deepfilter_bin(model, bin_path)
    assert 1_000_000 < nbytes < 2_500_000, f"Unexpected v2 binary size: {nbytes}"

    weights = load_deepfilter_bin(bin_path)
    assert weights["df_bins"] == DF_BINS
    assert weights["df_order"] == DF_ORDER

    rng = np.random.default_rng(19)
    e_wav = torch.from_numpy(rng.standard_normal((1, 8192)).astype(np.float32) * 0.1)
    x_wav = torch.from_numpy(rng.standard_normal((1, 8192)).astype(np.float32) * 0.1)
    yhat_wav = torch.from_numpy(rng.standard_normal((1, 8192)).astype(np.float32) * 0.1)

    with torch.no_grad():
        feats = extract_v2_features(
            model._stft(e_wav), model._stft(x_wav), model._stft(yhat_wav), model.fb_forward
        )
        g_pt, dw_pt, wy_pt, _, _ = model.forward_frame_params(feats)

    g_np, dw_np, wy_np = run_deepfilter_numpy(weights, feats.squeeze(0).numpy())
    assert float(np.max(np.abs(g_pt.squeeze(0).numpy() - g_np))) < 1e-5
    assert float(np.max(np.abs(dw_pt.squeeze(0).numpy() - dw_np))) < 1e-5
    assert float(np.max(np.abs(wy_pt.squeeze(0).numpy() - wy_np))) < 1e-5


def test_v2_loss_and_smoke_train_step() -> None:
    torch.manual_seed(123)
    model = DeepFilterEcnr()
    criterion = EcnrLoss(complex_weight=0.7, over_supp_weight=1.4)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)

    t = torch.arange(16000, dtype=torch.float32) / float(SAMPLE_RATE)
    speech = 0.15 * torch.sin(2.0 * torch.pi * 320.0 * t)
    e_wav = torch.stack([0.08 * torch.randn(16000), speech + 0.05 * torch.randn(16000)], dim=0)
    x_wav = 0.1 * torch.randn(2, 16000)
    yhat_wav = 0.05 * torch.randn(2, 16000)
    tgt_wav = torch.stack([torch.zeros(16000), speech], dim=0)

    losses = []
    for _ in range(3):
        opt.zero_grad()
        est, _ = model(e_wav, x_wav, yhat_wav)
        loss = criterion(est, tgt_wav)
        assert torch.isfinite(loss)
        loss.backward()
        for p in model.parameters():
            assert p.grad is not None and torch.all(torch.isfinite(p.grad))
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"Expected v2 loss to decrease across smoke steps: {losses}"


def test_v2_mix_generator_with_32_partition_cpp() -> None:
    cli = _ensure_cpp_cli()
    week1_dir = ROOT / "samples" / "week1_pbfdaf"
    far_wav = week1_dir / "case1_single_talk_linear" / "00_farend.wav"
    near_wav = week1_dir / "case2_double_talk" / "00_nearend_clean.wav"
    assert far_wav.exists() and near_wav.exists()

    rng = np.random.default_rng(88)
    items = [
        create_automotive_mix([near_wav], [far_wav], [], SCENARIO_FE_ST, rng, profile="v2"),
        create_automotive_mix([near_wav], [far_wav], [], SCENARIO_DT, rng, profile="v2"),
    ]
    e_arr, x_arr, yhat_arr, tgt_arr, mic_arr, scen_arr = run_stage1_cpp_batch(
        cli, items, num_workers=2, partitions=32
    )

    assert e_arr.shape == (2, CLIP_SAMPLES)
    assert x_arr.shape == (2, CLIP_SAMPLES)
    assert yhat_arr.shape == (2, CLIP_SAMPLES)
    assert tgt_arr.shape == (2, CLIP_SAMPLES)
    assert mic_arr.shape == (2, CLIP_SAMPLES)
    assert list(scen_arr) == [SCENARIO_FE_ST, SCENARIO_DT]
    assert np.all(np.isfinite(e_arr)) and np.all(np.isfinite(yhat_arr))
    assert float(np.max(np.abs(tgt_arr[0]))) == 0.0
    assert float(np.sqrt(np.mean(tgt_arr[1] ** 2))) > 1e-3
