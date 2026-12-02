import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from data import CLIP_SAMPLES, SCENARIO_DT, SCENARIO_FE_ST, create_automotive_mix, run_stage1_cpp_batch
from dsp import HOP_SIZE, SAMPLE_RATE, STFT256
from model import (
    EcnrLoss,
    ErbGruPostFilter,
    extract_erb_features,
    export_erbgru_bin,
    load_erbgru_bin,
    make_erb_filterbanks,
    make_sqrt_hann_window,
    run_erbgru_numpy,
)


def _ensure_cpp_cli() -> Path:
    cli = ROOT / "cpp" / "build" / "cabin_ecnr_pbfdaf.exe"
    if not cli.exists():
        subprocess.run(["mingw32-make", "-C", str(ROOT / "cpp")], check=True)
    assert cli.exists()
    return cli


def test_erb_filterbank_unity_and_shapes() -> None:
    fb_fwd, fb_inv = make_erb_filterbanks()
    assert fb_fwd.shape == (32, 129)
    assert fb_inv.shape == (129, 32)
    assert np.max(np.abs(fb_fwd.sum(axis=1) - 1.0)) < 1e-6
    assert np.max(np.abs(fb_inv @ np.ones(32, dtype=np.float32) - 1.0)) < 1e-6


def test_torch_stft_matches_streaming_stft256() -> None:
    rng = np.random.default_rng(7)
    n_blocks = 16
    wav = rng.uniform(-0.8, 0.8, size=n_blocks * HOP_SIZE).astype(np.float32)

    stft = STFT256()
    specs_stream = np.stack([stft.analyze(wav[b * HOP_SIZE : (b + 1) * HOP_SIZE]) for b in range(n_blocks)], axis=1)

    win = make_sqrt_hann_window(256)
    specs_torch = torch.stft(
        torch.from_numpy(wav),
        n_fft=256,
        hop_length=128,
        win_length=256,
        window=win,
        center=True,
        pad_mode="constant",
        return_complex=True,
    ).numpy()[:, :n_blocks]

    max_err = float(np.max(np.abs(specs_stream - specs_torch)))
    assert max_err < 1e-5, f"torch.stft vs STFT256 mismatch: {max_err}"


def test_erbgru_param_count_and_strict_causality() -> None:
    model = ErbGruPostFilter().eval()
    n_params = model.count_parameters()
    assert 180_000 < n_params < 250_000, f"Unexpected parameter count: {n_params}"

    torch.manual_seed(0)
    feats_a = torch.randn(2, 40, 96)
    feats_b = feats_a.clone()
    t0 = 20
    feats_b[:, t0:, :] += 5.0 * torch.randn_like(feats_b[:, t0:, :])

    with torch.no_grad():
        ga, _, _ = model.forward_gains(feats_a)
        gb, _, _ = model.forward_gains(feats_b)

    past_diff = float(torch.max(torch.abs(ga[:, :t0, :] - gb[:, :t0, :])).item())
    assert past_diff == 0.0, f"Non-causal leakage detected: {past_diff}"


def test_erbgru_streaming_matches_batch() -> None:
    model = ErbGruPostFilter().eval()
    torch.manual_seed(42)
    feats = torch.randn(1, 30, 96)

    with torch.no_grad():
        g_batch, _, _ = model.forward_gains(feats)
        h1, h2 = None, None
        steps = []
        for t in range(feats.shape[1]):
            g_t, h1, h2 = model.forward_step(feats[0, t], h1, h2)
            steps.append(g_t)
        g_stream = torch.stack(steps, dim=0)

    max_err = float(torch.max(torch.abs(g_batch.squeeze(0) - g_stream)).item())
    assert max_err < 1e-5, f"Streaming vs batch mismatch: {max_err}"


def test_bin_export_and_numpy_parity(tmp_path: Path) -> None:
    model = ErbGruPostFilter().eval()
    bin_path = tmp_path / "erbgru.bin"
    nbytes = export_erbgru_bin(model, bin_path)
    assert 100_000 < nbytes < 1_000_000, f"Unexpected binary size: {nbytes}"

    weights = load_erbgru_bin(bin_path)
    rng = np.random.default_rng(11)
    e_wav = torch.from_numpy(rng.standard_normal((1, 8192)).astype(np.float32) * 0.1)
    x_wav = torch.from_numpy(rng.standard_normal((1, 8192)).astype(np.float32) * 0.1)
    yhat_wav = torch.from_numpy(rng.standard_normal((1, 8192)).astype(np.float32) * 0.1)

    with torch.no_grad():
        feats = extract_erb_features(model._stft(e_wav), model._stft(x_wav), model._stft(yhat_wav), model.fb_forward)
        gains_pt, _, _ = model.forward_gains(feats)

    gains_np = run_erbgru_numpy(weights, feats.squeeze(0).numpy())
    max_err = float(np.max(np.abs(gains_pt.squeeze(0).numpy() - gains_np)))
    assert max_err < 1e-5, f"PyTorch vs NumPy .bin parity error: {max_err}"


def test_loss_and_smoke_train_step() -> None:
    torch.manual_seed(123)
    model = ErbGruPostFilter()
    criterion = EcnrLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)

    # Batch of 2: clip 0 = FE-ST (target=0), clip 1 = DT (target=sine speech proxy)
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

    assert losses[-1] < losses[0], f"Expected loss to decrease across smoke steps: {losses}"


def test_automotive_mix_generator_with_cpp_pbfdkf() -> None:
    cli = _ensure_cpp_cli()
    week1_dir = ROOT / "samples" / "week1_pbfdaf"
    far_wav = week1_dir / "case1_single_talk_linear" / "00_farend.wav"
    near_wav = week1_dir / "case2_double_talk" / "00_nearend_clean.wav"
    assert far_wav.exists() and near_wav.exists()

    rng = np.random.default_rng(55)
    items = [
        create_automotive_mix([near_wav], [far_wav], [], SCENARIO_FE_ST, rng),
        create_automotive_mix([near_wav], [far_wav], [], SCENARIO_DT, rng),
    ]
    e_arr, x_arr, yhat_arr, tgt_arr, mic_arr, scen_arr = run_stage1_cpp_batch(cli, items, num_workers=2)

    assert e_arr.shape == (2, CLIP_SAMPLES)
    assert x_arr.shape == (2, CLIP_SAMPLES)
    assert yhat_arr.shape == (2, CLIP_SAMPLES)
    assert tgt_arr.shape == (2, CLIP_SAMPLES)
    assert mic_arr.shape == (2, CLIP_SAMPLES)
    assert list(scen_arr) == [SCENARIO_FE_ST, SCENARIO_DT]
    assert np.all(np.isfinite(e_arr)) and np.all(np.isfinite(yhat_arr))
    assert float(np.max(np.abs(tgt_arr[0]))) == 0.0
    assert float(np.sqrt(np.mean(tgt_arr[1] ** 2))) > 1e-3
