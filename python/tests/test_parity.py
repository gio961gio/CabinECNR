import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dsp import HOP_SIZE, SAMPLE_RATE, STFT256, TwoPathPBFDAF, TwoPathPBFDKF, compute_erle_db, compute_snr_db
from dsp.config import PbfdkfConfig


def _ensure_cpp_cli() -> Path:
    cli = ROOT / "cpp" / "build" / "cabin_ecnr_pbfdaf.exe"
    if not cli.exists():
        subprocess.run(["mingw32-make", "-C", str(ROOT / "cpp")], check=True)
    assert cli.exists(), f"Missing C++ CLI binary at {cli}"
    return cli


def _make_cabin_rir(rng: np.random.Generator, length: int = 960, delay: int = 160, tau: float = 160.0) -> np.ndarray:
    h = np.zeros(length, dtype=np.float32)
    n = np.arange(delay, length, dtype=np.float32)
    env = np.exp(-(n - delay) / np.float32(tau))
    h[delay:] = rng.standard_normal(length - delay).astype(np.float32) * env
    energy = float(np.sum(h.astype(np.float64) ** 2))
    h *= np.float32(0.6 / np.sqrt(energy + 1e-12))
    return h


def _make_colored_signal(rng: np.random.Generator, n_samples: int, scale: float = 0.25) -> np.ndarray:
    raw = rng.standard_normal(n_samples).astype(np.float32) * np.float32(scale)
    out = np.empty(n_samples, dtype=np.float32)
    prev = np.float32(0.0)
    for i in range(n_samples):
        prev = np.float32(0.75) * prev + np.float32(0.6) * raw[i]
        out[i] = np.clip(prev, -0.95, 0.95)
    return out


def _run_cpp_cli(cli: Path, tmp_dir: Path, mic: np.ndarray, farend: np.ndarray, algo: str) -> np.ndarray:
    mic_wav = tmp_dir / "mic.wav"
    far_wav = tmp_dir / "farend.wav"
    out_wav = tmp_dir / "out.wav"
    sf.write(mic_wav, mic.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
    sf.write(far_wav, farend.astype(np.float32), SAMPLE_RATE, subtype="FLOAT")
    subprocess.run(
        [str(cli), str(mic_wav), str(far_wav), str(out_wav), "--algo", algo, "--float32"],
        check=True,
        capture_output=True,
        text=True,
    )
    out_cpp, sr = sf.read(out_wav, dtype="float32")
    assert sr == SAMPLE_RATE
    return out_cpp


def test_python_stft_perfect_reconstruction_and_latency() -> None:
    stft = STFT256()
    rng = np.random.default_rng(123)
    n_blocks = 24
    total_len = n_blocks * HOP_SIZE
    sig = np.zeros(total_len, dtype=np.float32)
    sig[:-HOP_SIZE] = rng.uniform(-0.8, 0.8, size=total_len - HOP_SIZE).astype(np.float32)

    out = np.zeros(total_len, dtype=np.float32)
    for b in range(n_blocks):
        s = b * HOP_SIZE
        spec = stft.analyze(sig[s : s + HOP_SIZE])
        out[s : s + HOP_SIZE] = stft.synthesize(spec)

    max_err = float(np.max(np.abs(out[HOP_SIZE:] - sig[:-HOP_SIZE])))
    assert max_err < 1e-5

    stft.reset()
    imp = np.zeros(HOP_SIZE, dtype=np.float32)
    imp[0] = 1.0
    out0 = stft.synthesize(stft.analyze(imp))
    out1 = stft.synthesize(stft.analyze(np.zeros(HOP_SIZE, dtype=np.float32)))
    assert float(np.max(np.abs(out0))) < 1e-6
    assert abs(float(out1[0]) - 1.0) < 1e-5


@pytest.mark.parametrize("algo", ["pbfdaf", "pbfdkf"])
@pytest.mark.parametrize("scenario", ["linear_single_talk", "double_talk", "nonlinear_and_car_noise", "echo_path_change"])
def test_python_cpp_aec_parity(tmp_path: Path, algo: str, scenario: str) -> None:
    cli = _ensure_cpp_cli()
    rng = np.random.default_rng(2026)

    n_samples = 4 * SAMPLE_RATE + 37  # non-multiple of 128 to exercise tail padding
    farend = _make_colored_signal(rng, n_samples, scale=0.25)
    rir = _make_cabin_rir(rng)

    if scenario == "linear_single_talk":
        echo = np.convolve(farend, rir)[:n_samples].astype(np.float32)
        mic = echo
        nearend = np.zeros_like(mic)
    elif scenario == "double_talk":
        echo = np.convolve(farend, rir)[:n_samples].astype(np.float32)
        t = np.arange(n_samples, dtype=np.float32) / np.float32(SAMPLE_RATE)
        nearend = np.zeros(n_samples, dtype=np.float32)
        dt_start = 2 * SAMPLE_RATE
        env = 0.5 * (1.0 + np.sin(2.0 * np.pi * 3.0 * t[dt_start:]))
        nearend[dt_start:] = (
            env * (0.16 * np.sin(2.0 * np.pi * 290.0 * t[dt_start:]) + 0.09 * np.sin(2.0 * np.pi * 640.0 * t[dt_start:]))
        ).astype(np.float32)
        mic = (echo + nearend).astype(np.float32)
    elif scenario == "nonlinear_and_car_noise":
        far_nl = np.tanh(np.float32(2.0) * farend) / np.float32(2.0)
        echo = np.convolve(far_nl, rir)[:n_samples].astype(np.float32)
        t = np.arange(n_samples, dtype=np.float32) / np.float32(SAMPLE_RATE)
        noise_white = rng.standard_normal(n_samples).astype(np.float32) * np.float32(0.03)
        car_noise = np.empty(n_samples, dtype=np.float32)
        lp = np.float32(0.0)
        for i in range(n_samples):
            lp = np.float32(0.92) * lp + np.float32(0.08) * noise_white[i]
            car_noise[i] = lp + np.float32(0.015) * np.sin(np.float32(2.0 * np.pi * 85.0) * t[i])
        nearend = np.zeros(n_samples, dtype=np.float32)
        dt_start = 2 * SAMPLE_RATE
        nearend[dt_start:] = (0.15 * np.sin(2.0 * np.pi * 310.0 * t[dt_start:])).astype(np.float32)
        mic = (echo + car_noise + nearend).astype(np.float32)
    else:
        rir_b = _make_cabin_rir(np.random.default_rng(999), length=1024, delay=240, tau=180.0)
        echo_a = np.convolve(farend, rir)[:n_samples].astype(np.float32)
        echo_b = np.convolve(farend, rir_b)[:n_samples].astype(np.float32)
        half = n_samples // 2
        mic = np.concatenate([echo_a[:half], echo_b[half:]]).astype(np.float32)
        nearend = np.zeros_like(mic)

    py_aec = TwoPathPBFDKF() if algo == "pbfdkf" else TwoPathPBFDAF()
    out_py = py_aec.process(mic, farend)
    out_cpp = _run_cpp_cli(cli, tmp_path, mic, farend, algo)

    assert len(out_py) == len(out_cpp) == n_samples
    max_abs_err = float(np.max(np.abs(out_py - out_cpp)))
    assert max_abs_err < 1e-5, f"{algo}/{scenario}: Python vs C++ max_abs_err={max_abs_err}"

    half = n_samples // 2
    if scenario == "linear_single_talk":
        erle_ss = compute_erle_db(mic[half:], out_cpp[half:])
        assert erle_ss > 20.0, f"{algo}: Expected steady-state ERLE > 20 dB, got {erle_ss:.2f} dB"
    elif scenario == "double_talk":
        in_snr = compute_snr_db(nearend[half:], mic[half:])
        out_snr = compute_snr_db(nearend[half:], out_cpp[half:])
        assert (out_snr - in_snr) > 10.0, f"{algo}: Double-talk SNR gain too low: {in_snr:.2f} -> {out_snr:.2f} dB"
    elif scenario == "echo_path_change" and algo == "pbfdkf":
        post_erle = compute_erle_db(mic[3 * SAMPLE_RATE :], out_cpp[3 * SAMPLE_RATE :])
        assert post_erle > 12.0, f"{algo}: Post-switch ERLE too low: {post_erle:.2f} dB"


def test_python_cpp_pbfdkf_32_partitions_parity(tmp_path: Path) -> None:
    cli = _ensure_cpp_cli()
    rng = np.random.default_rng(777)

    n_samples = 4 * SAMPLE_RATE
    farend = _make_colored_signal(rng, n_samples, scale=0.25)
    # Long 200 ms room tail (>128 ms) requiring 32 partitions (256 ms)
    rir = _make_cabin_rir(rng, length=3200, delay=320, tau=500.0)
    mic = np.convolve(farend, rir)[:n_samples].astype(np.float32)

    py_aec = TwoPathPBFDKF(PbfdkfConfig(num_partitions=32))
    out_py = py_aec.process(mic, farend)

    mic_wav = tmp_path / "mic32.wav"
    far_wav = tmp_path / "far32.wav"
    out_wav = tmp_path / "out32.wav"
    sf.write(mic_wav, mic, SAMPLE_RATE, subtype="FLOAT")
    sf.write(far_wav, farend, SAMPLE_RATE, subtype="FLOAT")
    subprocess.run(
        [str(cli), str(mic_wav), str(far_wav), str(out_wav), "--algo", "pbfdkf", "--partitions", "32", "--float32"],
        check=True,
        capture_output=True,
        text=True,
    )
    out_cpp, _ = sf.read(out_wav, dtype="float32")
    max_abs_err = float(np.max(np.abs(out_py - out_cpp)))
    assert max_abs_err < 1e-5, f"32-partition PBFDKF parity error: {max_abs_err}"
    assert compute_erle_db(mic[2 * SAMPLE_RATE :], out_cpp[2 * SAMPLE_RATE :]) > 25.0
