"""
Generate curated A/B/C/D demo audio WAVs and 4-panel spectrograms for docs/.
"""

import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import stft

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dsp import SAMPLE_RATE, compute_snr_db
from eval import DnsmosScorer, compute_pesq_score, compute_si_sdr_db, compute_stoi_score


def _write_pcm16(src_wav: Path, dst_wav: Path) -> np.ndarray:
    wav, sr = sf.read(src_wav, dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    assert sr == SAMPLE_RATE, f"Expected 16 kHz, got {sr} for {src_wav}"
    sf.write(dst_wav, np.clip(wav, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    return wav.astype(np.float32)


def _compute_log_spec(wav: np.ndarray, peak_ref: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f, t, z = stft(wav, fs=SAMPLE_RATE, window="hann", nperseg=512, noverlap=384, nfft=512)
    mag_db = 20.0 * np.log10(np.abs(z) / (peak_ref + 1e-12) + 1e-6)
    return t, f / 1000.0, np.clip(mag_db, -80.0, 0.0)


def _plot_4panel_spectrogram(
    tracks: List[Tuple[str, np.ndarray]],
    out_png: Path,
) -> None:
    # Shared reference scale anchored to Track A peak so attenuation reads consistently across panels.
    _, _, z0 = stft(tracks[0][1], fs=SAMPLE_RATE, window="hann", nperseg=512, noverlap=384, nfft=512)
    peak_ref = float(np.max(np.abs(z0)) + 1e-12)

    fig, axes = plt.subplots(2, 2, figsize=(8.75, 4.0), dpi=160, sharex=True, sharey=True)
    fig.patch.set_facecolor("#ffffff")
    im = None
    for idx, (ax, (title, sig)) in enumerate(zip(axes.flat, tracks)):
        t, f_khz, db = _compute_log_spec(sig, peak_ref)
        im = ax.pcolormesh(t, f_khz, db, vmin=-80.0, vmax=0.0, cmap="magma", shading="auto")
        ax.set_title(title, fontsize=9.5, fontweight="bold", color="#111318", loc="left", pad=4)
        ax.set_ylim(0.0, 8.0)
        ax.tick_params(colors="#525866", labelsize=8)
        for spine in ax.spines.values():
            spine.set_edgecolor("#e2e4e8")
        if idx % 2 == 0:
            ax.set_ylabel("Freq (kHz)", fontsize=8.5, color="#525866")
        if idx >= 2:
            ax.set_xlabel("Time (s)", fontsize=8.5, color="#525866")

    fig.subplots_adjust(left=0.075, right=0.90, top=0.92, bottom=0.12, hspace=0.28, wspace=0.08)
    cbar_ax = fig.add_axes([0.92, 0.14, 0.018, 0.75])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Rel. Magnitude (dB)", fontsize=8.5, color="#525866")
    cbar.ax.tick_params(labelsize=8, colors="#525866")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def main() -> None:
    cli_exe = ROOT / "cpp" / "build" / "cabin_ecnr.exe"
    w_v2 = ROOT / "weights" / "cabin_ecnr_v2_df.bin"
    dnsmos_onnx = ROOT / "weights" / "dnsmos" / "sig_bak_ovr.onnx"
    assert cli_exe.exists(), f"Missing {cli_exe}"
    assert w_v2.exists(), f"Missing {w_v2}"
    dns = DnsmosScorer(dnsmos_onnx) if dnsmos_onnx.exists() else None

    audio_dir = ROOT / "docs" / "assets" / "audio"
    spec_dir = ROOT / "docs" / "assets" / "spectrograms"
    audio_dir.mkdir(parents=True, exist_ok=True)
    spec_dir.mkdir(parents=True, exist_ok=True)

    # Ensure val_dt v2 output is generated cleanly
    val_dt_dir = ROOT / "samples" / "week2_hybrid" / "val_dt"
    val_dt_v2_tmp = audio_dir / "val_dt_v2.wav"
    subprocess.run(
        [
            str(cli_exe),
            str(val_dt_dir / "01_input.wav"),
            str(val_dt_dir / "00_farend.wav"),
            str(val_dt_v2_tmp),
            "--weights",
            str(w_v2),
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    cases: Dict[str, Tuple[Path, Dict[str, Path]]] = {
        "val_dt": (
            val_dt_dir / "00_nearend_clean.wav",
            {
                "input": val_dt_dir / "01_input.wav",
                "pbfdkf": val_dt_dir / "02_pbfdkf.wav",
                "v1": val_dt_dir / "03_hybrid.wav",
                "v2": val_dt_v2_tmp,
            },
        ),
        "case3": (
            ROOT / "samples" / "week2_hybrid" / "case3_nonlinear_and_car_noise" / "00_nearend_clean.wav",
            {
                "input": ROOT / "samples" / "week2_hybrid" / "case3_nonlinear_and_car_noise" / "01_input.wav",
                "pbfdkf": ROOT / "samples" / "week2_hybrid" / "case3_nonlinear_and_car_noise" / "02_pbfdkf.wav",
                "v1": ROOT / "samples" / "week2_hybrid" / "case3_nonlinear_and_car_noise" / "03_hybrid.wav",
                "v2": ROOT / "samples" / "week2_hybrid" / "case3_nonlinear_and_car_noise" / "05_hybrid_v2_cpp.wav",
            },
        ),
        "real_aec_dt": (
            Path(),
            {
                "input": ROOT / "samples" / "week3_final" / "real_aec_dt" / "01_input.wav",
                "pbfdkf": ROOT / "samples" / "week3_final" / "real_aec_dt" / "02_pbfdkf.wav",
                "v1": ROOT / "samples" / "week3_final" / "real_aec_dt" / "03_hybrid_cpp.wav",
                "v2": ROOT / "samples" / "week3_final" / "real_aec_dt" / "04_hybrid_v2_cpp.wav",
            },
        ),
        "live_desk": (
            Path(),
            {
                "input": ROOT / "samples" / "week3_final" / "user_real_take2_dt" / "01_input.wav",
                "pbfdkf": ROOT / "samples" / "week3_final" / "user_real_take2_dt" / "02_pbfdkf.wav",
                "v1": ROOT / "samples" / "week3_final" / "user_real_take2_dt" / "03_hybrid_cpp.wav",
                "v2": ROOT / "samples" / "week3_final" / "user_real_take2_dt" / "07_hybrid_v2_cpp.wav",
            },
        ),
    }

    labels = [
        ("input", "A: Mic Input"),
        ("pbfdkf", "B: Stage 1 (PBFDKF)"),
        ("v1", "C: Hybrid v1 (ERB-GRU)"),
        ("v2", "D: Hybrid v2 (DeepFilter-ECNR)"),
    ]

    for cid, (ref_path, src_map) in cases.items():
        loaded: List[Tuple[str, np.ndarray]] = []
        print(f"\n=== Demo Clip: {cid} ===")
        ref_sig = None
        if ref_path.is_file():
            ref_sig, _ = sf.read(ref_path, dtype="float32")
        sl = slice(32000, 144000) if cid == "case3" else slice(None)

        for key, title in labels:
            dst_wav = audio_dir / f"{cid}_{key}.wav"
            wav = _write_pcm16(src_map[key], dst_wav)
            loaded.append((title, wav))

            parts = []
            if ref_sig is not None:
                n = min(len(ref_sig), len(wav))
                r_eval = ref_sig[:n][sl]
                w_eval = wav[:n][sl]
                parts.append(f"SNR={compute_snr_db(r_eval, w_eval):.2f} dB")
                parts.append(f"SI-SDR={compute_si_sdr_db(r_eval, w_eval):.2f} dB")
                parts.append(f"STOI={compute_stoi_score(r_eval, w_eval):.3f}")
                pq = compute_pesq_score(r_eval, w_eval)
                if pq is not None:
                    parts.append(f"PESQ={pq:.2f}")
            if dns is not None:
                dm = dns.score(wav[sl] if ref_sig is not None else wav)
                parts.append(f"DNSMOS OVRL={dm['ovrl']:.2f} (SIG={dm['sig']:.2f}, BAK={dm['bak']:.2f})")
            print(f"  {title:<32} | " + " | ".join(parts))

        _plot_4panel_spectrogram(loaded, spec_dir / f"{cid}_spec.png")

    print(f"\nDemo audio & spectrograms written to {ROOT / 'docs' / 'assets'}")


if __name__ == "__main__":
    main()
