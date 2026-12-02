"""
Interactive 1-command home desk real-world AEC recorder & C++ CabinECNR evaluator.

Plays a clean far-end voice through your PC speakers while simultaneously recording
from your microphone (16 kHz mono) across 3 short 8-second takes:
  1. user_real_take1_fest     : Stay silent while PC speakers talk (also calibrates loopback delay)
  2. user_real_take2_dt       : Speak right away (or after ~1 s) over the PC speakers
  3. user_real_take3_dt_noisy : Speak right away (or after ~1 s) over PC speakers + room/phone noise

Processes all 3 takes directly with compiled C++ cabin_ecnr.exe, prints ERLE + DNSMOS P.835,
and produces an honest Cold-Start vs Warm-Start comparison on Takes 2 & 3 by streaming
[Take 1 || Take X] continuously with no reset() (saving 04_pbfdkf_warm.wav and 05_hybrid_cpp_warm.wav).

Usage:
    python python/scripts/record_real_aec.py --dry-run
    python python/scripts/record_real_aec.py
    python python/scripts/record_real_aec.py --reprocess
    python python/scripts/record_real_aec.py --continuous-warm
"""

import argparse
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, List, Optional, Tuple

import numpy as np
import sounddevice as sd
import soundfile as sf

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dsp import HOP_SIZE, SAMPLE_RATE
from eval import DnsmosScorer, compute_erle_db, estimate_coarse_delay_samples


def _prepare_farend_clip(src_wav: Path, duration_s: float = 8.0) -> np.ndarray:
    n_samples = (int(duration_s * SAMPLE_RATE) // HOP_SIZE) * HOP_SIZE
    wav, sr = sf.read(src_wav, dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if len(wav) < n_samples:
        wav = np.tile(wav, int(np.ceil(n_samples / len(wav))))
    wav = wav[:n_samples].astype(np.float32)
    # Normalize comfortable speaker playback level (-14 dBFS RMS)
    rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
    wav = np.clip(wav * np.float32(0.18 / rms), -0.90, 0.90).astype(np.float32)
    return wav


def _select_audio_backend(use_mme: bool = False) -> Tuple[str, Any, Optional[Any]]:
    if not use_mme:
        for api in sd.query_hostapis():
            if "WASAPI" in api.get("name", ""):
                in_idx = int(api.get("default_input_device", -1))
                out_idx = int(api.get("default_output_device", -1))
                if in_idx >= 0 and out_idx >= 0:
                    return api["name"], (in_idx, out_idx), sd.WasapiSettings(auto_convert=True)
    return "System Default (MME)", sd.default.device, None


def _record_take(
    name: str,
    instruction: str,
    farend: np.ndarray,
    devices: Any,
    extra_settings: Optional[Any],
) -> np.ndarray:
    print(f"\n--- {name} ({len(farend) / SAMPLE_RATE:.1f} s) ---")
    print(instruction)
    input("Press ENTER when ready to start...")
    print("Recording...")
    rec = sd.playrec(
        farend,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=devices,
        extra_settings=extra_settings,
    )
    sd.wait()
    print("Done!")
    return rec[:, 0].astype(np.float32)


def _align_loopback(mic: np.ndarray, farend: np.ndarray, delay_samples: int) -> Tuple[np.ndarray, int]:
    if delay_samples > 480:
        shift = delay_samples - 160  # anchor direct echo around ~10 ms inside 128 ms tail
        aligned = np.zeros_like(farend)
        aligned[shift:] = farend[:-shift]
        return aligned, shift
    return farend, 0


def _run_cabin_cli(
    cli_exe: Path,
    weights_bin: Path,
    mic_p: Path,
    far_p: Path,
    hyb_p: Path,
    s1_p: Path,
    hp80: bool,
    smooth: float,
) -> None:
    cmd = [
        str(cli_exe),
        str(mic_p),
        str(far_p),
        str(hyb_p),
        "--weights",
        str(weights_bin),
        "--stage1-out",
        str(s1_p),
    ]
    if hp80:
        cmd.append("--hp80")
    if smooth > 0.0:
        cmd.extend(["--smooth", f"{smooth:.2f}"])
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _run_warm_start(
    cli_exe: Path,
    weights_bin: Path,
    take1_mic: np.ndarray,
    take1_far: np.ndarray,
    take_x_mic: np.ndarray,
    take_x_far: np.ndarray,
    tdir: Path,
    hp80: bool,
    smooth: float,
) -> Tuple[np.ndarray, np.ndarray]:
    # Trim Take 1 to an exact multiple of HOP_SIZE so [Take 1 || Take X] stays hop-aligned.
    n1 = (min(len(take1_mic), len(take1_far)) // HOP_SIZE) * HOP_SIZE
    assert n1 > 0, "Take 1 too short for warm-start conditioning."
    nx = min(len(take_x_mic), len(take_x_far))
    cat_mic = np.concatenate([take1_mic[:n1], take_x_mic[:nx]]).astype(np.float32)
    cat_far = np.concatenate([take1_far[:n1], take_x_far[:nx]]).astype(np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        tmp_mic = tmp_dir / "cat_mic.wav"
        tmp_far = tmp_dir / "cat_far.wav"
        tmp_s1 = tmp_dir / "cat_s1.wav"
        tmp_hyb = tmp_dir / "cat_hyb.wav"

        sf.write(tmp_mic, np.clip(cat_mic, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
        sf.write(tmp_far, np.clip(cat_far, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
        _run_cabin_cli(cli_exe, weights_bin, tmp_mic, tmp_far, tmp_hyb, tmp_s1, hp80, smooth)

        s1_cat, _ = sf.read(tmp_s1, dtype="float32")
        hyb_cat, _ = sf.read(tmp_hyb, dtype="float32")

    s1_warm = s1_cat[n1 : n1 + nx].astype(np.float32)
    hyb_warm = hyb_cat[n1 : n1 + nx].astype(np.float32)

    tdir.mkdir(parents=True, exist_ok=True)
    sf.write(tdir / "04_pbfdkf_warm.wav", np.clip(s1_warm, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    sf.write(tdir / "05_hybrid_cpp_warm.wav", np.clip(hyb_warm, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    return s1_warm, hyb_warm


def _print_dnsmos(label: str, dnsmos: DnsmosScorer, mic: np.ndarray, s1: np.ndarray, hyb: np.ndarray) -> None:
    d_in = dnsmos.score(mic)
    d_s1 = dnsmos.score(s1)
    d_hy = dnsmos.score(hyb)
    print(
        f"  {label:<8} | DNSMOS OVRL={d_in['ovrl']:.2f}->{d_s1['ovrl']:.2f}->{d_hy['ovrl']:.2f}"
        f" | SIG={d_in['sig']:.2f}->{d_hy['sig']:.2f} | BAK={d_in['bak']:.2f}->{d_hy['bak']:.2f}"
    )


def _max_far_xcorr(sig: np.ndarray, far: np.ndarray, max_lag: int = 2048) -> float:
    n = min(len(sig), len(far))
    if n == 0:
        return 0.0
    s = np.asarray(sig[:n], dtype=np.float64)
    f = np.asarray(far[:n], dtype=np.float64)
    denom = float(np.linalg.norm(s) * np.linalg.norm(f)) + 1e-12
    n_fft = 1 << (2 * n - 1).bit_length()
    xc = np.fft.irfft(np.fft.rfft(s, n_fft) * np.conj(np.fft.rfft(f, n_fft)), n_fft) / denom
    return float(np.max(np.abs(xc[: min(max_lag, len(xc))])))


def _run_continuous_warm_session(
    cli_exe: Path,
    weights_bin: Path,
    dnsmos: Optional[DnsmosScorer],
    far_src: Path,
    out_root: Path,
    devices: Any,
    extra_settings: Optional[Any],
    hp80: bool,
    smooth: float,
    pre_s: float = 4.0,
    dt_s: float = 8.0,
) -> None:
    n_pre = (int(pre_s * SAMPLE_RATE) // HOP_SIZE) * HOP_SIZE
    n_dt = (int(dt_s * SAMPLE_RATE) // HOP_SIZE) * HOP_SIZE
    farend = _prepare_farend_clip(far_src, duration_s=(n_pre + n_dt) / SAMPLE_RATE)
    # Trim/pad if duration rounding changed sample count by <1 hop
    if len(farend) != n_pre + n_dt:
        farend = farend[: n_pre + n_dt]

    print(f"\n=== CONTINUOUS WARM-START ({(n_pre + n_dt) / SAMPLE_RATE:.1f} s in a single WASAPI stream) ===")
    print("  0-4 s : Stay completely SILENT while the speaker plays (adaptive filter convergence).")
    print("  4-12 s: As soon as '>>> SPEAK NOW! <<<' appears, speak continuously over the loudspeaker")
    print("          without moving your head/laptop relative to the microphone.")
    input("Press ENTER when ready to start...")

    rec = sd.playrec(
        farend,
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        device=devices,
        extra_settings=extra_settings,
        blocking=False,
    )
    print("\n[0-4s] SILENCE (filter convergence)...", end="", flush=True)
    for sec in range(int(pre_s), 0, -1):
        print(f" {sec}..", end="", flush=True)
        time.sleep(1.0)
    print("\n>>> SPEAK NOW! (8 seconds of continuous Double-Talk) <<<", flush=True)
    sd.wait()
    print("Recording complete!")

    mic = rec[:, 0].astype(np.float32)
    rms_pre_db = float(20.0 * np.log10(np.sqrt(np.mean(mic[:n_pre] ** 2)) + 1e-12))
    delay_samples = estimate_coarse_delay_samples(mic[:n_pre], farend[:n_pre], max_delay_ms=250.0)
    print(
        f"\n0-4s FE-ST diagnostics: RMS={rms_pre_db:.1f} dBFS | "
        f"Estimated delay={delay_samples} samples ({delay_samples * 1000.0 / SAMPLE_RATE:.1f} ms)"
    )
    if rms_pre_db < -48.0:
        print("WARNING: 0-4s echo level is very low (< -48 dBFS)!")

    far_aligned, shift = _align_loopback(mic, farend, delay_samples)
    tdir = out_root / "user_real_continuous_warm"
    tdir.mkdir(parents=True, exist_ok=True)

    far_full_p = tdir / "00_farend_full12s.wav"
    mic_full_p = tdir / "01_input_full12s.wav"
    s1_full_p = tdir / "06_pbfdkf_full12s.wav"
    hyb_full_p = tdir / "06_hybrid_cpp_full12s.wav"

    far_dt_p = tdir / "00_farend_dt8s.wav"
    mic_dt_p = tdir / "01_input_dt8s.wav"
    s1_cold_p = tdir / "02_pbfdkf_cold.wav"
    hyb_cold_p = tdir / "03_hybrid_cpp_cold.wav"
    s1_warm_p = tdir / "04_pbfdkf_warm.wav"
    hyb_warm_p = tdir / "05_hybrid_cpp_warm.wav"

    sf.write(far_full_p, np.clip(far_aligned, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    sf.write(mic_full_p, np.clip(mic, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    sf.write(far_dt_p, np.clip(far_aligned[n_pre:], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    sf.write(mic_dt_p, np.clip(mic[n_pre:], -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")

    # Run 1: TRUE Continuous Warm-Start (0-12 s in one uninterrupted C++ run)
    _run_cabin_cli(cli_exe, weights_bin, mic_full_p, far_full_p, hyb_full_p, s1_full_p, hp80, smooth)
    s1_full, _ = sf.read(s1_full_p, dtype="float32")
    hyb_full, _ = sf.read(hyb_full_p, dtype="float32")

    erle_pre_s1 = compute_erle_db(mic[:n_pre], s1_full[:n_pre])
    erle_pre_hy = compute_erle_db(mic[:n_pre], hyb_full[:n_pre])
    s1_warm = s1_full[n_pre:].astype(np.float32)
    hyb_warm = hyb_full[n_pre:].astype(np.float32)
    sf.write(s1_warm_p, np.clip(s1_warm, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
    sf.write(hyb_warm_p, np.clip(hyb_warm, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")

    # Run 2: Matched Cold-Start (4-12 s sliced, fresh C++ state at t = 4 s)
    _run_cabin_cli(cli_exe, weights_bin, mic_dt_p, far_dt_p, hyb_cold_p, s1_cold_p, hp80, smooth)
    s1_cold, _ = sf.read(s1_cold_p, dtype="float32")
    hyb_cold, _ = sf.read(hyb_cold_p, dtype="float32")

    mic_dt = mic[n_pre:]
    far_dt = far_aligned[n_pre:]
    n_2s = min(2 * SAMPLE_RATE, len(mic_dt))

    print(f"\n=== Zero-Jitter Comparison on Matched 4-12 s Double-Talk Slice (shift={shift} smp) ===")
    print(f"  0-4s FE-ST ERLE     | PBFDKF={erle_pre_s1:.2f} dB -> Hybrid C++={erle_pre_hy:.2f} dB")
    print("  Echo leakage (far-end xcorr, lower = cleaner):")
    for lbl, sig in [
        ("Input", mic_dt),
        ("PBF [COLD]", s1_cold),
        ("PBF [WARM]", s1_warm),
        ("HYB [COLD]", hyb_cold),
        ("HYB [WARM]", hyb_warm),
    ]:
        c_first2 = _max_far_xcorr(sig[:n_2s], far_dt[:n_2s])
        c_full = _max_far_xcorr(sig, far_dt)
        print(f"    {lbl:<12} | first 2s (4-6s)={c_first2:.4f} | full (4-12s)={c_full:.4f}")

    if dnsmos is not None:
        print("  DNSMOS P.835 Quality (4-12 s):")
        _print_dnsmos("[COLD]", dnsmos, mic_dt, s1_cold, hyb_cold)
        _print_dnsmos("[WARM]", dnsmos, mic_dt, s1_warm, hyb_warm)

    print(f"\nClips saved to: {tdir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Home desk real-world AEC recording & C++ evaluation.")
    parser.add_argument("--dry-run", action="store_true", help="List audio devices and verify C++/ONNX paths without recording.")
    parser.add_argument("--reprocess", action="store_true", help="Skip recording and re-run Cold + Warm evaluation on saved takes.")
    parser.add_argument("--continuous-warm", action="store_true", help="Record 12 s single-stream (4 s silence + 8 s DT) for zero-jitter Cold vs Warm test.")
    parser.add_argument("--mme", action="store_true", help="Force legacy MME default devices instead of Windows WASAPI.")
    parser.add_argument("--duration", type=float, default=8.0, help="Seconds per take (default: 8.0).")
    parser.add_argument("--hp80", action="store_true", help="Also enable 80 Hz HPF in C++ CLI.")
    parser.add_argument("--smooth", type=float, default=0.0, help="Optional release smoothing [0..0.9] in C++ CLI.")
    args = parser.parse_args()

    cli_exe = ROOT / "cpp" / "build" / "cabin_ecnr.exe"
    weights_bin = ROOT / "weights" / "cabin_ecnr_erbgru.bin"
    dnsmos_onnx = ROOT / "weights" / "dnsmos" / "sig_bak_ovr.onnx"
    far_src = ROOT / "samples" / "week1_pbfdaf" / "case1_single_talk_linear" / "00_farend.wav"

    assert cli_exe.exists(), f"Missing compiled binary: {cli_exe}"
    assert weights_bin.exists(), f"Missing trained weights: {weights_bin}"
    assert far_src.exists(), f"Missing far-end playback source: {far_src}"

    backend_name, devices, extra_settings = _select_audio_backend(use_mme=args.mme)

    print("=== Detected Audio Devices (Default Input/Output) ===")
    print(sd.query_devices())
    print(f"Selected backend: {backend_name} | devices (in, out): {devices}")

    if args.dry_run:
        with sd.Stream(
            samplerate=SAMPLE_RATE,
            device=devices,
            channels=1,
            dtype="float32",
            extra_settings=extra_settings,
        ) as stream:
            in_ms, out_ms = stream.latency[0] * 1000.0, stream.latency[1] * 1000.0
            print(f"Stream latency: in={in_ms:.1f} ms, out={out_ms:.1f} ms")
        print("Dry-run OK: binary, weights, playback clip, and audio devices ready.")
        return

    out_root = ROOT / "samples" / "week3_final"
    dnsmos = DnsmosScorer(dnsmos_onnx) if dnsmos_onnx.exists() else None

    if args.continuous_warm:
        _run_continuous_warm_session(
            cli_exe=cli_exe,
            weights_bin=weights_bin,
            dnsmos=dnsmos,
            far_src=far_src,
            out_root=out_root,
            devices=devices,
            extra_settings=extra_settings,
            hp80=args.hp80,
            smooth=args.smooth,
        )
        return

    takes = [
        (
            "user_real_take1_fest",
            "TAKE 1 (Far-End Single-Talk): Stay SILENT for 8 seconds while the PC loudspeaker plays.",
        ),
        (
            "user_real_take2_dt",
            "TAKE 2 (Double-Talk): Start speaking IMMEDIATELY (or after ~1 s) at normal volume over the loudspeaker.",
        ),
        (
            "user_real_take3_dt_noisy",
            "TAKE 3 (Double-Talk + Noise): Play steady background noise (e.g., road noise on phone) and speak IMMEDIATELY over the loudspeaker.",
        ),
    ]

    prepared: List[Tuple[str, np.ndarray, np.ndarray, int]] = []
    if args.reprocess:
        print("\n=== --reprocess mode: loading saved takes ===")
        for tname, _ in takes:
            tdir = out_root / tname
            mic_p = tdir / "01_input.wav"
            far_p = tdir / "00_farend.wav"
            assert mic_p.exists(), f"Missing saved mic input for --reprocess: {mic_p}"
            assert far_p.exists(), f"Missing saved far-end input for --reprocess: {far_p}"
            mic, sr_m = sf.read(mic_p, dtype="float32")
            far_aligned, sr_f = sf.read(far_p, dtype="float32")
            assert sr_m == SAMPLE_RATE and sr_f == SAMPLE_RATE, "Saved WAV must be 16 kHz."
            if mic.ndim > 1:
                mic = np.mean(mic, axis=1)
            if far_aligned.ndim > 1:
                far_aligned = np.mean(far_aligned, axis=1)
            prepared.append((tname, mic.astype(np.float32), far_aligned.astype(np.float32), 0))
    else:
        farend = _prepare_farend_clip(far_src, duration_s=args.duration)
        recorded = []
        for idx, (tname, instr) in enumerate(takes):
            mic = _record_take(tname, instr, farend, devices=devices, extra_settings=extra_settings)
            if idx == 0:
                rms_full_db = float(20.0 * np.log10(np.sqrt(np.mean(mic ** 2)) + 1e-12))
                late = mic[2 * SAMPLE_RATE :] if len(mic) > 2 * SAMPLE_RATE else mic
                rms_late_db = float(20.0 * np.log10(np.sqrt(np.mean(late ** 2)) + 1e-12))
                peak_db = float(20.0 * np.log10(float(np.max(np.abs(mic))) + 1e-12))
                print(
                    f"Take 1 diagnostics: RMS full={rms_full_db:.1f} dBFS | "
                    f"RMS 2-8s={rms_late_db:.1f} dBFS | Peak={peak_db:.1f} dBFS"
                )
                if rms_late_db < -48.0:
                    print(
                        "WARNING: Echo level after 2 s is very low (< -48 dBFS). "
                        "Raise speaker volume (70-80%) or verify Windows/driver AEC is disabled."
                    )
            recorded.append((tname, mic))

        # Calibrate coarse hardware OS loopback delay from Take 1 (FE-ST)
        delay_samples = estimate_coarse_delay_samples(recorded[0][1], farend, max_delay_ms=400.0)
        print(
            f"\nEstimated acoustic + OS buffer delay from Take 1: {delay_samples} samples "
            f"({delay_samples * 1000.0 / SAMPLE_RATE:.1f} ms)"
        )
        for tname, mic in recorded:
            far_aligned, shift = _align_loopback(mic, farend, delay_samples)
            prepared.append((tname, mic, far_aligned, shift))

    take1_mic = prepared[0][1]
    take1_far = prepared[0][2]

    print("\n=== C++ End-to-End Processing (cabin_ecnr.exe) & Metrics ===")
    for tname, mic, far_aligned, shift in prepared:
        tdir = out_root / tname
        tdir.mkdir(parents=True, exist_ok=True)

        far_p = tdir / "00_farend.wav"
        mic_p = tdir / "01_input.wav"
        s1_p = tdir / "02_pbfdkf.wav"
        hyb_p = tdir / "03_hybrid_cpp.wav"

        if not args.reprocess:
            sf.write(far_p, far_aligned, SAMPLE_RATE, subtype="PCM_16")
            sf.write(mic_p, np.clip(mic, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")

        _run_cabin_cli(cli_exe, weights_bin, mic_p, far_p, hyb_p, s1_p, args.hp80, args.smooth)
        s1, _ = sf.read(s1_p, dtype="float32")
        hyb, _ = sf.read(hyb_p, dtype="float32")

        if tname == "user_real_take1_fest":
            erle_s1 = compute_erle_db(mic, s1)
            erle_hy = compute_erle_db(mic, hyb)
            ss = 2 * SAMPLE_RATE
            if len(mic) > ss + HOP_SIZE:
                erle_s1_ss = compute_erle_db(mic[ss:], s1[ss:])
                erle_hy_ss = compute_erle_db(mic[ss:], hyb[ss:])
                ss_str = f" | Steady (2s-end): PBFDKF={erle_s1_ss:.2f} dB -> Hybrid C++={erle_hy_ss:.2f} dB"
            else:
                ss_str = ""
            shift_str = "reprocess" if args.reprocess else f"shift={shift} smp"
            print(f"{tname:<26} | ERLE full: PBFDKF={erle_s1:.2f} dB -> Hybrid C++={erle_hy:.2f} dB{ss_str} ({shift_str})")
        else:
            s1_warm, hyb_warm = _run_warm_start(
                cli_exe,
                weights_bin,
                take1_mic,
                take1_far,
                mic,
                far_aligned,
                tdir,
                args.hp80,
                args.smooth,
            )
            print(f"{tname}:")
            if dnsmos is not None:
                _print_dnsmos("[COLD]", dnsmos, mic, s1, hyb)
                _print_dnsmos("[WARM]", dnsmos, mic, s1_warm, hyb_warm)
            else:
                print(f"  Saved Cold (02/03) and Warm (04/05) outputs to {tdir}")

    print(f"\nClips saved to: {out_root}")


if __name__ == "__main__":
    main()
