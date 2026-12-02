"""
Week 3 Step 2 Benchmark Runner:
  A) Controlled Automotive H2H + H2M Suite (24 clips: 8 FE-ST, 8 NE-ST, 8 Double-Talk)
     with exact Whisper WER, WB-PESQ, STOI, SI-SDR, ERLE, and Microsoft DNSMOS P.835.
  B) Real-World Microsoft AEC Challenge Blind Test Subset (12 real recordings)
     evaluating C++ cabin_ecnr.exe on ERLE and DNSMOS P.835, plus exporting
     representative WAV triplets to samples/week3_final/.
"""

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from data.automotive_mix import apply_speaker_nonlinearity, generate_cabin_rir, synthesize_car_noise_fallback
from dsp import SAMPLE_RATE
from eval import (
    DnsmosScorer,
    WhisperWerScorer,
    compute_erle_db,
    compute_pesq_score,
    compute_si_sdr_db,
    compute_stoi_score,
    estimate_coarse_delay_samples,
)

SENTENCES_NEAR = [
    "Navigate to the nearest charging station on the highway.",
    "Call Giovanni on mobile using hands free audio.",
    "Turn left at the next intersection in three hundred meters.",
    "Lower the cabin temperature to twenty one degrees.",
    "Play the morning traffic report for Milanofiori.",
    "Send a message saying I will arrive in ten minutes.",
    "Increase the wiper speed and defog the windshield.",
    "Find a parking garage close to the central station.",
]

SENTENCES_FAR = [
    "Traffic is moving slowly near the ring road exit due to roadwork.",
    "Your next calendar meeting begins in fifteen minutes.",
    "Weather forecast shows light rain along the northern highway.",
    "Please confirm if you want to take the alternate toll route.",
    "Did you receive the updated engineering schedule this morning.",
    "Keep right at the fork and continue for four kilometers.",
    "Battery range remaining is two hundred and forty kilometers.",
    "Reminder to check tire pressure before your long trip.",
]


def _batch_synthesize_sapi(texts: List[str], out_dir: Path, prefix: str, voice_idx: int, rate: int) -> List[np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [
        "Add-Type -AssemblyName System.Speech",
        "$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer",
        "$voices = $synth.GetInstalledVoices() | Where-Object { $_.Enabled }",
        f"if ($voices.Count -gt {voice_idx}) {{ $synth.SelectVoice($voices[{voice_idx}].VoiceInfo.Name) }}",
        f"$synth.Rate = {rate}",
    ]
    wav_paths: List[Path] = []
    for idx, txt in enumerate(texts):
        wp = out_dir / f"{prefix}_{idx}.wav"
        wav_paths.append(wp)
        safe_p = str(wp).replace("'", "''")
        safe_t = txt.replace("'", "''")
        lines.append(f"$synth.SetOutputToWaveFile('{safe_p}')")
        lines.append(f"$synth.Speak('{safe_t}')")
    lines.append("$synth.Dispose()")

    ps_file = out_dir / f"{prefix}_synth.ps1"
    ps_file.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_file)], check=True)

    audios: List[np.ndarray] = []
    for wp in wav_paths:
        wav, sr = sf.read(wp, dtype="float32")
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if sr != SAMPLE_RATE:
            from math import gcd

            g = gcd(SAMPLE_RATE, sr)
            wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
        if voice_idx == 1:
            shifted = resample_poly(wav, 11, 10).astype(np.float32)
            wav = resample_poly(shifted, 10, 11).astype(np.float32)
        rms = float(np.sqrt(np.mean(wav ** 2) + 1e-12))
        wav = (wav * np.float32(0.10 / rms)).astype(np.float32)
        audios.append(wav)
    return audios


def _run_cpp_hybrid(
    cli_exe: Path,
    weights_bin: Path,
    mic: np.ndarray,
    farend: np.ndarray,
    work_dir: Path,
    tag: str,
) -> Tuple[np.ndarray, np.ndarray]:
    mic_p = work_dir / f"{tag}_mic.wav"
    far_p = work_dir / f"{tag}_far.wav"
    s1_p = work_dir / f"{tag}_s1.wav"
    hyb_p = work_dir / f"{tag}_hyb.wav"
    sf.write(mic_p, np.clip(mic, -1.0, 1.0), SAMPLE_RATE, subtype="FLOAT")
    sf.write(far_p, np.clip(farend, -1.0, 1.0), SAMPLE_RATE, subtype="FLOAT")
    subprocess.run(
        [
            str(cli_exe),
            str(mic_p),
            str(far_p),
            str(hyb_p),
            "--weights",
            str(weights_bin),
            "--float32",
            "--stage1-out",
            str(s1_p),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    s1, _ = sf.read(s1_p, dtype="float32")
    hyb, _ = sf.read(hyb_p, dtype="float32")
    return s1, hyb


def run_benchmark_a(
    cli_exe: Path,
    weights_bin: Path,
    dnsmos: DnsmosScorer,
    whisper: WhisperWerScorer,
) -> Dict[str, object]:
    rng = np.random.default_rng(2026)
    results: Dict[str, List[Dict[str, float]]] = {"FE-ST": [], "NE-ST": [], "DT": []}

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        near_clips = _batch_synthesize_sapi(SENTENCES_NEAR, tmp_dir, "near", voice_idx=1, rate=0)
        far_clips = _batch_synthesize_sapi(SENTENCES_FAR, tmp_dir, "far", voice_idx=0, rate=0)

        for idx in range(8):
            near_raw = near_clips[idx]
            far_raw = far_clips[idx]
            transcript = SENTENCES_NEAR[idx]
            rir = generate_cabin_rir(rng, rt60_s=float(rng.uniform(0.040, 0.080)), delay_ms=float(rng.uniform(8.0, 18.0)))

            # 1. FE-ST (6s clip)
            n_fe = 6 * SAMPLE_RATE
            far_fe = np.tile(far_raw, int(np.ceil(n_fe / len(far_raw))))[:n_fe].astype(np.float32)
            far_nl = apply_speaker_nonlinearity(far_fe, rng, force=True)
            echo_fe = np.convolve(far_nl, rir)[:n_fe].astype(np.float32)
            noise_fe = synthesize_car_noise_fallback(rng, n_fe) * np.float32(0.025)
            mic_fe = np.clip(echo_fe + noise_fe, -0.95, 0.95).astype(np.float32)
            s1_fe, hyb_fe = _run_cpp_hybrid(cli_exe, weights_bin, mic_fe, far_fe, tmp_dir, f"fe_{idx}")
            results["FE-ST"].append({
                "erle_pbfdkf": compute_erle_db(mic_fe, s1_fe),
                "erle_hybrid": compute_erle_db(mic_fe, hyb_fe),
            })

            # 2. NE-ST (active near-end + road noise at ~+4 dB SNR)
            pad_pre = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
            pad_post = np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)
            tgt_ne = np.concatenate([pad_pre, near_raw, pad_post]).astype(np.float32)
            n_ne = len(tgt_ne)
            far_zero = np.zeros(n_ne, dtype=np.float32)
            snr_db = float(rng.uniform(2.0, 7.0))
            tgt_rms = float(np.sqrt(np.mean(tgt_ne ** 2) + 1e-12))
            noise_ne = synthesize_car_noise_fallback(rng, n_ne) * np.float32(tgt_rms * (10.0 ** (-snr_db / 20.0)))
            mic_ne = np.clip(tgt_ne + noise_ne, -0.95, 0.95).astype(np.float32)
            s1_ne, hyb_ne = _run_cpp_hybrid(cli_exe, weights_bin, mic_ne, far_zero, tmp_dir, f"ne_{idx}")

            row_ne: Dict[str, float] = {}
            for tag, sig in [("in", mic_ne), ("pbf", s1_ne), ("hyb", hyb_ne)]:
                wav_p = tmp_dir / f"eval_ne_{idx}_{tag}.wav"
                sf.write(wav_p, np.clip(sig, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
                row_ne[f"sisdr_{tag}"] = compute_si_sdr_db(tgt_ne, sig)
                row_ne[f"stoi_{tag}"] = compute_stoi_score(tgt_ne, sig)
                pesq_val = compute_pesq_score(tgt_ne, sig)
                if pesq_val is not None:
                    row_ne[f"pesq_{tag}"] = pesq_val
                dm = dnsmos.score(sig)
                row_ne[f"sig_{tag}"] = dm["sig"]
                row_ne[f"bak_{tag}"] = dm["bak"]
                row_ne[f"ovrl_{tag}"] = dm["ovrl"]
                wer, _ = whisper.score_wer(transcript, wav_p)
                row_ne[f"wer_{tag}"] = wer * 100.0
            results["NE-ST"].append(row_ne)

            # 3. Double-Talk (1.5s far-end lead-in -> simultaneous near-end + nonlinear echo + road noise)
            lead_in = int(1.5 * SAMPLE_RATE)
            tgt_dt = np.concatenate([np.zeros(lead_in, dtype=np.float32), near_raw, np.zeros(int(0.4 * SAMPLE_RATE), dtype=np.float32)]).astype(np.float32)
            n_dt = len(tgt_dt)
            far_dt = np.tile(far_raw, int(np.ceil(n_dt / len(far_raw))))[:n_dt].astype(np.float32)
            far_dt_nl = apply_speaker_nonlinearity(far_dt, rng, force=True)
            echo_dt = np.convolve(far_dt_nl, rir)[:n_dt].astype(np.float32)
            # Scale echo to ~0..+4 dB SER relative to near-end during active region
            echo_rms = float(np.sqrt(np.mean(echo_dt[lead_in:] ** 2) + 1e-12))
            near_rms = float(np.sqrt(np.mean(tgt_dt[lead_in:] ** 2) + 1e-12))
            ser_db = float(rng.uniform(-2.0, 4.0))
            echo_dt *= np.float32((near_rms * (10.0 ** (-ser_db / 20.0))) / echo_rms)
            far_dt *= np.float32((near_rms * (10.0 ** (-ser_db / 20.0))) / echo_rms)
            noise_dt = synthesize_car_noise_fallback(rng, n_dt) * np.float32(near_rms * 0.35)
            mic_dt = np.clip(echo_dt + noise_dt + tgt_dt, -0.95, 0.95).astype(np.float32)
            s1_dt, hyb_dt = _run_cpp_hybrid(cli_exe, weights_bin, mic_dt, far_dt, tmp_dir, f"dt_{idx}")

            # Evaluate active double-talk region [lead_in:]
            row_dt: Dict[str, float] = {}
            t_act = tgt_dt[lead_in:]
            for tag, sig in [("in", mic_dt), ("pbf", s1_dt), ("hyb", hyb_dt)]:
                sig_act = sig[lead_in:]
                wav_p = tmp_dir / f"eval_dt_{idx}_{tag}.wav"
                sf.write(wav_p, np.clip(sig_act, -1.0, 1.0), SAMPLE_RATE, subtype="PCM_16")
                row_dt[f"sisdr_{tag}"] = compute_si_sdr_db(t_act, sig_act)
                row_dt[f"stoi_{tag}"] = compute_stoi_score(t_act, sig_act)
                pesq_val = compute_pesq_score(t_act, sig_act)
                if pesq_val is not None:
                    row_dt[f"pesq_{tag}"] = pesq_val
                dm = dnsmos.score(sig_act)
                row_dt[f"sig_{tag}"] = dm["sig"]
                row_dt[f"bak_{tag}"] = dm["bak"]
                row_dt[f"ovrl_{tag}"] = dm["ovrl"]
                wer, _ = whisper.score_wer(transcript, wav_p)
                row_dt[f"wer_{tag}"] = wer * 100.0
            results["DT"].append(row_dt)

    summary = {}
    for scen, rows in results.items():
        keys = rows[0].keys()
        summary[scen] = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    return summary


def _download_aec_challenge_subset(dst_dir: Path, n_per_cat: int = 4) -> Dict[str, List[Tuple[str, Path, Path]]]:
    dst_dir.mkdir(parents=True, exist_ok=True)
    api_url = "https://api.github.com/repos/microsoft/AEC-Challenge/contents/datasets/blind_test_set/noisy"
    req = urllib.request.Request(api_url, headers={"User-Agent": "CabinECNR"})
    with urllib.request.urlopen(req, timeout=15) as r:
        items = json.loads(r.read().decode())

    by_guid: Dict[str, Dict[str, str]] = {}
    for it in items:
        name = it["name"]
        dl = it.get("download_url", "")
        if not name.endswith(".wav") or not dl:
            continue
        media_url = dl.replace("raw.githubusercontent.com", "media.githubusercontent.com/media")
        for scen in ["farend_singletalk", "nearend_singletalk", "doubletalk"]:
            for ch in ["mic", "lpb"]:
                suf = f"_{scen}_{ch}.wav"
                if name.endswith(suf):
                    guid = name[: -len(suf)]
                    by_guid.setdefault(guid, {})[f"{scen}_{ch}"] = media_url

    selected: Dict[str, List[Tuple[str, Path, Path]]] = {
        "farend_singletalk": [],
        "nearend_singletalk": [],
        "doubletalk": [],
    }
    for guid in sorted(by_guid.keys()):
        d = by_guid[guid]
        for scen in ["farend_singletalk", "nearend_singletalk", "doubletalk"]:
            if len(selected[scen]) >= n_per_cat:
                continue
            km, kl = f"{scen}_mic", f"{scen}_lpb"
            if km in d and kl in d:
                mic_p = dst_dir / f"{guid}_{scen}_mic.wav"
                lpb_p = dst_dir / f"{guid}_{scen}_lpb.wav"
                for url, p in [(d[km], mic_p), (d[kl], lpb_p)]:
                    if not p.exists() or p.stat().st_size < 10000:
                        req_f = urllib.request.Request(url, headers={"User-Agent": "CabinECNR"})
                        with urllib.request.urlopen(req_f, timeout=30) as rf:
                            data = rf.read()
                        if not data.startswith(b"RIFF"):
                            raise RuntimeError(f"Expected RIFF WAV from {url}, got {data[:32]!r}")
                        p.write_bytes(data)
                selected[scen].append((guid, mic_p, lpb_p))
        if all(len(v) >= n_per_cat for v in selected.values()):
            break
    return selected


def _load_mono_16k(path: Path) -> np.ndarray:
    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd

        g = gcd(SAMPLE_RATE, sr)
        wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
    return wav.astype(np.float32)


def run_benchmark_b(
    cli_exe: Path,
    weights_bin: Path,
    dnsmos: DnsmosScorer,
    export_name: str = "03_hybrid_cpp.wav",
) -> Dict[str, object]:
    aec_dir = ROOT / "samples" / "week3_aec_challenge"
    final_dir = ROOT / "samples" / "week3_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    subset = _download_aec_challenge_subset(aec_dir, n_per_cat=4)

    results: Dict[str, List[Dict[str, float]]] = {k: [] for k in subset}
    delays_ms: List[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        for scen, pairs in subset.items():
            for idx, (guid, mic_p, lpb_p) in enumerate(pairs):
                mic = _load_mono_16k(mic_p)
                lpb = _load_mono_16k(lpb_p)
                n = min(len(mic), len(lpb))
                mic, lpb = mic[:n], lpb[:n]

                # Align hardware OS loopback delay if > 30 ms so direct echo sits ~10 ms inside 128 ms tail
                delay = estimate_coarse_delay_samples(mic, lpb, max_delay_ms=400.0) if scen != "nearend_singletalk" else 0
                delays_ms.append(delay * 1000.0 / SAMPLE_RATE)
                if delay > 480:
                    shift = delay - 160
                    lpb_aligned = np.zeros_like(lpb)
                    lpb_aligned[shift:] = lpb[:-shift]
                else:
                    lpb_aligned = lpb

                s1, hyb = _run_cpp_hybrid(cli_exe, weights_bin, mic, lpb_aligned, tmp_dir, f"aec_{scen}_{idx}")

                if idx == 0:
                    tag_map = {
                        "farend_singletalk": "real_aec_fe_st",
                        "nearend_singletalk": "real_aec_ne_st",
                        "doubletalk": "real_aec_dt",
                    }
                    ex_dir = final_dir / tag_map[scen]
                    ex_dir.mkdir(parents=True, exist_ok=True)
                    if export_name == "03_hybrid_cpp.wav":
                        sf.write(ex_dir / "00_farend.wav", np.clip(lpb_aligned, -1, 1), SAMPLE_RATE, subtype="PCM_16")
                        sf.write(ex_dir / "01_input.wav", np.clip(mic, -1, 1), SAMPLE_RATE, subtype="PCM_16")
                        sf.write(ex_dir / "02_pbfdkf.wav", np.clip(s1, -1, 1), SAMPLE_RATE, subtype="PCM_16")
                    sf.write(ex_dir / export_name, np.clip(hyb, -1, 1), SAMPLE_RATE, subtype="PCM_16")

                if scen == "farend_singletalk":
                    results[scen].append({
                        "erle_pbfdkf": compute_erle_db(mic, s1),
                        "erle_hybrid": compute_erle_db(mic, hyb),
                    })
                else:
                    dm_in = dnsmos.score(mic)
                    dm_s1 = dnsmos.score(s1)
                    dm_hy = dnsmos.score(hyb)
                    results[scen].append({
                        "sig_in": dm_in["sig"], "bak_in": dm_in["bak"], "ovrl_in": dm_in["ovrl"],
                        "sig_pbf": dm_s1["sig"], "bak_pbf": dm_s1["bak"], "ovrl_pbf": dm_s1["ovrl"],
                        "sig_hyb": dm_hy["sig"], "bak_hyb": dm_hy["bak"], "ovrl_hyb": dm_hy["ovrl"],
                    })

    summary = {scen: {k: float(np.mean([r[k] for r in rows])) for k in rows[0].keys()} for scen, rows in results.items()}
    summary["measured_os_delays_ms"] = [round(d, 1) for d in delays_ms]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Controlled Automotive & Microsoft AEC-Challenge benchmarks.")
    parser.add_argument("--weights", type=Path, default=ROOT / "weights" / "cabin_ecnr_erbgru.bin")
    parser.add_argument("--out-json", type=Path, default=ROOT / "docs" / "benchmark_week3.json")
    parser.add_argument("--export-name", type=str, default="03_hybrid_cpp.wav")
    args = parser.parse_args()

    cli_exe = ROOT / "cpp" / "build" / "cabin_ecnr.exe"
    weights_bin = args.weights
    dnsmos_onnx = ROOT / "weights" / "dnsmos" / "sig_bak_ovr.onnx"
    assert cli_exe.exists(), f"Missing {cli_exe}"
    assert weights_bin.exists(), f"Missing {weights_bin}"
    assert dnsmos_onnx.exists(), f"Missing {dnsmos_onnx}"

    dnsmos = DnsmosScorer(dnsmos_onnx)
    whisper = WhisperWerScorer("base.en")

    print(f"Running Benchmark A (24 controlled automotive clips: H2H + H2M Whisper WER) using {weights_bin.name}...")
    bench_a = run_benchmark_a(cli_exe, weights_bin, dnsmos, whisper)

    print("Running Benchmark B (12 real Microsoft AEC-Challenge blind-test clips)...")
    bench_b = run_benchmark_b(cli_exe, weights_bin, dnsmos, export_name=args.export_name)

    out_json = args.out_json
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({"benchmark_a": bench_a, "benchmark_b": bench_b}, indent=2), encoding="utf-8")

    print("\n=== BENCHMARK A: Controlled Automotive H2H + H2M (C++ End-to-End) ===")
    print(f"FE-ST ERLE: Solo PBFDKF = {bench_a['FE-ST']['erle_pbfdkf']:.2f} dB -> Hybrid C++ = {bench_a['FE-ST']['erle_hybrid']:.2f} dB")
    for scen in ("NE-ST", "DT"):
        s = bench_a[scen]
        pesq_str = (
            f"PESQ={s['pesq_in']:.2f}->{s['pesq_pbf']:.2f}->{s['pesq_hyb']:.2f} | "
            if "pesq_in" in s
            else ""
        )
        print(
            f"{scen:5s} | SI-SDR={s['sisdr_in']:.2f}->{s['sisdr_pbf']:.2f}->{s['sisdr_hyb']:.2f} dB"
            f" | STOI={s['stoi_in']:.3f}->{s['stoi_pbf']:.3f}->{s['stoi_hyb']:.3f}"
            f" | {pesq_str}DNSMOS OVRL={s['ovrl_in']:.2f}->{s['ovrl_pbf']:.2f}->{s['ovrl_hyb']:.2f}"
            f" (SIG={s['sig_hyb']:.2f}, BAK={s['bak_hyb']:.2f})"
            f" | Whisper WER={s['wer_in']:.1f}%->{s['wer_pbf']:.1f}%->{s['wer_hyb']:.1f}%"
        )

    print("\n=== BENCHMARK B: Real Microsoft AEC-Challenge Blind Test (C++ End-to-End) ===")
    print(
        f"farend_singletalk ERLE: Solo PBFDKF = {bench_b['farend_singletalk']['erle_pbfdkf']:.2f} dB"
        f" -> Hybrid C++ = {bench_b['farend_singletalk']['erle_hybrid']:.2f} dB"
    )
    for scen in ("nearend_singletalk", "doubletalk"):
        s = bench_b[scen]
        print(
            f"{scen:18s} | DNSMOS OVRL={s['ovrl_in']:.2f}->{s['ovrl_pbf']:.2f}->{s['ovrl_hyb']:.2f}"
            f" | SIG={s['sig_in']:.2f}->{s['sig_hyb']:.2f}"
            f" | BAK={s['bak_in']:.2f}->{s['bak_hyb']:.2f}"
        )
    print(f"Saved JSON report to {out_json} and real listening triplets to {ROOT / 'samples' / 'week3_final'}")


if __name__ == "__main__":
    main()
