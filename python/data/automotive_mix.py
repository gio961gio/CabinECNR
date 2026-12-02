"""
Automotive dataset mix generator + C++ Stage 1 (TwoPathPBFDKF) batch pre-processor.

Saves uncompressed .npy shards (mmap-friendly for low-RAM Colab training):
    <out_dir>/<split>/shard_000/{e,x,yhat,target,scenario}.npy  (+ mic.npy in val)
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from dsp import SAMPLE_RATE

CLIP_SECONDS: float = 4.0
CLIP_SAMPLES: int = int(CLIP_SECONDS * SAMPLE_RATE)  # 64,000 samples

SCENARIO_FE_ST = 0
SCENARIO_NE_ST = 1
SCENARIO_DT = 2
SCENARIO_EDGE = 3
SCENARIO_NAMES: Dict[int, str] = {
    SCENARIO_FE_ST: "FE-ST",
    SCENARIO_NE_ST: "NE-ST",
    SCENARIO_DT: "DT",
    SCENARIO_EDGE: "EDGE",
}


def generate_cabin_rir(
    rng: np.random.Generator,
    sample_rate: int = SAMPLE_RATE,
    rt60_s: Optional[float] = None,
    delay_ms: Optional[float] = None,
    max_len_s: float = 0.120,
) -> np.ndarray:
    """Synthesize a cabin/room RIR (default car cabin: RT60 in [30, 90] ms, delay in [5, 25] ms)."""
    if rt60_s is None:
        rt60_s = float(rng.uniform(0.030, 0.090))
    if delay_ms is None:
        delay_ms = float(rng.uniform(5.0, 25.0))

    delay = max(1, int(round(delay_ms * 1e-3 * sample_rate)))
    tail_len = int(round((rt60_s * 1.6) * sample_rate))
    length = min(int(max_len_s * sample_rate), delay + tail_len)
    h = np.zeros(length, dtype=np.float32)

    tau = rt60_s / 6.907755
    n = np.arange(length - delay, dtype=np.float32) / np.float32(sample_rate)
    env = np.exp(-n / np.float32(tau))
    h[delay:] = rng.standard_normal(length - delay).astype(np.float32) * env

    # Direct path + 2 early reflections off dashboard/windshield/desk
    h[delay] += np.float32(rng.uniform(0.5, 1.0))
    if delay + 16 < length:
        h[delay + int(rng.integers(6, 20))] += np.float32(rng.uniform(0.2, 0.5))

    energy = float(np.sum(h.astype(np.float64) ** 2))
    coupling = float(rng.uniform(0.35, 0.85))  # ~ -9 dB .. -1.4 dB echo coupling
    h *= np.float32(coupling / np.sqrt(energy + 1e-12))
    return h


def generate_v2_rir(rng: np.random.Generator, sample_rate: int = SAMPLE_RATE) -> np.ndarray:
    """Mixed v2 RIR: 60% automotive cabin (30-100 ms), 40% medium room/laptop desk (100-260 ms)."""
    if rng.random() < 0.60:
        return generate_cabin_rir(
            rng,
            sample_rate=sample_rate,
            rt60_s=float(rng.uniform(0.030, 0.100)),
            delay_ms=float(rng.uniform(5.0, 25.0)),
            max_len_s=0.120,
        )
    return generate_cabin_rir(
        rng,
        sample_rate=sample_rate,
        rt60_s=float(rng.uniform(0.100, 0.260)),
        delay_ms=float(rng.uniform(8.0, 40.0)),
        max_len_s=0.240,
    )


def apply_speaker_nonlinearity(
    x: np.ndarray,
    rng: np.random.Generator,
    force: bool = False,
    heavy: bool = False,
    prob: float = 0.75,
) -> np.ndarray:
    """Simulate automotive door-speaker / laptop-speaker saturation / soft-clipping."""
    if not force and rng.random() > prob:
        return x.astype(np.float32)

    x_f = x.astype(np.float32)
    if heavy or rng.random() < 0.70:
        alpha = float(rng.uniform(5.0, 9.0) if heavy else rng.uniform(1.5, 5.0))
        y = np.tanh(np.float32(alpha) * x_f) / np.float32(alpha)
    else:
        beta = float(rng.uniform(0.20, 0.50))
        y = x_f + np.float32(beta) * (x_f * x_f)
        y = y - np.mean(y, dtype=np.float32)
    return y.astype(np.float32)


def synthesize_car_noise_fallback(rng: np.random.Generator, n_samples: int = CLIP_SAMPLES) -> np.ndarray:
    """Synthetic automotive road/tire rumble + engine harmonics + wind noise."""
    t = np.arange(n_samples, dtype=np.float32) / np.float32(SAMPLE_RATE)
    white = rng.standard_normal(n_samples).astype(np.float32)

    # Low-pass rumble via 2nd-order vectorized approximation
    alpha1 = np.float32(0.94)
    alpha2 = np.float32(0.90)
    s1 = np.zeros(n_samples, dtype=np.float32)
    s2 = np.zeros(n_samples, dtype=np.float32)
    v1 = np.float32(0.0)
    v2 = np.float32(0.0)
    for i in range(n_samples):
        v1 = alpha1 * v1 + (np.float32(1.0) - alpha1) * white[i]
        v2 = alpha2 * v2 + (np.float32(1.0) - alpha2) * v1
        s2[i] = v2
    s1[:] = s2

    f_eng = float(rng.uniform(55.0, 115.0))
    engine = (
        np.float32(0.20) * np.sin(np.float32(2.0 * np.pi * f_eng) * t)
        + np.float32(0.10) * np.sin(np.float32(2.0 * np.pi * 2.0 * f_eng) * t)
    )
    wind = white * np.float32(0.08)
    noise = s1 + engine * np.float32(np.std(s1) + 1e-6) + wind * np.float32(np.std(s1) + 1e-6)
    rms = float(np.sqrt(np.mean(noise ** 2) + 1e-12))
    return (noise / np.float32(rms)).astype(np.float32)


def _scale_to_rms(sig: np.ndarray, target_rms: float) -> np.ndarray:
    cur_rms = float(np.sqrt(np.mean(sig.astype(np.float64) ** 2) + 1e-12))
    return (sig * np.float32(target_rms / cur_rms)).astype(np.float32)


def _load_random_segment(
    paths: Sequence[Path],
    rng: np.random.Generator,
    target_len: int,
) -> np.ndarray:
    for _ in range(5):
        p = paths[int(rng.integers(0, len(paths)))]
        try:
            info = sf.info(p)
            sr = info.samplerate
            needed_orig = int(np.ceil(target_len * sr / SAMPLE_RATE))
            if info.frames > needed_orig + 64:
                start = int(rng.integers(0, info.frames - needed_orig))
                wav, _ = sf.read(p, start=start, frames=needed_orig, dtype="float32", always_2d=False)
            else:
                wav, _ = sf.read(p, dtype="float32", always_2d=False)
            if wav.ndim > 1:
                wav = np.mean(wav, axis=1)
            if sr != SAMPLE_RATE:
                from math import gcd

                g = gcd(SAMPLE_RATE, sr)
                wav = resample_poly(wav, SAMPLE_RATE // g, sr // g).astype(np.float32)
            if len(wav) < target_len:
                reps = int(np.ceil(target_len / max(1, len(wav))))
                wav = np.tile(wav, reps)
            seg = wav[:target_len].astype(np.float32)
            if float(np.sqrt(np.mean(seg ** 2) + 1e-12)) > 1e-4:
                return seg
        except Exception:
            continue
    return synthesize_car_noise_fallback(rng, target_len)


def create_automotive_mix(
    near_pool: Sequence[Path],
    far_pool: Sequence[Path],
    noise_pool: Sequence[Path],
    scenario: int,
    rng: np.random.Generator,
    clip_len: int = CLIP_SAMPLES,
    profile: str = "v1",
) -> Dict[str, np.ndarray]:
    """
    Generate one 4.0 s automotive/room microphone + farend + clean near-end target tuple.
    profile='v1' keeps exact Week 2 cabin distribution; profile='v2' adds room RIRs & instant DT.
    """
    far_raw = _load_random_segment(far_pool, rng, clip_len)
    near_raw = _load_random_segment(near_pool, rng, clip_len)
    if len(noise_pool) > 0 and rng.random() < 0.85:
        noise_raw = _load_random_segment(noise_pool, rng, clip_len)
    else:
        noise_raw = synthesize_car_noise_fallback(rng, clip_len)

    base_level = float(rng.uniform(0.06, 0.16))
    is_v2 = profile == "v2"
    nl_prob = 0.85 if is_v2 else 0.75
    rir = generate_v2_rir(rng) if is_v2 else generate_cabin_rir(rng)

    farend = np.zeros(clip_len, dtype=np.float32)
    target = np.zeros(clip_len, dtype=np.float32)
    echo = np.zeros(clip_len, dtype=np.float32)
    noise = np.zeros(clip_len, dtype=np.float32)

    if scenario == SCENARIO_FE_ST:
        farend = _scale_to_rms(far_raw, base_level)
        far_nl = apply_speaker_nonlinearity(farend, rng, prob=nl_prob)
        echo = np.convolve(far_nl, rir)[:clip_len].astype(np.float32)
        if rng.random() < 0.70:
            echo_rms = float(np.sqrt(np.mean(echo ** 2) + 1e-12))
            snr_db = float(rng.uniform(0.0, 20.0))
            noise = _scale_to_rms(noise_raw, echo_rms * (10.0 ** (-snr_db / 20.0)))
    elif scenario == SCENARIO_NE_ST:
        target = _scale_to_rms(near_raw, base_level)
        snr_db = float(rng.uniform(-5.0, 16.0)) if is_v2 else float(rng.uniform(-3.0, 18.0))
        noise = _scale_to_rms(noise_raw, base_level * (10.0 ** (-snr_db / 20.0)))
    elif scenario == SCENARIO_DT:
        farend = _scale_to_rms(far_raw, base_level)
        far_nl = apply_speaker_nonlinearity(farend, rng, prob=nl_prob)
        echo = np.convolve(far_nl, rir)[:clip_len].astype(np.float32)
        echo_rms = float(np.sqrt(np.mean(echo ** 2) + 1e-12))

        ser_db = float(rng.uniform(-8.0, 10.0))
        near_rms = echo_rms * (10.0 ** (ser_db / 20.0))
        if is_v2:
            lead_in = 0 if rng.random() < 0.40 else int(rng.uniform(0.8, 2.0) * SAMPLE_RATE)
        else:
            lead_in = int(rng.uniform(0.0, 1.5) * SAMPLE_RATE)
        target_scaled = _scale_to_rms(near_raw, near_rms)
        target[lead_in:] = target_scaled[lead_in:]

        if rng.random() < 0.85:
            snr_db = float(rng.uniform(-3.0, 18.0))
            noise = _scale_to_rms(noise_raw, near_rms * (10.0 ** (-snr_db / 20.0)))
    else:
        # Edge cases: (0) echo-path change, (1) heavy clipping + loud noise, (2) clean near-end or pure noise
        edge_kind = int(rng.integers(0, 3))
        if edge_kind == 0:
            farend = _scale_to_rms(far_raw, base_level)
            far_nl = apply_speaker_nonlinearity(farend, rng, prob=nl_prob)
            rir_b = generate_v2_rir(rng) if is_v2 else generate_cabin_rir(rng)
            sw = int(rng.uniform(1.5, 2.5) * SAMPLE_RATE)
            echo_a = np.convolve(far_nl, rir)[:clip_len].astype(np.float32)
            echo_b = np.convolve(far_nl, rir_b)[:clip_len].astype(np.float32)
            echo[:sw] = echo_a[:sw]
            echo[sw:] = echo_b[sw:]
            if rng.random() < 0.50:
                echo_rms = float(np.sqrt(np.mean(echo ** 2) + 1e-12))
                target_scaled = _scale_to_rms(near_raw, echo_rms)
                target[sw:] = target_scaled[sw:]
            noise = _scale_to_rms(noise_raw, base_level * 0.25)
        elif edge_kind == 1:
            farend = _scale_to_rms(far_raw, base_level * 1.3)
            far_nl = apply_speaker_nonlinearity(farend, rng, force=True, heavy=True)
            echo = np.convolve(far_nl, rir)[:clip_len].astype(np.float32)
            target = _scale_to_rms(near_raw, base_level)
            snr_db = float(rng.uniform(-6.0, 2.0))
            noise = _scale_to_rms(noise_raw, base_level * (10.0 ** (-snr_db / 20.0)))
        else:
            if rng.random() < 0.5:
                target = _scale_to_rms(near_raw, base_level)  # clean transparency check
            else:
                noise = _scale_to_rms(noise_raw, base_level * 0.6)  # noise-only silence

    mic = (echo + target + noise).astype(np.float32)

    # Peak safety scaling applied uniformly so Stage 1 / target alignment stays exact
    peak = float(max(np.max(np.abs(mic)), np.max(np.abs(farend)), np.max(np.abs(target)), 1e-6))
    if peak > 0.92:
        gain = np.float32(0.92 / peak)
        mic *= gain
        farend *= gain
        target *= gain

    return {
        "mic": mic.astype(np.float32),
        "farend": farend.astype(np.float32),
        "target": target.astype(np.float32),
        "scenario": np.int32(scenario),
    }


def _process_one_cpp(args: Tuple[Path, int, Dict[str, np.ndarray], Path, int]) -> Tuple[int, np.ndarray, np.ndarray]:
    cli_path, idx, item, work_dir, partitions = args
    mic_wav = work_dir / f"mic_{idx}.wav"
    far_wav = work_dir / f"far_{idx}.wav"
    err_wav = work_dir / f"err_{idx}.wav"
    echo_wav = work_dir / f"echo_{idx}.wav"

    sf.write(mic_wav, item["mic"], SAMPLE_RATE, subtype="FLOAT")
    sf.write(far_wav, item["farend"], SAMPLE_RATE, subtype="FLOAT")
    subprocess.run(
        [
            str(cli_path),
            str(mic_wav),
            str(far_wav),
            str(err_wav),
            "--algo",
            "pbfdkf",
            "--partitions",
            str(partitions),
            "--float32",
            "--echo-out",
            str(echo_wav),
        ],
        check=True,
        capture_output=True,
    )
    e_sig, _ = sf.read(err_wav, dtype="float32")
    yhat_sig, _ = sf.read(echo_wav, dtype="float32")

    for p in (mic_wav, far_wav, err_wav, echo_wav):
        if p.exists():
            p.unlink()

    return idx, e_sig.astype(np.float32), yhat_sig.astype(np.float32)


def run_stage1_cpp_batch(
    cli_path: Path,
    items: Sequence[Dict[str, np.ndarray]],
    num_workers: int = 4,
    partitions: int = 16,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Run compiled C++ TwoPathPBFDKF on a batch of mixes in parallel across CPU workers.
    Returns (e, x, yhat, target, mic, scenario) arrays.
    """
    n = len(items)
    clip_len = len(items[0]["mic"])
    e_arr = np.empty((n, clip_len), dtype=np.float32)
    x_arr = np.empty((n, clip_len), dtype=np.float32)
    yhat_arr = np.empty((n, clip_len), dtype=np.float32)
    tgt_arr = np.empty((n, clip_len), dtype=np.float32)
    mic_arr = np.empty((n, clip_len), dtype=np.float32)
    scen_arr = np.empty((n,), dtype=np.int32)

    for i, it in enumerate(items):
        x_arr[i] = it["farend"]
        tgt_arr[i] = it["target"]
        mic_arr[i] = it["mic"]
        scen_arr[i] = it["scenario"]

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        tasks = [(cli_path, i, items[i], work_dir, partitions) for i in range(n)]
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            for idx, e_sig, yhat_sig in pool.map(_process_one_cpp, tasks):
                e_arr[idx] = e_sig
                yhat_arr[idx] = yhat_sig

    return e_arr, x_arr, yhat_arr, tgt_arr, mic_arr, scen_arr


def _collect_audio_files(root_dir: Optional[Path]) -> List[Path]:
    if root_dir is None or not root_dir.exists():
        return []
    exts = {".wav", ".flac", ".ogg"}
    files = [p for p in root_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts]
    return sorted(files)


def _split_speaker_disjoint(files: List[Path], val_frac: float = 0.10) -> Tuple[List[Path], List[Path]]:
    """Split LibriSpeech-style <speaker>/<chapter>/<utt> cleanly by speaker directory."""
    if not files:
        return [], []
    by_spk: Dict[str, List[Path]] = {}
    for p in files:
        spk = p.parent.parent.name if len(p.parts) >= 3 else p.parent.name
        by_spk.setdefault(spk, []).append(p)
    spks = sorted(by_spk.keys())
    if len(spks) < 2:
        cut = max(1, int(len(files) * (1.0 - val_frac)))
        return files[:cut], files[cut:] or files[:1]
    n_val = max(1, int(round(len(spks) * val_frac)))
    val_spks = set(spks[-n_val:])
    tr, va = [], []
    for spk, plist in by_spk.items():
        (va if spk in val_spks else tr).extend(plist)
    return tr, va


def generate_dataset_shards(
    speech_dir: Path,
    noise_dir: Optional[Path],
    out_dir: Path,
    cli_path: Path,
    n_train: int = 6000,
    n_val: int = 400,
    shard_size: int = 250,
    num_workers: int = 4,
    seed: int = 2026,
    profile: str = "v1",
    partitions: int = 16,
) -> None:
    """Generate mmap-ready Stage 1 processed shards for train and val."""
    speech_files = _collect_audio_files(speech_dir)
    if not speech_files:
        raise RuntimeError(f"No speech audio files found under {speech_dir}")
    noise_files = _collect_audio_files(noise_dir)

    tr_speech, va_speech = _split_speaker_disjoint(speech_files, val_frac=0.10)
    rng_noise = np.random.default_rng(seed + 99)
    if noise_files:
        perm = rng_noise.permutation(len(noise_files))
        n_cut = max(1, int(0.85 * len(noise_files)))
        tr_noise = [noise_files[i] for i in perm[:n_cut]]
        va_noise = [noise_files[i] for i in perm[n_cut:]] or tr_noise
    else:
        tr_noise, va_noise = [], []

    probs = [0.20, 0.25, 0.45, 0.10] if profile == "v2" else [0.25, 0.25, 0.40, 0.10]
    rng = np.random.default_rng(seed)

    for split_name, n_items, sp_pool, ns_pool, save_mic in [
        ("train", n_train, tr_speech, tr_noise, False),
        ("val", n_val, va_speech, va_noise, True),
    ]:
        split_dir = out_dir / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        n_shards = (n_items + shard_size - 1) // shard_size
        print(
            f"Generating {split_name} (profile={profile}, partitions={partitions}): "
            f"{n_items} clips across {n_shards} shards (workers={num_workers})..."
        )

        for s_idx in range(n_shards):
            shard_dir = split_dir / f"shard_{s_idx:03d}"
            if (shard_dir / "target.npy").exists():
                continue
            count = min(shard_size, n_items - s_idx * shard_size)
            scenarios = rng.choice([0, 1, 2, 3], size=count, p=probs)
            items = [
                create_automotive_mix(sp_pool, sp_pool, ns_pool, int(scenarios[i]), rng, profile=profile)
                for i in range(count)
            ]
            e_arr, x_arr, yhat_arr, tgt_arr, mic_arr, scen_arr = run_stage1_cpp_batch(
                cli_path, items, num_workers=num_workers, partitions=partitions
            )
            shard_dir.mkdir(parents=True, exist_ok=True)
            np.save(shard_dir / "e.npy", e_arr)
            np.save(shard_dir / "x.npy", x_arr)
            np.save(shard_dir / "yhat.npy", yhat_arr)
            np.save(shard_dir / "target.npy", tgt_arr)
            np.save(shard_dir / "scenario.npy", scen_arr)
            if save_mic:
                np.save(shard_dir / "mic.npy", mic_arr)
            print(f"  [{split_name}] saved {shard_dir.name} ({count} clips)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate automotive mixes processed by C++ TwoPathPBFDKF.")
    parser.add_argument("--speech-dir", type=Path, required=True)
    parser.add_argument("--noise-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cli-path", type=Path, default=ROOT / "cpp" / "build" / "cabin_ecnr_pbfdaf.exe")
    parser.add_argument("--n-train", type=int, default=6000)
    parser.add_argument("--n-val", type=int, default=400)
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--workers", type=int, default=max(2, min(8, os.cpu_count() or 4)))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--profile", choices=["v1", "v2"], default="v1")
    parser.add_argument("--partitions", type=int, default=16)
    args = parser.parse_args()

    generate_dataset_shards(
        speech_dir=args.speech_dir,
        noise_dir=args.noise_dir,
        out_dir=args.out_dir,
        cli_path=args.cli_path,
        n_train=args.n_train,
        n_val=args.n_val,
        shard_size=args.shard_size,
        num_workers=args.workers,
        seed=args.seed,
        profile=args.profile,
        partitions=args.partitions,
    )


if __name__ == "__main__":
    main()
