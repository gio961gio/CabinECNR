import re
import string
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from pystoi import stoi as _pystoi

try:
    from pesq import pesq as _pesq
except Exception:
    _pesq = None

from faster_whisper import WhisperModel

SAMPLE_RATE = 16000
DNSMOS_INPUT_SEC = 9.01
DNSMOS_INPUT_SAMPLES = int(DNSMOS_INPUT_SEC * SAMPLE_RATE)  # 144,160


def compute_erle_db(mic: np.ndarray, out: np.ndarray, eps: float = 1e-12) -> float:
    mic_f = np.asarray(mic, dtype=np.float64)
    out_f = np.asarray(out, dtype=np.float64)
    n = min(len(mic_f), len(out_f))
    if n == 0:
        return 0.0
    return float(10.0 * np.log10((np.mean(mic_f[:n] ** 2) + eps) / (np.mean(out_f[:n] ** 2) + eps)))


def compute_si_sdr_db(ref: np.ndarray, est: np.ndarray, eps: float = 1e-12) -> float:
    ref_f = np.asarray(ref, dtype=np.float64)
    est_f = np.asarray(est, dtype=np.float64)
    n = min(len(ref_f), len(est_f))
    ref_f = ref_f[:n] - np.mean(ref_f[:n])
    est_f = est_f[:n] - np.mean(est_f[:n])
    ref_energy = float(np.sum(ref_f ** 2))
    if ref_energy < eps:
        return 0.0
    alpha = float(np.dot(est_f, ref_f)) / (ref_energy + eps)
    target = alpha * ref_f
    noise = est_f - target
    return float(10.0 * np.log10((np.sum(target ** 2) + eps) / (np.sum(noise ** 2) + eps)))


def compute_stoi_score(ref: np.ndarray, est: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    n = min(len(ref), len(est))
    return float(_pystoi(np.asarray(ref[:n], dtype=np.float64), np.asarray(est[:n], dtype=np.float64), sr, extended=False))


def compute_pesq_score(ref: np.ndarray, est: np.ndarray, sr: int = SAMPLE_RATE) -> Optional[float]:
    if _pesq is None:
        return None
    n = min(len(ref), len(est))
    try:
        return float(_pesq(sr, np.asarray(ref[:n], dtype=np.float32), np.asarray(est[:n], dtype=np.float32), "wb"))
    except Exception:
        return None


class DnsmosScorer:
    """
    Non-intrusive ITU-T P.835 DNSMOS scorer using Microsoft's official sig_bak_ovr.onnx.
    """

    def __init__(self, onnx_path: Path) -> None:
        self.sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        self.p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
        self.p_sig = np.poly1d([-0.08397278, 1.22083953, 0.0052439])
        self.p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])

    def score(self, audio: np.ndarray, sr: int = SAMPLE_RATE) -> Dict[str, float]:
        if sr != SAMPLE_RATE:
            raise ValueError(f"DNSMOS requires {SAMPLE_RATE} Hz, got {sr}")
        x = np.asarray(audio, dtype=np.float32)
        if float(np.sqrt(np.mean(x ** 2) + 1e-12)) < 1e-6:
            return {"sig": 1.0, "bak": 1.0, "ovrl": 1.0}
        while len(x) < DNSMOS_INPUT_SAMPLES:
            x = np.concatenate([x, x])

        num_hops = max(1, int(np.floor(len(x) / SAMPLE_RATE) - DNSMOS_INPUT_SEC) + 1)
        sigs, baks, ovrs = [], [], []
        for idx in range(num_hops):
            start = idx * SAMPLE_RATE
            seg = x[start : start + DNSMOS_INPUT_SAMPLES]
            if len(seg) < DNSMOS_INPUT_SAMPLES:
                continue
            raw_sig, raw_bak, raw_ovr = self.sess.run(None, {"input_1": seg[np.newaxis, :]})[0][0]
            sigs.append(float(self.p_sig(raw_sig)))
            baks.append(float(self.p_bak(raw_bak)))
            ovrs.append(float(self.p_ovr(raw_ovr)))

        return {
            "sig": float(np.mean(sigs)),
            "bak": float(np.mean(baks)),
            "ovrl": float(np.mean(ovrs)),
        }


def normalize_text(text: str) -> List[str]:
    text = text.lower().strip()
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\s+", " ", text).strip()
    return text.split(" ") if text else []


def compute_wer(ref_text: str, hyp_text: str) -> float:
    ref = normalize_text(ref_text)
    hyp = normalize_text(hyp_text)
    if not ref:
        return 0.0 if not hyp else 1.0

    d = np.zeros((len(ref) + 1, len(hyp) + 1), dtype=np.int32)
    for i in range(len(ref) + 1):
        d[i, 0] = i
    for j in range(len(hyp) + 1):
        d[0, j] = j
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            cost = 0 if ref[i - 1] == hyp[j - 1] else 1
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + cost)
    return float(d[len(ref), len(hyp)]) / float(len(ref))


class WhisperWerScorer:
    """H2M voice-assistant WER evaluator backed by faster-whisper."""

    def __init__(self, model_size: str = "base.en") -> None:
        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")

    def transcribe(self, wav_path: Path) -> str:
        segments, _ = self.model.transcribe(
            str(wav_path),
            language="en",
            beam_size=1,
            vad_filter=False,
        )
        return " ".join(seg.text.strip() for seg in segments).strip()

    def score_wer(self, ref_text: str, wav_path: Path) -> Tuple[float, str]:
        hyp = self.transcribe(wav_path)
        return compute_wer(ref_text, hyp), hyp


def estimate_coarse_delay_samples(
    mic: np.ndarray,
    farend: np.ndarray,
    max_delay_ms: float = 400.0,
    sr: int = SAMPLE_RATE,
) -> int:
    """
    Estimate non-negative coarse loopback delay (samples) from farend -> mic via FFT cross-correlation.
    """
    n = min(len(mic), len(farend), 8 * sr)
    if n < 512:
        return 0
    m = np.asarray(mic[:n], dtype=np.float64)
    f = np.asarray(farend[:n], dtype=np.float64)
    m = m - np.mean(m)
    f = f - np.mean(f)

    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    M = np.fft.rfft(m, n=n_fft)
    F = np.fft.rfft(f, n=n_fft)
    cross = M * np.conj(F)
    # GCC-PHAT blended with magnitude weighting for robustness against room coloration
    denom = np.maximum(np.abs(cross) ** 0.7, 1e-8)
    cc = np.fft.irfft(cross / denom, n=n_fft)

    max_lag = min(int(max_delay_ms * 1e-3 * sr), n - 1)
    lag = int(np.argmax(np.abs(cc[: max_lag + 1])))
    return max(0, lag)
