import numpy as np


def compute_erle_db(mic: np.ndarray, out: np.ndarray, eps: float = 1e-12) -> float:
    """Echo Return Loss Enhancement in dB: 10 * log10(E[mic^2] / E[out^2])."""
    mic_f = np.asarray(mic, dtype=np.float64)
    out_f = np.asarray(out, dtype=np.float64)
    n = min(len(mic_f), len(out_f))
    if n == 0:
        return 0.0
    mic_pow = float(np.mean(mic_f[:n] ** 2))
    out_pow = float(np.mean(out_f[:n] ** 2))
    return float(10.0 * np.log10((mic_pow + eps) / (out_pow + eps)))


def compute_snr_db(clean: np.ndarray, est: np.ndarray, eps: float = 1e-12) -> float:
    """Signal-to-Noise Ratio in dB relative to a clean reference."""
    clean_f = np.asarray(clean, dtype=np.float64)
    est_f = np.asarray(est, dtype=np.float64)
    n = min(len(clean_f), len(est_f))
    if n == 0:
        return 0.0
    sig_pow = float(np.mean(clean_f[:n] ** 2))
    err_pow = float(np.mean((est_f[:n] - clean_f[:n]) ** 2))
    return float(10.0 * np.log10((sig_pow + eps) / (err_pow + eps)))
