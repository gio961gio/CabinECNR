from typing import Tuple

import numpy as np
import torch

SAMPLE_RATE: int = 16000
HOP_SIZE: int = 128
FFT_SIZE: int = 256
NUM_BINS: int = FFT_SIZE // 2 + 1  # 129
NUM_ERB_BANDS: int = 32


def hz_to_erb(freq_hz: np.ndarray) -> np.ndarray:
    """Glasberg & Moore (1990) ERB-rate scale."""
    return 21.4 * np.log10(0.00437 * freq_hz + 1.0)


def erb_to_hz(erb_val: np.ndarray) -> np.ndarray:
    """Inverse Glasberg & Moore (1990) ERB-rate scale."""
    return (np.power(10.0, erb_val / 21.4) - 1.0) / 0.00437


def make_erb_filterbanks(
    sample_rate: int = SAMPLE_RATE,
    n_fft: int = FFT_SIZE,
    n_bands: int = NUM_ERB_BANDS,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build causal ERB analysis and synthesis filterbanks matching the 129-bin STFT.

    Returns:
        fb_forward: [n_bands, n_bins] float32, row-normalized (each band sums to 1.0).
        fb_inverse: [n_bins, n_bands] float32, row-normalized per FFT bin (all-ones ERB gains -> exact 1.0).
    """
    n_bins = n_fft // 2 + 1
    df = float(sample_rate) / float(n_fft)
    bin_freqs = np.arange(n_bins, dtype=np.float64) * df

    erb_low = hz_to_erb(np.array([0.0], dtype=np.float64))[0]
    erb_high = hz_to_erb(np.array([0.5 * sample_rate], dtype=np.float64))[0]
    erb_points = np.linspace(erb_low, erb_high, n_bands + 2, dtype=np.float64)
    hz_points = erb_to_hz(erb_points)

    raw = np.zeros((n_bands, n_bins), dtype=np.float64)
    for b in range(n_bands):
        f_left = hz_points[b]
        f_center = hz_points[b + 1]
        f_right = hz_points[b + 2]

        up = (bin_freqs - f_left) / max(f_center - f_left, 1e-9)
        down = (f_right - bin_freqs) / max(f_right - f_center, 1e-9)
        tri = np.maximum(0.0, np.minimum(up, down))

        # Guarantee non-zero support even when narrow low-frequency ERBs fall between 62.5 Hz bins.
        if tri.sum() <= 1e-12:
            pos = f_center / df
            k_lo = int(np.clip(np.floor(pos), 0, n_bins - 1))
            k_hi = int(np.clip(k_lo + 1, 0, n_bins - 1))
            frac = pos - float(k_lo)
            if k_lo == k_hi:
                tri[k_lo] = 1.0
            else:
                tri[k_lo] = max(1e-6, 1.0 - frac)
                tri[k_hi] = max(1e-6, frac)
        raw[b] = tri

    # Guarantee every FFT bin receives non-zero synthesis weight from its nearest ERB band.
    col_sum = raw.sum(axis=0)
    band_centers = hz_points[1:-1]
    for k in range(n_bins):
        if col_sum[k] <= 1e-12:
            nearest_b = int(np.argmin(np.abs(band_centers - bin_freqs[k])))
            raw[nearest_b, k] = 1.0

    fb_forward = raw / raw.sum(axis=1, keepdims=True)
    fb_inverse = raw.T / raw.T.sum(axis=1, keepdims=True)
    return fb_forward.astype(np.float32), fb_inverse.astype(np.float32)


def make_sqrt_hann_window(n_fft: int = FFT_SIZE) -> torch.Tensor:
    """Periodic sqrt-Hann window matching C++ STFT256."""
    n = torch.arange(n_fft, dtype=torch.float32)
    hann = 0.5 * (1.0 - torch.cos(2.0 * torch.pi * n / float(n_fft)))
    return torch.sqrt(hann)


def extract_erb_features(
    e_spec: torch.Tensor,
    x_spec: torch.Tensor,
    yhat_spec: torch.Tensor,
    fb_forward: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Extract causal 96-dim ERB log-power features per frame from complex STFT tensors [B, 129, T].
    Returns: [B, T, 96] float32.
    """
    feats = []
    for spec in (e_spec, x_spec, yhat_spec):
        power = spec.real * spec.real + spec.imag * spec.imag  # [B, 129, T]
        erb_power = torch.einsum("fk,bkt->bft", fb_forward, power)
        log_feat = 0.25 * torch.log10(erb_power + eps) + 1.0
        feats.append(log_feat)
    out = torch.cat(feats, dim=1)  # [B, 96, T]
    return out.transpose(1, 2).contiguous()  # [B, T, 96]
