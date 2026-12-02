import numpy as np

from .config import FFT_SIZE, HOP_SIZE, NUM_BINS


class STFT256:
    """Causal 256-point / 128-hop STFT using periodic sqrt-Hann window (50% OLA)."""

    def __init__(self) -> None:
        n = np.arange(FFT_SIZE, dtype=np.float32)
        hann = np.float32(0.5) * (
            np.float32(1.0) - np.cos(np.float32(2.0 * np.pi) * n / np.float32(FFT_SIZE))
        )
        self.w = np.sqrt(hann).astype(np.float32)
        self.in_prev = np.zeros(HOP_SIZE, dtype=np.float32)
        self.ola_buf = np.zeros(HOP_SIZE, dtype=np.float32)

    def reset(self) -> None:
        self.in_prev.fill(0.0)
        self.ola_buf.fill(0.0)

    def analyze(self, block: np.ndarray) -> np.ndarray:
        blk = np.asarray(block, dtype=np.float32)
        frame = np.empty(FFT_SIZE, dtype=np.float32)
        frame[:HOP_SIZE] = self.in_prev * self.w[:HOP_SIZE]
        frame[HOP_SIZE:] = blk * self.w[HOP_SIZE:]
        self.in_prev[:] = blk
        return np.fft.rfft(frame).astype(np.complex64)[:NUM_BINS]

    def synthesize(self, spec: np.ndarray) -> np.ndarray:
        frame = np.fft.irfft(np.asarray(spec, dtype=np.complex64), n=FFT_SIZE).astype(np.float32)
        out = self.ola_buf + frame[:HOP_SIZE] * self.w[:HOP_SIZE]
        self.ola_buf[:] = frame[HOP_SIZE:] * self.w[HOP_SIZE:]
        return out.astype(np.float32)
