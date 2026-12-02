from typing import Optional, Tuple, Union

import numpy as np

from .config import FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_PARTITIONS, PbfdafConfig


class TwoPathPBFDAF:
    """
    Python float32 reference mirror of C++ TwoPathPBFDAF.
    50% overlap-save (N=256, hop=128, P=16 partitions -> 128 ms echo tail).
    """

    def __init__(self, cfg: Optional[PbfdafConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else PbfdafConfig()
        self.x_prev = np.zeros(HOP_SIZE, dtype=np.float32)
        self.X_buf = np.zeros((NUM_PARTITIONS, NUM_BINS), dtype=np.complex64)
        self.W_bg = np.zeros((NUM_PARTITIONS, NUM_BINS), dtype=np.complex64)
        self.W_fg = np.zeros((NUM_PARTITIONS, NUM_BINS), dtype=np.complex64)
        self.psd_x = np.full(NUM_BINS, np.float32(1e-4), dtype=np.float32)
        self.psd_e = np.zeros(NUM_BINS, dtype=np.float32)
        self.head: int = 0
        self.eng_x: float = 0.0
        self.eng_mic: float = 0.0
        self.eng_efg: float = 0.0
        self.eng_ebg: float = 0.0
        self.bg_better_count: int = 0
        self.bg_worse_count: int = 0

    def reset(self) -> None:
        self.x_prev.fill(0.0)
        self.X_buf.fill(0.0)
        self.W_bg.fill(0.0)
        self.W_fg.fill(0.0)
        self.psd_x.fill(np.float32(1e-4))
        self.psd_e.fill(0.0)
        self.head = 0
        self.eng_x = 0.0
        self.eng_mic = 0.0
        self.eng_efg = 0.0
        self.eng_ebg = 0.0
        self.bg_better_count = 0
        self.bg_worse_count = 0

    def process_block(
        self,
        mic: np.ndarray,
        farend: np.ndarray,
        return_echo_est: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        cfg = self.cfg
        mic_f = np.asarray(mic, dtype=np.float32)
        far_f = np.asarray(farend, dtype=np.float32)

        # 1. Overlap-save far-end frame and push FFT into circular buffer
        x_frame = np.concatenate([self.x_prev, far_f]).astype(np.float32)
        self.x_prev[:] = far_f
        self.head = (self.head + NUM_PARTITIONS - 1) % NUM_PARTITIONS
        self.X_buf[self.head] = np.fft.rfft(x_frame).astype(np.complex64)

        # 2. Block mean-square energies
        e_x_blk = float(np.mean(far_f * far_f))
        e_d_blk = float(np.mean(mic_f * mic_f))
        self.eng_x = float(np.float32(cfg.energy_alpha) * np.float32(self.eng_x) + np.float32(1.0 - cfg.energy_alpha) * np.float32(e_x_blk))
        self.eng_mic = float(np.float32(cfg.energy_alpha) * np.float32(self.eng_mic) + np.float32(1.0 - cfg.energy_alpha) * np.float32(e_d_blk))

        # 3. Frequency-domain convolution across partitions
        Y_fg = np.zeros(NUM_BINS, dtype=np.complex64)
        Y_bg = np.zeros(NUM_BINS, dtype=np.complex64)
        for p in range(NUM_PARTITIONS):
            idx = (self.head + p) % NUM_PARTITIONS
            Xp = self.X_buf[idx]
            Y_fg = (Y_fg + self.W_fg[p] * Xp).astype(np.complex64)
            Y_bg = (Y_bg + self.W_bg[p] * Xp).astype(np.complex64)

        # 4. Inverse FFT and keep overlap-save valid half
        y_fg = np.fft.irfft(Y_fg, n=FFT_SIZE).astype(np.float32)[HOP_SIZE:]
        y_bg = np.fft.irfft(Y_bg, n=FFT_SIZE).astype(np.float32)[HOP_SIZE:]

        # 5. Errors
        e_fg = (mic_f - y_fg).astype(np.float32)
        e_bg = (mic_f - y_bg).astype(np.float32)

        # 6. Smooth error energies
        e_fg_blk = float(np.mean(e_fg * e_fg))
        e_bg_blk = float(np.mean(e_bg * e_bg))
        self.eng_efg = float(np.float32(cfg.energy_alpha) * np.float32(self.eng_efg) + np.float32(1.0 - cfg.energy_alpha) * np.float32(e_fg_blk))
        self.eng_ebg = float(np.float32(cfg.energy_alpha) * np.float32(self.eng_ebg) + np.float32(1.0 - cfg.energy_alpha) * np.float32(e_bg_blk))

        # 7. Two-path shadow filter logic
        copied = False
        if (
            self.eng_ebg < float(np.float32(cfg.copy_ratio) * np.float32(self.eng_efg))
            and self.eng_ebg < float(np.float32(cfg.copy_mic_ratio) * np.float32(self.eng_mic))
        ):
            self.bg_better_count += 1
            if self.bg_better_count >= cfg.copy_hold_blocks:
                self.W_fg[:] = self.W_bg
                self.eng_efg = self.eng_ebg
                self.bg_better_count = 0
                self.bg_worse_count = 0
                copied = True
        else:
            self.bg_better_count = 0

        if (
            not copied
            and self.eng_x > cfg.x_energy_thresh
            and self.eng_ebg > float(np.float32(cfg.reset_ratio) * np.float32(self.eng_efg))
            and self.eng_ebg > float(np.float32(cfg.reset_mic_ratio) * np.float32(self.eng_mic))
        ):
            self.bg_worse_count += 1
            if self.bg_worse_count >= cfg.reset_hold_blocks:
                self.W_bg[:] = self.W_fg
                self.eng_ebg = self.eng_efg
                self.bg_worse_count = 0
        else:
            self.bg_worse_count = 0

        # 8. Output selection
        if copied:
            out_err = e_bg.copy()
            out_echo = y_bg.copy()
        else:
            out_err = e_fg.copy()
            out_echo = y_fg.copy()

        # 9. Update per-bin far-end PSD
        X_head = self.X_buf[self.head]
        x_pow = (X_head.real * X_head.real + X_head.imag * X_head.imag).astype(np.float32)
        self.psd_x = (
            np.float32(cfg.psd_alpha) * self.psd_x
            + np.float32(1.0 - cfg.psd_alpha) * x_pow
        ).astype(np.float32)

        # 10. Constrained NLMS adaptation on W_bg
        if self.eng_x > cfg.x_energy_thresh:
            e_pad = np.zeros(FFT_SIZE, dtype=np.float32)
            e_pad[HOP_SIZE:] = e_bg
            E_bg = np.fft.rfft(e_pad).astype(np.complex64)

            cur_e_pow = (E_bg.real * E_bg.real + E_bg.imag * E_bg.imag).astype(np.float32)
            self.psd_e = (
                np.float32(cfg.psd_alpha) * self.psd_e
                + np.float32(1.0 - cfg.psd_alpha) * cur_e_pow
            ).astype(np.float32)
            e_pow = np.maximum(self.psd_e, cur_e_pow).astype(np.float32)

            dt_ratio = min(1.0, float(np.float32(e_x_blk + 1e-6) / np.float32(e_bg_blk + e_x_blk + 1e-6)))
            mu_eff = np.float32(cfg.mu) * np.float32(dt_ratio)
            denom = (
                np.float32(NUM_PARTITIONS) * self.psd_x
                + np.float32(cfg.dt_bin_gamma) * e_pow
                + np.float32(cfg.delta)
            ).astype(np.float32)
            step = (mu_eff / denom).astype(np.float32)
            leak = np.float32(cfg.leakage)

            for p in range(NUM_PARTITIONS):
                idx = (self.head + p) % NUM_PARTITIONS
                Xp = self.X_buf[idx]
                Wb = (leak * self.W_bg[p] + step * np.conj(Xp) * E_bg).astype(np.complex64)
                w_time = np.fft.irfft(Wb, n=FFT_SIZE).astype(np.float32)
                w_time[HOP_SIZE:] = 0.0
                self.W_bg[p] = np.fft.rfft(w_time).astype(np.complex64)

        if return_echo_est:
            return out_err, out_echo
        return out_err

    def process(
        self,
        mic: np.ndarray,
        farend: np.ndarray,
        return_echo_est: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        mic_f = np.asarray(mic, dtype=np.float32)
        far_f = np.asarray(farend, dtype=np.float32)
        n_orig = min(len(mic_f), len(far_f))
        n_padded = ((n_orig + HOP_SIZE - 1) // HOP_SIZE) * HOP_SIZE

        mic_pad = np.zeros(n_padded, dtype=np.float32)
        far_pad = np.zeros(n_padded, dtype=np.float32)
        mic_pad[:n_orig] = mic_f[:n_orig]
        far_pad[:n_orig] = far_f[:n_orig]

        out = np.zeros(n_padded, dtype=np.float32)
        echo_out = np.zeros(n_padded, dtype=np.float32) if return_echo_est else None

        for off in range(0, n_padded, HOP_SIZE):
            if return_echo_est:
                err_blk, echo_blk = self.process_block(
                    mic_pad[off : off + HOP_SIZE],
                    far_pad[off : off + HOP_SIZE],
                    return_echo_est=True,
                )
                out[off : off + HOP_SIZE] = err_blk
                echo_out[off : off + HOP_SIZE] = echo_blk
            else:
                out[off : off + HOP_SIZE] = self.process_block(
                    mic_pad[off : off + HOP_SIZE],
                    far_pad[off : off + HOP_SIZE],
                )

        if return_echo_est:
            return out[:n_orig], echo_out[:n_orig]
        return out[:n_orig]
