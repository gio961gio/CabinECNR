from typing import Optional, Tuple, Union

import numpy as np

from .config import FFT_SIZE, HOP_SIZE, NUM_BINS, NUM_PARTITIONS, PbfdkfConfig


class TwoPathPBFDKF:
    """
    Python float32 reference mirror of C++ TwoPathPBFDKF (Enzner & Vary 2006)
    with first-order pre-whitening and echo-path-change covariance recovery.
    """

    def __init__(self, cfg: Optional[PbfdkfConfig] = None) -> None:
        self.cfg = cfg if cfg is not None else PbfdkfConfig()
        self.num_partitions = max(1, min(32, int(self.cfg.num_partitions)))
        self.x_prev = np.zeros(HOP_SIZE, dtype=np.float32)
        self.X_buf = np.zeros((self.num_partitions, NUM_BINS), dtype=np.complex64)
        self.W_bg = np.zeros((self.num_partitions, NUM_BINS), dtype=np.complex64)
        self.W_fg = np.zeros((self.num_partitions, NUM_BINS), dtype=np.complex64)
        self.P_w = np.full((self.num_partitions, NUM_BINS), np.float32(self.cfg.p_init), dtype=np.float32)
        self.S_e = np.full(NUM_BINS, np.float32(1e-4), dtype=np.float32)

        self.head: int = 0
        self.eng_x: float = 0.0
        self.eng_mic: float = 0.0
        self.eng_efg: float = 0.0
        self.eng_ebg: float = 0.0
        self.bg_better_count: int = 0
        self.bg_worse_count: int = 0
        self.epc_count: int = 0

        self.pe_x: float = 0.0
        self.pe_d: float = 0.0
        self.de_err: float = 0.0
        self.de_echo: float = 0.0

    def reset(self) -> None:
        self.x_prev.fill(0.0)
        self.X_buf.fill(0.0)
        self.W_bg.fill(0.0)
        self.W_fg.fill(0.0)
        self.P_w.fill(np.float32(self.cfg.p_init))
        self.S_e.fill(np.float32(1e-4))
        self.head = 0
        self.eng_x = 0.0
        self.eng_mic = 0.0
        self.eng_efg = 0.0
        self.eng_ebg = 0.0
        self.bg_better_count = 0
        self.bg_worse_count = 0
        self.epc_count = 0
        self.pe_x = 0.0
        self.pe_d = 0.0
        self.de_err = 0.0
        self.de_echo = 0.0

    def process_block(
        self,
        mic: np.ndarray,
        farend: np.ndarray,
        return_echo_est: bool = False,
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        cfg = self.cfg
        mic_f = np.asarray(mic, dtype=np.float32)
        far_f = np.asarray(farend, dtype=np.float32)

        # 1. Optional first-order pre-emphasis
        pe = np.float32(cfg.pre_emph)
        if cfg.pre_emph > 0.0:
            x_blk = np.empty(HOP_SIZE, dtype=np.float32)
            d_blk = np.empty(HOP_SIZE, dtype=np.float32)
            px = np.float32(self.pe_x)
            pd = np.float32(self.pe_d)
            for i in range(HOP_SIZE):
                xf = far_f[i]
                mf = mic_f[i]
                x_blk[i] = xf - pe * px
                px = xf
                d_blk[i] = mf - pe * pd
                pd = mf
            self.pe_x = float(px)
            self.pe_d = float(pd)
        else:
            x_blk = far_f
            d_blk = mic_f

        # 2. Overlap-save far-end frame and push FFT into circular buffer
        x_frame = np.concatenate([self.x_prev, x_blk]).astype(np.float32)
        self.x_prev[:] = x_blk
        self.head = (self.head + self.num_partitions - 1) % self.num_partitions
        self.X_buf[self.head] = np.fft.rfft(x_frame).astype(np.complex64)

        # 3. Block mean-square energies
        e_x_blk = float(np.mean(x_blk * x_blk))
        e_d_blk = float(np.mean(d_blk * d_blk))
        ea = np.float32(cfg.energy_alpha)
        one_minus_ea = np.float32(1.0 - cfg.energy_alpha)
        self.eng_x = float(ea * np.float32(self.eng_x) + one_minus_ea * np.float32(e_x_blk))
        self.eng_mic = float(ea * np.float32(self.eng_mic) + one_minus_ea * np.float32(e_d_blk))

        # 4. Kalman state & covariance prediction
        A = np.float32(cfg.state_transition)
        A2 = np.float32(A * A)
        one_minus_A2 = np.float32(1.0) - A2
        q_min = np.float32(cfg.q_min)
        self.W_bg = (A * self.W_bg).astype(np.complex64)
        w_pow = (self.W_bg.real * self.W_bg.real + self.W_bg.imag * self.W_bg.imag).astype(np.float32)
        self.P_w = (A2 * self.P_w + one_minus_A2 * w_pow + q_min).astype(np.float32)

        # 5. Frequency-domain convolution for FG and BG filters
        Y_fg = np.zeros(NUM_BINS, dtype=np.complex64)
        Y_bg = np.zeros(NUM_BINS, dtype=np.complex64)
        for p in range(self.num_partitions):
            idx = (self.head + p) % self.num_partitions
            Xp = self.X_buf[idx]
            Y_fg = (Y_fg + self.W_fg[p] * Xp).astype(np.complex64)
            Y_bg = (Y_bg + self.W_bg[p] * Xp).astype(np.complex64)

        y_fg = np.fft.irfft(Y_fg, n=FFT_SIZE).astype(np.float32)[HOP_SIZE:]
        y_bg = np.fft.irfft(Y_bg, n=FFT_SIZE).astype(np.float32)[HOP_SIZE:]
        e_fg = (d_blk - y_fg).astype(np.float32)
        e_bg = (d_blk - y_bg).astype(np.float32)

        # 6. Smooth error energies
        e_fg_blk = float(np.mean(e_fg * e_fg))
        e_bg_blk = float(np.mean(e_bg * e_bg))
        self.eng_efg = float(ea * np.float32(self.eng_efg) + one_minus_ea * np.float32(e_fg_blk))
        self.eng_ebg = float(ea * np.float32(self.eng_ebg) + one_minus_ea * np.float32(e_bg_blk))

        # 7. Echo-path-change covariance recovery
        if (
            self.eng_x > cfg.x_energy_thresh
            and self.eng_efg > float(np.float32(cfg.epc_fg_mic_ratio) * np.float32(self.eng_mic))
            and self.eng_ebg > float(np.float32(cfg.epc_bg_mic_ratio) * np.float32(self.eng_mic))
        ):
            self.epc_count += 1
            if self.epc_count >= cfg.epc_hold_blocks:
                self.P_w = np.maximum(self.P_w, np.float32(cfg.epc_p_boost)).astype(np.float32)
                self.W_bg.fill(0.0)
                self.epc_count = 0
        else:
            self.epc_count = 0

        # 8. Two-path shadow filter transfer & divergence reset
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
                self.P_w = np.minimum(self.P_w, np.float32(0.05)).astype(np.float32)
                self.bg_worse_count = 0
        else:
            self.bg_worse_count = 0

        # 9. Output selection + exact de-emphasis
        err_src = e_bg if copied else e_fg
        echo_src = y_bg if copied else y_fg
        if cfg.pre_emph > 0.0:
            out_err = np.empty(HOP_SIZE, dtype=np.float32)
            de = np.float32(self.de_err)
            for i in range(HOP_SIZE):
                de = err_src[i] + pe * de
                out_err[i] = de
            self.de_err = float(de)

            if return_echo_est:
                out_echo = np.empty(HOP_SIZE, dtype=np.float32)
                dec = np.float32(self.de_echo)
                for i in range(HOP_SIZE):
                    dec = echo_src[i] + pe * dec
                    out_echo[i] = dec
                self.de_echo = float(dec)
        else:
            out_err = err_src.copy()
            if return_echo_est:
                out_echo = echo_src.copy()

        # 10. Kalman measurement update
        if self.eng_x > cfg.x_energy_thresh:
            e_pad = np.zeros(FFT_SIZE, dtype=np.float32)
            e_pad[HOP_SIZE:] = e_bg
            E_bg = np.fft.rfft(e_pad).astype(np.complex64)

            x_pow_sum = np.zeros(NUM_BINS, dtype=np.float32)
            for p in range(self.num_partitions):
                idx = (self.head + p) % self.num_partitions
                Xp = self.X_buf[idx]
                xp2 = (Xp.real * Xp.real + Xp.imag * Xp.imag).astype(np.float32)
                x_pow_sum = (x_pow_sum + self.P_w[p] * xp2).astype(np.float32)

            e_cur = (E_bg.real * E_bg.real + E_bg.imag * E_bg.imag).astype(np.float32)
            self.S_e = (
                np.float32(cfg.s_alpha) * self.S_e
                + np.float32(1.0 - cfg.s_alpha) * e_cur
            ).astype(np.float32)
            s_obs = np.maximum(self.S_e, e_cur).astype(np.float32)
            denom = (
                np.float32(0.5) * x_pow_sum
                + np.float32(cfg.obs_scale) * s_obs
                + np.float32(cfg.delta)
            ).astype(np.float32)

            p_min = np.float32(cfg.p_min)
            for p in range(self.num_partitions):
                idx = (self.head + p) % self.num_partitions
                Xp = self.X_buf[idx]
                xp2 = (Xp.real * Xp.real + Xp.imag * Xp.imag).astype(np.float32)
                mu_pk = (self.P_w[p] / denom).astype(np.float32)
                Wb = (self.W_bg[p] + mu_pk * np.conj(Xp) * E_bg).astype(np.complex64)
                red = np.minimum(np.float32(0.95), np.float32(0.5) * mu_pk * xp2).astype(np.float32)
                self.P_w[p] = np.maximum(p_min, (np.float32(1.0) - red) * self.P_w[p]).astype(np.float32)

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
