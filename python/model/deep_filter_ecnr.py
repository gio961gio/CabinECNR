from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .erb import (
    FFT_SIZE,
    HOP_SIZE,
    NUM_ERB_BANDS,
    SAMPLE_RATE,
    extract_erb_features,
    make_erb_filterbanks,
    make_sqrt_hann_window,
)

DF_BINS: int = 64  # 0..4.0 kHz fine complex filtering bins (64 * 62.5 Hz)
DF_ORDER: int = 3  # Strictly causal temporal taps: t, t-1, t-2
V2_HIDDEN_SIZE: int = 160
V2_INPUT_DIM: int = 3 * NUM_ERB_BANDS + 2 * NUM_ERB_BANDS + DF_BINS  # 96 + 64 + 64 = 224


def extract_v2_features(
    e_spec: torch.Tensor,
    x_spec: torch.Tensor,
    yhat_spec: torch.Tensor,
    fb_forward: torch.Tensor,
    df_bins: int = DF_BINS,
    eps: float = 1e-8,
) -> torch.Tensor:
    """
    Extract strictly causal 224-dim frame features from complex STFT tensors [B, 129, T]:
      - 96 floats : 32-band ERB log-power on (E, X, Y_hat)
      - 64 floats : 32-band normalized complex coherence Re/Im(E, Y_hat)
      - 64 floats : fine bin-level log-power on E[:, :64, :]
    Returns: [B, T, 224] float32.
    """
    erb_feats = extract_erb_features(e_spec, x_spec, yhat_spec, fb_forward, eps=eps)  # [B, T, 96]

    e_re, e_im = e_spec.real.float(), e_spec.imag.float()
    y_re, y_im = yhat_spec.real.float(), yhat_spec.imag.float()
    fb = fb_forward.float()

    p_e = e_re * e_re + e_im * e_im
    p_yh = y_re * y_re + y_im * y_im
    cross_re = e_re * y_re + e_im * y_im
    cross_im = e_im * y_re - e_re * y_im

    pe_erb = torch.einsum("fk,bkt->bft", fb, p_e)
    py_erb = torch.einsum("fk,bkt->bft", fb, p_yh)
    denom = torch.sqrt(pe_erb * py_erb) + eps

    coh_re = torch.clamp(torch.einsum("fk,bkt->bft", fb, cross_re) / denom, -1.0, 1.0)
    coh_im = torch.clamp(torch.einsum("fk,bkt->bft", fb, cross_im) / denom, -1.0, 1.0)

    fine_e = 0.25 * torch.log10(p_e[:, :df_bins, :] + eps) + 1.0

    return torch.cat(
        [
            erb_feats.float(),
            coh_re.transpose(1, 2),
            coh_im.transpose(1, 2),
            fine_e.transpose(1, 2),
        ],
        dim=-1,
    ).contiguous()


class DeepFilterEcnr(nn.Module):
    """
    Strictly causal CabinECNR v2 neural post-filter (~433k params, 0 lookahead).
    Combines:
      1. Full-band (0-8 kHz) 32-ERB scalar gain mask G_erb [B, T, 32]
      2. Low/mid-band (0-4 kHz, 64 bins) causal 3-tap complex deep filter dW_e [B, T, 64, 3, 2]
         and residual echo subtraction weight W_y [B, T, 64, 2] on Y_hat.
    """

    def __init__(
        self,
        n_bands: int = NUM_ERB_BANDS,
        df_bins: int = DF_BINS,
        df_order: int = DF_ORDER,
        hidden_size: int = V2_HIDDEN_SIZE,
        gain_floor_db: float = -35.0,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = FFT_SIZE,
        hop_size: int = HOP_SIZE,
    ) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.df_bins = df_bins
        self.df_order = df_order
        self.input_dim = 3 * n_bands + 2 * n_bands + df_bins
        self.hidden_size = hidden_size
        self.gain_floor_db = gain_floor_db
        self.gain_floor = float(10.0 ** (gain_floor_db / 20.0))
        self.n_fft = n_fft
        self.hop_size = hop_size

        fb_fwd, fb_inv = make_erb_filterbanks(sample_rate=sample_rate, n_fft=n_fft, n_bands=n_bands)
        self.register_buffer("fb_forward", torch.from_numpy(fb_fwd))
        self.register_buffer("fb_inverse", torch.from_numpy(fb_inv))
        self.register_buffer("window", make_sqrt_hann_window(n_fft))

        self.fc_in = nn.Linear(self.input_dim, hidden_size)
        self.ln_in = nn.LayerNorm(hidden_size, eps=1e-5)
        self.gru1 = nn.GRU(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.gru2 = nn.GRU(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.fc_erb = nn.Linear(hidden_size, n_bands)
        self.fc_df = nn.Linear(hidden_size, df_bins * (df_order + 1) * 2)

        # Near-zero DF initialization so training starts cleanly from ERB mask identity.
        nn.init.normal_(self.fc_df.weight, std=0.01)
        nn.init.zeros_(self.fc_df.bias)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_frame_params(
        self,
        feats: torch.Tensor,
        h1: Optional[torch.Tensor] = None,
        h2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        feats: [B, T, 224]
        Returns: (gains_erb [B, T, 32], dw_e [B, T, 64, 3, 2], w_y [B, T, 64, 2], h1_out, h2_out)
        """
        bsz, seq_len, _ = feats.shape
        x = F.silu(self.ln_in(self.fc_in(feats)))
        y1, h1_out = self.gru1(x, h1)
        y2, h2_out = self.gru2(y1, h2)
        h = y1 + y2

        raw_erb = torch.sigmoid(self.fc_erb(h))
        gains_erb = self.gain_floor + (1.0 - self.gain_floor) * raw_erb

        df_raw = self.fc_df(h)
        split_e = self.df_bins * self.df_order * 2
        dw_e = 1.5 * torch.tanh(df_raw[..., :split_e]).view(bsz, seq_len, self.df_bins, self.df_order, 2)
        w_y = 1.0 * torch.tanh(df_raw[..., split_e:]).view(bsz, seq_len, self.df_bins, 2)
        return gains_erb, dw_e, w_y, h1_out, h2_out

    def forward_step(
        self,
        feat_frame: torch.Tensor,
        h1: Optional[torch.Tensor] = None,
        h2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-frame causal streaming step.
        feat_frame: [224] or [B, 224]
        """
        squeeze = feat_frame.dim() == 1
        x = feat_frame.unsqueeze(0).unsqueeze(1) if squeeze else feat_frame.unsqueeze(1)
        gains, dw_e, w_y, h1_out, h2_out = self.forward_frame_params(x, h1, h2)
        g_out = gains.squeeze(1)
        dw_out = dw_e.squeeze(1)
        wy_out = w_y.squeeze(1)
        if squeeze:
            g_out = g_out.squeeze(0)
            dw_out = dw_out.squeeze(0)
            wy_out = wy_out.squeeze(0)
        return g_out, dw_out, wy_out, h1_out, h2_out

    def _stft(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav.float(),
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )

    def apply_deep_filter(
        self,
        e_spec: torch.Tensor,
        yhat_spec: torch.Tensor,
        gains_erb: torch.Tensor,
        dw_e: torch.Tensor,
        w_y: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply coarse full-band ERB mask + low/mid-band causal complex filtering in float32.
        e_spec, yhat_spec: [B, 129, T] complex
        gains_erb: [B, T, 32], dw_e: [B, T, 64, 3, 2], w_y: [B, T, 64, 2]
        Returns complex est_spec: [B, 129, T].
        """
        fb_inv = self.fb_inverse.float()
        gains_bins = torch.einsum("kf,btf->bkt", fb_inv, gains_erb.float())  # [B, 129, T]

        k_df = self.df_bins
        e_sub_r = e_spec[:, :k_df, :].real.float()  # [B, 64, T]
        e_sub_i = e_spec[:, :k_df, :].imag.float()
        yh_sub_r = yhat_spec[:, :k_df, :].real.float()
        yh_sub_i = yhat_spec[:, :k_df, :].imag.float()

        # Permute filter coeffs to [B, 64, T, ...]
        dw = dw_e.float().permute(0, 2, 1, 3, 4)  # [B, 64, T, 3, 2]
        wy = w_y.float().permute(0, 2, 1, 3)      # [B, 64, T, 2]

        u_r = e_sub_r.clone()
        u_i = e_sub_i.clone()
        for lag in range(self.df_order):
            if lag == 0:
                er, ei = e_sub_r, e_sub_i
            else:
                zeros = torch.zeros_like(e_sub_r[:, :, :lag])
                er = torch.cat([zeros, e_sub_r[:, :, :-lag]], dim=2)
                ei = torch.cat([zeros, e_sub_i[:, :, :-lag]], dim=2)
            wr = dw[..., lag, 0]
            wi = dw[..., lag, 1]
            u_r = u_r + (wr * er - wi * ei)
            u_i = u_i + (wr * ei + wi * er)

        u_r = u_r + (wy[..., 0] * yh_sub_r - wy[..., 1] * yh_sub_i)
        u_i = u_i + (wy[..., 0] * yh_sub_i + wy[..., 1] * yh_sub_r)

        g_sub = gains_bins[:, :k_df, :]
        s_sub = torch.complex(g_sub * u_r, g_sub * u_i)
        s_hi = e_spec[:, k_df:, :].to(torch.complex64) * gains_bins[:, k_df:, :]
        return torch.cat([s_sub, s_hi], dim=1)

    def forward(
        self,
        e_wav: torch.Tensor,
        x_wav: torch.Tensor,
        yhat_wav: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        e_wav, x_wav, yhat_wav: [B, L] float32 waveforms from Stage 1 (PBFDKF-256ms).
        Returns: (est_wav [B, L], gains_erb [B, T, 32])
        """
        orig_len = e_wav.shape[-1]
        e_spec = self._stft(e_wav)
        x_spec = self._stft(x_wav)
        yhat_spec = self._stft(yhat_wav)

        feats = extract_v2_features(e_spec, x_spec, yhat_spec, self.fb_forward, df_bins=self.df_bins)
        gains_erb, dw_e, w_y, _, _ = self.forward_frame_params(feats)
        est_spec = self.apply_deep_filter(e_spec, yhat_spec, gains_erb, dw_e, w_y)

        est_wav = torch.istft(
            est_spec,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            length=orig_len,
        )
        return est_wav, gains_erb
