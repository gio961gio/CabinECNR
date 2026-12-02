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


class ErbGruPostFilter(nn.Module):
    """
    Strictly causal Stage 2 neural post-filter (~215k params, 0 lookahead).
    Predicts 32 ERB gain masks per 8 ms frame from (E, X, Y_hat) causal features.
    """

    def __init__(
        self,
        n_bands: int = NUM_ERB_BANDS,
        hidden_size: int = 128,
        gain_floor_db: float = -35.0,
        sample_rate: int = SAMPLE_RATE,
        n_fft: int = FFT_SIZE,
        hop_size: int = HOP_SIZE,
    ) -> None:
        super().__init__()
        self.n_bands = n_bands
        self.hidden_size = hidden_size
        self.gain_floor_db = gain_floor_db
        self.gain_floor = float(10.0 ** (gain_floor_db / 20.0))
        self.n_fft = n_fft
        self.hop_size = hop_size

        fb_fwd, fb_inv = make_erb_filterbanks(sample_rate=sample_rate, n_fft=n_fft, n_bands=n_bands)
        self.register_buffer("fb_forward", torch.from_numpy(fb_fwd))
        self.register_buffer("fb_inverse", torch.from_numpy(fb_inv))
        self.register_buffer("window", make_sqrt_hann_window(n_fft))

        self.fc_in = nn.Linear(3 * n_bands, hidden_size)
        self.ln_in = nn.LayerNorm(hidden_size, eps=1e-5)
        self.gru1 = nn.GRU(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.gru2 = nn.GRU(hidden_size, hidden_size, num_layers=1, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, n_bands)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward_gains(
        self,
        feats: torch.Tensor,
        h1: Optional[torch.Tensor] = None,
        h2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        feats: [B, T, 96]
        Returns: (gains_erb [B, T, 32], h1_out [1, B, H], h2_out [1, B, H])
        """
        x = F.silu(self.ln_in(self.fc_in(feats)))
        y1, h1_out = self.gru1(x, h1)
        y2, h2_out = self.gru2(y1, h2)
        raw = torch.sigmoid(self.fc_out(y2 + y1))
        gains_erb = self.gain_floor + (1.0 - self.gain_floor) * raw
        return gains_erb, h1_out, h2_out

    def forward_step(
        self,
        feat_frame: torch.Tensor,
        h1: Optional[torch.Tensor] = None,
        h2: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-frame causal streaming step.
        feat_frame: [96] or [B, 96]
        """
        squeeze = feat_frame.dim() == 1
        x = feat_frame.unsqueeze(0).unsqueeze(1) if squeeze else feat_frame.unsqueeze(1)
        gains, h1_out, h2_out = self.forward_gains(x, h1, h2)
        g_out = gains.squeeze(1)
        if squeeze:
            g_out = g_out.squeeze(0)
        return g_out, h1_out, h2_out

    def _stft(self, wav: torch.Tensor) -> torch.Tensor:
        return torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_size,
            win_length=self.n_fft,
            window=self.window,
            center=True,
            pad_mode="constant",
            return_complex=True,
        )

    def forward(
        self,
        e_wav: torch.Tensor,
        x_wav: torch.Tensor,
        yhat_wav: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        e_wav, x_wav, yhat_wav: [B, L] float32 waveforms from Stage 1 (PBFDKF).
        Returns: (est_wav [B, L], gains_erb [B, T, 32])
        """
        orig_len = e_wav.shape[-1]
        e_spec = self._stft(e_wav)
        x_spec = self._stft(x_wav)
        yhat_spec = self._stft(yhat_wav)

        feats = extract_erb_features(e_spec, x_spec, yhat_spec, self.fb_forward)
        gains_erb, _, _ = self.forward_gains(feats)  # [B, T, 32]
        gains_bins = torch.einsum("kf,btf->bkt", self.fb_inverse, gains_erb)  # [B, 129, T]

        est_spec = e_spec * gains_bins.to(e_spec.real.dtype)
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
