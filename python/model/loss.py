from typing import Tuple

import torch
import torch.nn as nn


class EcnrLoss(nn.Module):
    """
    Multi-Resolution compressed STFT loss with:
      1. Asymmetric over-suppression penalty on active near-end clips (preserves speech / ASR WER).
      2. Dedicated Far-End Single-Talk (FE-ST) residual echo suppression loss.
    """

    def __init__(
        self,
        fft_sizes: Tuple[int, ...] = (256, 512, 1024),
        compression: float = 0.3,
        complex_weight: float = 0.5,
        over_supp_weight: float = 1.5,
        lambda_fest: float = 4.0,
    ) -> None:
        super().__init__()
        self.fft_sizes = fft_sizes
        self.compression = compression
        self.complex_weight = complex_weight
        self.over_supp_weight = over_supp_weight
        self.lambda_fest = lambda_fest
        for n in fft_sizes:
            self.register_buffer(f"win_{n}", torch.hann_window(n))

    def _mr_stft_loss(self, est: torch.Tensor, target: torch.Tensor, active_mask: torch.Tensor) -> torch.Tensor:
        if not torch.any(active_mask):
            return est.new_zeros(())

        est_a = est[active_mask].float()
        tgt_a = target[active_mask].float()
        total = est.new_zeros(())
        c = self.compression
        eps = 1e-7

        for n in self.fft_sizes:
            hop = n // 4
            win = getattr(self, f"win_{n}").to(est_a.device)
            S_est = torch.stft(est_a, n_fft=n, hop_length=hop, win_length=n, window=win, return_complex=True)
            S_tgt = torch.stft(tgt_a, n_fft=n, hop_length=hop, win_length=n, window=win, return_complex=True)

            mag_est = torch.sqrt(S_est.real ** 2 + S_est.imag ** 2 + eps)
            mag_tgt = torch.sqrt(S_tgt.real ** 2 + S_tgt.imag ** 2 + eps)

            mag_est_c = mag_est ** c
            mag_tgt_c = mag_tgt ** c

            # Penalize over-suppression slightly more than under-suppression to keep consonants intact.
            diff_mag = mag_est_c - mag_tgt_c
            asym_w = torch.where(diff_mag < 0.0, self.over_supp_weight, 1.0)
            loss_mag = torch.mean(asym_w * torch.abs(diff_mag))

            comp_est = S_est * (mag_est ** (c - 1.0))
            comp_tgt = S_tgt * (mag_tgt ** (c - 1.0))
            loss_ri = torch.mean(torch.abs(comp_est.real - comp_tgt.real) + torch.abs(comp_est.imag - comp_tgt.imag))

            total = total + loss_mag + self.complex_weight * loss_ri

        return total / float(len(self.fft_sizes))

    def forward(self, est: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        tgt_rms = torch.sqrt(torch.mean(target.float() ** 2, dim=-1) + 1e-12)
        fest_mask = tgt_rms < 1e-4
        active_mask = ~fest_mask

        loss = self._mr_stft_loss(est, target, active_mask)
        if torch.any(fest_mask):
            est_f = est[fest_mask].float()
            fest_loss = 10.0 * torch.mean(est_f ** 2) + torch.mean(torch.abs(est_f))
            loss = loss + self.lambda_fest * fest_loss
        return loss
