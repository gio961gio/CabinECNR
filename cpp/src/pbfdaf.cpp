#include "cabin_ecnr/pbfdaf.hpp"

#include <algorithm>
#include <cstring>

namespace cabin_ecnr {

namespace {

inline std::complex<float> cxMul(std::complex<float> a, std::complex<float> b) {
  return {a.real() * b.real() - a.imag() * b.imag(),
          a.real() * b.imag() + a.imag() * b.real()};
}

inline std::complex<float> cxMulConjA(std::complex<float> a, std::complex<float> b) {
  return {a.real() * b.real() + a.imag() * b.imag(),
          a.real() * b.imag() - a.imag() * b.real()};
}

float meanSquare(const float* buf, int n) {
  float acc = 0.0f;
  for (int i = 0; i < n; ++i) {
    acc += buf[i] * buf[i];
  }
  return acc / static_cast<float>(n);
}

}  // namespace

TwoPathPBFDAF::TwoPathPBFDAF(const PbfdafConfig& cfg) : cfg_(cfg) {
  reset();
}

void TwoPathPBFDAF::reset() {
  x_prev_.fill(0.0f);
  for (auto& part : X_buf_) {
    part.fill(std::complex<float>(0.0f, 0.0f));
  }
  for (auto& part : W_bg_) {
    part.fill(std::complex<float>(0.0f, 0.0f));
  }
  for (auto& part : W_fg_) {
    part.fill(std::complex<float>(0.0f, 0.0f));
  }
  psd_x_.fill(1e-4f);
  psd_e_.fill(0.0f);

  head_ = 0;
  eng_x_ = 0.0f;
  eng_mic_ = 0.0f;
  eng_efg_ = 0.0f;
  eng_ebg_ = 0.0f;
  bg_better_count_ = 0;
  bg_worse_count_ = 0;

  x_frame_.fill(0.0f);
  Y_fg_.fill(std::complex<float>(0.0f, 0.0f));
  Y_bg_.fill(std::complex<float>(0.0f, 0.0f));
  y_full_.fill(0.0f);
  e_fg_.fill(0.0f);
  e_bg_.fill(0.0f);
  y_fg_.fill(0.0f);
  y_bg_.fill(0.0f);
  e_pad_.fill(0.0f);
  E_bg_.fill(std::complex<float>(0.0f, 0.0f));
  w_time_.fill(0.0f);
}

void TwoPathPBFDAF::processBlock(
    const float mic[kHopSize],
    const float farend[kHopSize],
    float out_err[kHopSize],
    float out_echo_est[kHopSize]) {
  // 1. Overlap-save far-end frame and push FFT into circular partition buffer.
  std::copy_n(x_prev_.data(), kHopSize, x_frame_.data());
  std::copy_n(farend, kHopSize, x_frame_.data() + kHopSize);
  std::copy_n(farend, kHopSize, x_prev_.data());

  head_ = (head_ + kNumPartitions - 1) % kNumPartitions;
  fft_.rfft(x_frame_.data(), X_buf_[head_].data());

  // 2. Block mean-square energies and exponential smoothing.
  const float e_x_blk = meanSquare(farend, kHopSize);
  const float e_d_blk = meanSquare(mic, kHopSize);
  eng_x_ = cfg_.energy_alpha * eng_x_ + (1.0f - cfg_.energy_alpha) * e_x_blk;
  eng_mic_ = cfg_.energy_alpha * eng_mic_ + (1.0f - cfg_.energy_alpha) * e_d_blk;

  // 3. Frequency-domain convolution across all partitions for FG and BG filters.
  Y_fg_.fill(std::complex<float>(0.0f, 0.0f));
  Y_bg_.fill(std::complex<float>(0.0f, 0.0f));
  for (int p = 0; p < kNumPartitions; ++p) {
    const int idx = (head_ + p) % kNumPartitions;
    const auto& Xp = X_buf_[idx];
    const auto& Wf = W_fg_[p];
    const auto& Wb = W_bg_[p];
    for (int k = 0; k < kNumBins; ++k) {
      Y_fg_[k] += cxMul(Wf[k], Xp[k]);
      Y_bg_[k] += cxMul(Wb[k], Xp[k]);
    }
  }

  // 4. Inverse FFT and keep second half (overlap-save linear convolution part).
  fft_.irfft(Y_fg_.data(), y_full_.data());
  std::copy_n(y_full_.data() + kHopSize, kHopSize, y_fg_.data());

  fft_.irfft(Y_bg_.data(), y_full_.data());
  std::copy_n(y_full_.data() + kHopSize, kHopSize, y_bg_.data());

  // 5. Compute foreground and background error signals.
  for (int n = 0; n < kHopSize; ++n) {
    e_fg_[n] = mic[n] - y_fg_[n];
    e_bg_[n] = mic[n] - y_bg_[n];
  }

  // 6. Smooth error energies.
  const float e_fg_blk = meanSquare(e_fg_.data(), kHopSize);
  const float e_bg_blk = meanSquare(e_bg_.data(), kHopSize);
  eng_efg_ = cfg_.energy_alpha * eng_efg_ + (1.0f - cfg_.energy_alpha) * e_fg_blk;
  eng_ebg_ = cfg_.energy_alpha * eng_ebg_ + (1.0f - cfg_.energy_alpha) * e_bg_blk;

  // 7. Two-path shadow filter logic: promote BG -> FG or reset BG <- FG.
  bool copied = false;
  if (eng_ebg_ < cfg_.copy_ratio * eng_efg_ && eng_ebg_ < cfg_.copy_mic_ratio * eng_mic_) {
    ++bg_better_count_;
    if (bg_better_count_ >= cfg_.copy_hold_blocks) {
      W_fg_ = W_bg_;
      eng_efg_ = eng_ebg_;
      bg_better_count_ = 0;
      bg_worse_count_ = 0;
      copied = true;
    }
  } else {
    bg_better_count_ = 0;
  }

  if (!copied &&
      eng_x_ > cfg_.x_energy_thresh &&
      eng_ebg_ > cfg_.reset_ratio * eng_efg_ &&
      eng_ebg_ > cfg_.reset_mic_ratio * eng_mic_) {
    ++bg_worse_count_;
    if (bg_worse_count_ >= cfg_.reset_hold_blocks) {
      W_bg_ = W_fg_;
      eng_ebg_ = eng_efg_;
      bg_worse_count_ = 0;
    }
  } else {
    bg_worse_count_ = 0;
  }

  // 8. Select output from winning path.
  if (copied) {
    std::copy_n(e_bg_.data(), kHopSize, out_err);
    if (out_echo_est != nullptr) {
      std::copy_n(y_bg_.data(), kHopSize, out_echo_est);
    }
  } else {
    std::copy_n(e_fg_.data(), kHopSize, out_err);
    if (out_echo_est != nullptr) {
      std::copy_n(y_fg_.data(), kHopSize, out_echo_est);
    }
  }

  // 9. Update per-bin far-end PSD.
  const auto& X_head = X_buf_[head_];
  for (int k = 0; k < kNumBins; ++k) {
    psd_x_[k] = cfg_.psd_alpha * psd_x_[k] + (1.0f - cfg_.psd_alpha) * std::norm(X_head[k]);
  }

  // 10. Constrained NLMS adaptation on background filter W_bg_.
  if (eng_x_ > cfg_.x_energy_thresh) {
    std::fill_n(e_pad_.data(), kHopSize, 0.0f);
    std::copy_n(e_bg_.data(), kHopSize, e_pad_.data() + kHopSize);
    fft_.rfft(e_pad_.data(), E_bg_.data());

    for (int k = 0; k < kNumBins; ++k) {
      const float cur_e_pow = std::norm(E_bg_[k]);
      psd_e_[k] = cfg_.psd_alpha * psd_e_[k] + (1.0f - cfg_.psd_alpha) * cur_e_pow;
    }

    const float dt_ratio = std::min(1.0f, (e_x_blk + 1e-6f) / (e_bg_blk + e_x_blk + 1e-6f));
    const float mu_eff = cfg_.mu * dt_ratio;

    for (int p = 0; p < kNumPartitions; ++p) {
      const int idx = (head_ + p) % kNumPartitions;
      const auto& Xp = X_buf_[idx];
      auto& Wb = W_bg_[p];
      for (int k = 0; k < kNumBins; ++k) {
        const float e_pow = std::max(psd_e_[k], std::norm(E_bg_[k]));
        const float denom = static_cast<float>(kNumPartitions) * psd_x_[k]
                            + cfg_.dt_bin_gamma * e_pow + cfg_.delta;
        const float step = mu_eff / denom;
        const auto grad = cxMulConjA(Xp[k], E_bg_[k]);
        Wb[k] = std::complex<float>(
            cfg_.leakage * Wb[k].real() + step * grad.real(),
            cfg_.leakage * Wb[k].imag() + step * grad.imag());
      }

      // Project onto causal half-window to avoid circular wrap-around aliasing.
      fft_.irfft(Wb.data(), w_time_.data());
      std::fill_n(w_time_.data() + kHopSize, kHopSize, 0.0f);
      fft_.rfft(w_time_.data(), Wb.data());
    }
  }
}

}  // namespace cabin_ecnr
