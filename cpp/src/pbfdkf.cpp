#include "cabin_ecnr/pbfdkf.hpp"

#include <algorithm>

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

TwoPathPBFDKF::TwoPathPBFDKF(const PbfdkfConfig& cfg)
    : cfg_(cfg),
      num_partitions_(std::clamp(cfg.num_partitions, 1, kMaxPartitions)) {
  reset();
}

void TwoPathPBFDKF::reset() {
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
  for (auto& part : P_w_) {
    part.fill(cfg_.p_init);
  }
  S_e_.fill(1e-4f);

  head_ = 0;
  eng_x_ = 0.0f;
  eng_mic_ = 0.0f;
  eng_efg_ = 0.0f;
  eng_ebg_ = 0.0f;
  bg_better_count_ = 0;
  bg_worse_count_ = 0;
  epc_count_ = 0;

  pe_x_ = 0.0f;
  pe_d_ = 0.0f;
  de_err_ = 0.0f;
  de_echo_ = 0.0f;

  x_blk_.fill(0.0f);
  d_blk_.fill(0.0f);
  x_frame_.fill(0.0f);
  Y_fg_.fill(std::complex<float>(0.0f, 0.0f));
  Y_bg_.fill(std::complex<float>(0.0f, 0.0f));
  y_full_.fill(0.0f);
  y_fg_.fill(0.0f);
  y_bg_.fill(0.0f);
  e_fg_.fill(0.0f);
  e_bg_.fill(0.0f);
  e_pad_.fill(0.0f);
  E_bg_.fill(std::complex<float>(0.0f, 0.0f));
  x_pow_sum_.fill(0.0f);
  denom_.fill(0.0f);
  w_time_.fill(0.0f);
}

void TwoPathPBFDKF::processBlock(
    const float mic[kHopSize],
    const float farend[kHopSize],
    float out_err[kHopSize],
    float out_echo_est[kHopSize]) {
  // 1. Optional first-order pre-emphasis (pre-whitening)
  if (cfg_.pre_emph > 0.0f) {
    for (int i = 0; i < kHopSize; ++i) {
      x_blk_[i] = farend[i] - cfg_.pre_emph * pe_x_;
      pe_x_ = farend[i];
      d_blk_[i] = mic[i] - cfg_.pre_emph * pe_d_;
      pe_d_ = mic[i];
    }
  } else {
    std::copy_n(farend, kHopSize, x_blk_.data());
    std::copy_n(mic, kHopSize, d_blk_.data());
  }

  // 2. Overlap-save far-end frame and push FFT into circular buffer
  std::copy_n(x_prev_.data(), kHopSize, x_frame_.data());
  std::copy_n(x_blk_.data(), kHopSize, x_frame_.data() + kHopSize);
  std::copy_n(x_blk_.data(), kHopSize, x_prev_.data());

  head_ = (head_ + num_partitions_ - 1) % num_partitions_;
  fft_.rfft(x_frame_.data(), X_buf_[head_].data());

  // 3. Block mean-square energies and exponential smoothing
  const float e_x_blk = meanSquare(x_blk_.data(), kHopSize);
  const float e_d_blk = meanSquare(d_blk_.data(), kHopSize);
  eng_x_ = cfg_.energy_alpha * eng_x_ + (1.0f - cfg_.energy_alpha) * e_x_blk;
  eng_mic_ = cfg_.energy_alpha * eng_mic_ + (1.0f - cfg_.energy_alpha) * e_d_blk;

  // 4. Kalman state & covariance prediction on background filter W_bg_ / P_w_
  const float A = cfg_.state_transition;
  const float A2 = A * A;
  const float one_minus_A2 = 1.0f - A2;
  for (int p = 0; p < num_partitions_; ++p) {
    auto& Wb = W_bg_[p];
    auto& Pw = P_w_[p];
    for (int k = 0; k < kNumBins; ++k) {
      Wb[k] = std::complex<float>(A * Wb[k].real(), A * Wb[k].imag());
      const float w_pow = std::norm(Wb[k]);
      Pw[k] = A2 * Pw[k] + one_minus_A2 * w_pow + cfg_.q_min;
    }
  }

  // 5. Frequency-domain convolution for FG and BG filters
  Y_fg_.fill(std::complex<float>(0.0f, 0.0f));
  Y_bg_.fill(std::complex<float>(0.0f, 0.0f));
  for (int p = 0; p < num_partitions_; ++p) {
    const int idx = (head_ + p) % num_partitions_;
    const auto& Xp = X_buf_[idx];
    const auto& Wf = W_fg_[p];
    const auto& Wb = W_bg_[p];
    for (int k = 0; k < kNumBins; ++k) {
      Y_fg_[k] += cxMul(Wf[k], Xp[k]);
      Y_bg_[k] += cxMul(Wb[k], Xp[k]);
    }
  }

  fft_.irfft(Y_fg_.data(), y_full_.data());
  std::copy_n(y_full_.data() + kHopSize, kHopSize, y_fg_.data());

  fft_.irfft(Y_bg_.data(), y_full_.data());
  std::copy_n(y_full_.data() + kHopSize, kHopSize, y_bg_.data());

  for (int n = 0; n < kHopSize; ++n) {
    e_fg_[n] = d_blk_[n] - y_fg_[n];
    e_bg_[n] = d_blk_[n] - y_bg_[n];
  }

  // 6. Smooth error energies
  const float e_fg_blk = meanSquare(e_fg_.data(), kHopSize);
  const float e_bg_blk = meanSquare(e_bg_.data(), kHopSize);
  eng_efg_ = cfg_.energy_alpha * eng_efg_ + (1.0f - cfg_.energy_alpha) * e_fg_blk;
  eng_ebg_ = cfg_.energy_alpha * eng_ebg_ + (1.0f - cfg_.energy_alpha) * e_bg_blk;

  // 7. Echo-path-change covariance recovery when both paths underperform raw mic
  if (eng_x_ > cfg_.x_energy_thresh &&
      eng_efg_ > cfg_.epc_fg_mic_ratio * eng_mic_ &&
      eng_ebg_ > cfg_.epc_bg_mic_ratio * eng_mic_) {
    ++epc_count_;
    if (epc_count_ >= cfg_.epc_hold_blocks) {
      for (int p = 0; p < num_partitions_; ++p) {
        for (int k = 0; k < kNumBins; ++k) {
          P_w_[p][k] = std::max(P_w_[p][k], cfg_.epc_p_boost);
          W_bg_[p][k] = std::complex<float>(0.0f, 0.0f);
        }
      }
      epc_count_ = 0;
    }
  } else {
    epc_count_ = 0;
  }

  // 8. Two-path shadow transfer & divergence reset
  bool copied = false;
  if (eng_ebg_ < cfg_.copy_ratio * eng_efg_ && eng_ebg_ < cfg_.copy_mic_ratio * eng_mic_) {
    ++bg_better_count_;
    if (bg_better_count_ >= cfg_.copy_hold_blocks) {
      for (int p = 0; p < num_partitions_; ++p) {
        W_fg_[p] = W_bg_[p];
      }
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
      for (int p = 0; p < num_partitions_; ++p) {
        W_bg_[p] = W_fg_[p];
        for (int k = 0; k < kNumBins; ++k) {
          P_w_[p][k] = std::min(P_w_[p][k], 0.05f);
        }
      }
      eng_ebg_ = eng_efg_;
      bg_worse_count_ = 0;
    }
  } else {
    bg_worse_count_ = 0;
  }

  // 9. Select output + exact de-emphasis
  const float* err_src = copied ? e_bg_.data() : e_fg_.data();
  const float* echo_src = copied ? y_bg_.data() : y_fg_.data();
  if (cfg_.pre_emph > 0.0f) {
    for (int i = 0; i < kHopSize; ++i) {
      de_err_ = err_src[i] + cfg_.pre_emph * de_err_;
      out_err[i] = de_err_;
    }
    if (out_echo_est != nullptr) {
      for (int i = 0; i < kHopSize; ++i) {
        de_echo_ = echo_src[i] + cfg_.pre_emph * de_echo_;
        out_echo_est[i] = de_echo_;
      }
    }
  } else {
    std::copy_n(err_src, kHopSize, out_err);
    if (out_echo_est != nullptr) {
      std::copy_n(echo_src, kHopSize, out_echo_est);
    }
  }

  // 10. Kalman measurement update on W_bg_ and P_w_
  if (eng_x_ > cfg_.x_energy_thresh) {
    std::fill_n(e_pad_.data(), kHopSize, 0.0f);
    std::copy_n(e_bg_.data(), kHopSize, e_pad_.data() + kHopSize);
    fft_.rfft(e_pad_.data(), E_bg_.data());

    x_pow_sum_.fill(0.0f);
    for (int p = 0; p < num_partitions_; ++p) {
      const int idx = (head_ + p) % num_partitions_;
      const auto& Xp = X_buf_[idx];
      const auto& Pw = P_w_[p];
      for (int k = 0; k < kNumBins; ++k) {
        x_pow_sum_[k] += Pw[k] * std::norm(Xp[k]);
      }
    }

    for (int k = 0; k < kNumBins; ++k) {
      const float e_cur = std::norm(E_bg_[k]);
      S_e_[k] = cfg_.s_alpha * S_e_[k] + (1.0f - cfg_.s_alpha) * e_cur;
      const float s_obs = std::max(S_e_[k], e_cur);
      denom_[k] = 0.5f * x_pow_sum_[k] + cfg_.obs_scale * s_obs + cfg_.delta;
    }

    for (int p = 0; p < num_partitions_; ++p) {
      const int idx = (head_ + p) % num_partitions_;
      const auto& Xp = X_buf_[idx];
      auto& Wb = W_bg_[p];
      auto& Pw = P_w_[p];
      for (int k = 0; k < kNumBins; ++k) {
        const float xp2 = std::norm(Xp[k]);
        const float mu_pk = Pw[k] / denom_[k];
        const auto grad = cxMulConjA(Xp[k], E_bg_[k]);
        Wb[k] = std::complex<float>(
            Wb[k].real() + mu_pk * grad.real(),
            Wb[k].imag() + mu_pk * grad.imag());
        const float red = std::min(0.95f, 0.5f * mu_pk * xp2);
        Pw[k] = std::max(cfg_.p_min, (1.0f - red) * Pw[k]);
      }

      // Causal half-window projection
      fft_.irfft(Wb.data(), w_time_.data());
      std::fill_n(w_time_.data() + kHopSize, kHopSize, 0.0f);
      fft_.rfft(w_time_.data(), Wb.data());
    }
  }
}

}  // namespace cabin_ecnr
