#pragma once

#include <array>
#include <complex>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/fft256.hpp"

namespace cabin_ecnr {

struct PbfdkfConfig {
  int num_partitions = kNumPartitions;
  float state_transition = 0.999f;
  float p_init = 0.5f;
  float p_min = 1e-6f;
  float q_min = 1e-4f;
  float s_alpha = 0.5f;
  float obs_scale = 1.0f;
  float pre_emph = 0.85f;
  float energy_alpha = 0.85f;
  float delta = 1e-6f;
  float x_energy_thresh = 1e-6f;
  float copy_ratio = 0.70f;
  float copy_mic_ratio = 0.85f;
  int copy_hold_blocks = 5;
  float reset_ratio = 1.5f;
  float reset_mic_ratio = 1.05f;
  int reset_hold_blocks = 6;
  float epc_fg_mic_ratio = 1.05f;
  float epc_bg_mic_ratio = 0.95f;
  int epc_hold_blocks = 6;
  float epc_p_boost = 0.25f;
};

/**
 * Two-Path (Shadow) Partitioned-Block Frequency-Domain Adaptive Kalman Filter (PBFDKF, Enzner & Vary 2006)
 * with first-order pre-whitening and echo-path-change covariance recovery.
 * 50% overlap-save (N=256, hop=128, configurable P <= 32 partitions -> up to 256 ms echo tail).
 * Real-time safe: zero dynamic allocations inside processBlock().
 */
class TwoPathPBFDKF {
 public:
  explicit TwoPathPBFDKF(const PbfdkfConfig& cfg = {});

  void reset();

  void processBlock(
      const float mic[kHopSize],
      const float farend[kHopSize],
      float out_err[kHopSize],
      float out_echo_est[kHopSize] = nullptr);

  const PbfdkfConfig& config() const { return cfg_; }
  int numPartitions() const { return num_partitions_; }

 private:
  PbfdkfConfig cfg_;
  int num_partitions_ = kNumPartitions;
  RealFFT256 fft_{};

  // Persistent filter, Kalman covariance & energy states
  std::array<float, kHopSize> x_prev_{};
  std::array<std::array<std::complex<float>, kNumBins>, kMaxPartitions> X_buf_{};
  std::array<std::array<std::complex<float>, kNumBins>, kMaxPartitions> W_bg_{};
  std::array<std::array<std::complex<float>, kNumBins>, kMaxPartitions> W_fg_{};
  std::array<std::array<float, kNumBins>, kMaxPartitions> P_w_{};
  std::array<float, kNumBins> S_e_{};

  int head_ = 0;
  float eng_x_ = 0.0f;
  float eng_mic_ = 0.0f;
  float eng_efg_ = 0.0f;
  float eng_ebg_ = 0.0f;
  int bg_better_count_ = 0;
  int bg_worse_count_ = 0;
  int epc_count_ = 0;

  float pe_x_ = 0.0f;
  float pe_d_ = 0.0f;
  float de_err_ = 0.0f;
  float de_echo_ = 0.0f;

  // Pre-allocated scratch buffers
  std::array<float, kHopSize> x_blk_{};
  std::array<float, kHopSize> d_blk_{};
  std::array<float, kFftSize> x_frame_{};
  std::array<std::complex<float>, kNumBins> Y_fg_{};
  std::array<std::complex<float>, kNumBins> Y_bg_{};
  std::array<float, kFftSize> y_full_{};
  std::array<float, kHopSize> y_fg_{};
  std::array<float, kHopSize> y_bg_{};
  std::array<float, kHopSize> e_fg_{};
  std::array<float, kHopSize> e_bg_{};
  std::array<float, kFftSize> e_pad_{};
  std::array<std::complex<float>, kNumBins> E_bg_{};
  std::array<float, kNumBins> x_pow_sum_{};
  std::array<float, kNumBins> denom_{};
  std::array<float, kFftSize> w_time_{};
};

}  // namespace cabin_ecnr
