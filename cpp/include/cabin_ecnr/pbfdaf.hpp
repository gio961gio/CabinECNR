#pragma once

#include <array>
#include <complex>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/fft256.hpp"

namespace cabin_ecnr {

struct PbfdafConfig {
  float mu = 1.2f;
  float psd_alpha = 0.85f;
  float energy_alpha = 0.85f;
  float delta = 1e-6f;
  float x_energy_thresh = 1e-6f;
  float copy_ratio = 0.65f;
  float copy_mic_ratio = 0.85f;
  int copy_hold_blocks = 8;
  float reset_ratio = 1.5f;
  float reset_mic_ratio = 1.05f;
  int reset_hold_blocks = 6;
  float leakage = 0.9999f;
  float dt_bin_gamma = 24.0f;
};

/**
 * Two-Path (Shadow) Partitioned Block Frequency-Domain Adaptive Filter (PBFDAF).
 * 50% overlap-save (N=256, hop=128, P=16 partitions -> 128 ms echo tail).
 * Real-time safe: zero dynamic allocations inside processBlock().
 */
class TwoPathPBFDAF {
 public:
  explicit TwoPathPBFDAF(const PbfdafConfig& cfg = {});

  void reset();

  void processBlock(
      const float mic[kHopSize],
      const float farend[kHopSize],
      float out_err[kHopSize],
      float out_echo_est[kHopSize] = nullptr);

  const PbfdafConfig& config() const { return cfg_; }

 private:
  PbfdafConfig cfg_;
  RealFFT256 fft_{};

  // Persistent filter & energy states
  std::array<float, kHopSize> x_prev_{};
  std::array<std::array<std::complex<float>, kNumBins>, kNumPartitions> X_buf_{};
  std::array<std::array<std::complex<float>, kNumBins>, kNumPartitions> W_bg_{};
  std::array<std::array<std::complex<float>, kNumBins>, kNumPartitions> W_fg_{};
  std::array<float, kNumBins> psd_x_{};
  std::array<float, kNumBins> psd_e_{};

  int head_ = 0;
  float eng_x_ = 0.0f;
  float eng_mic_ = 0.0f;
  float eng_efg_ = 0.0f;
  float eng_ebg_ = 0.0f;
  int bg_better_count_ = 0;
  int bg_worse_count_ = 0;

  // Pre-allocated scratch buffers
  std::array<float, kFftSize> x_frame_{};
  std::array<std::complex<float>, kNumBins> Y_fg_{};
  std::array<std::complex<float>, kNumBins> Y_bg_{};
  std::array<float, kFftSize> y_full_{};
  std::array<float, kHopSize> e_fg_{};
  std::array<float, kHopSize> e_bg_{};
  std::array<float, kHopSize> y_fg_{};
  std::array<float, kHopSize> y_bg_{};
  std::array<float, kFftSize> e_pad_{};
  std::array<std::complex<float>, kNumBins> E_bg_{};
  std::array<float, kFftSize> w_time_{};
};

}  // namespace cabin_ecnr
