#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <string>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/erb_gru.hpp"

namespace cabin_ecnr {

constexpr int kDfBins = 64;
constexpr int kDfOrder = 3;
constexpr int kDfOutDim = kDfBins * (kDfOrder + 1) * 2;  // 512
constexpr int kV2InputDim = 3 * kNumErbBands + 2 * kNumErbBands + kDfBins;  // 224
constexpr int kV2HiddenDim = 160;

/**
 * Pure C++17 causal DeepFilter-ECNR v2 neural post-filter (~433k parameters, 0 lookahead).
 * Fixed-size internal arrays guarantee zero heap allocations during processBlock().
 */
class DeepFilterNetV2 {
 public:
  DeepFilterNetV2() { reset(); }

  bool loadFromFile(const std::string& path);
  void reset();

  void extractFeatures(
      const std::complex<float> e_spec[kNumBins],
      const std::complex<float> x_spec[kNumBins],
      const std::complex<float> y_spec[kNumBins],
      float out_feats[kV2InputDim]) const;

  void stepAndApply(
      const std::complex<float> e_spec[kNumBins],
      const std::complex<float> x_spec[kNumBins],
      const std::complex<float> y_spec[kNumBins],
      std::complex<float> out_spec[kNumBins],
      float release_smooth = 0.0f);

  bool isLoaded() const { return loaded_; }
  float gainFloor() const { return gain_floor_; }
  size_t weightBytes() const { return weight_bytes_; }

 private:
  bool loaded_ = false;
  float gain_floor_ = 0.017782794f;  // -35 dB default
  size_t weight_bytes_ = 0;

  // Weight & filterbank storage
  std::array<float, kNumErbBands * kNumBins> fb_forward_{};
  std::array<float, kNumBins * kNumErbBands> fb_inverse_{};

  std::array<float, kV2HiddenDim * kV2InputDim> fc_in_w_{};
  std::array<float, kV2HiddenDim> fc_in_b_{};
  std::array<float, kV2HiddenDim> ln_w_{};
  std::array<float, kV2HiddenDim> ln_b_{};

  std::array<float, 3 * kV2HiddenDim * kV2HiddenDim> g1_wih_{};
  std::array<float, 3 * kV2HiddenDim * kV2HiddenDim> g1_whh_{};
  std::array<float, 3 * kV2HiddenDim> g1_bih_{};
  std::array<float, 3 * kV2HiddenDim> g1_bhh_{};

  std::array<float, 3 * kV2HiddenDim * kV2HiddenDim> g2_wih_{};
  std::array<float, 3 * kV2HiddenDim * kV2HiddenDim> g2_whh_{};
  std::array<float, 3 * kV2HiddenDim> g2_bih_{};
  std::array<float, 3 * kV2HiddenDim> g2_bhh_{};

  std::array<float, kNumErbBands * kV2HiddenDim> fc_erb_w_{};
  std::array<float, kNumErbBands> fc_erb_b_{};
  std::array<float, kDfOutDim * kV2HiddenDim> fc_df_w_{};
  std::array<float, kDfOutDim> fc_df_b_{};

  // Persistent recurrent, causal spectral history, and smoothing states
  std::array<float, kV2HiddenDim> h1_{};
  std::array<float, kV2HiddenDim> h2_{};
  std::array<std::array<std::complex<float>, kDfBins>, kDfOrder> e_hist_{};
  std::array<float, kNumErbBands> prev_gains_{};
  bool has_prev_gains_ = false;

  // Pre-allocated scratch buffers
  std::array<float, kV2InputDim> feats_{};
  std::array<float, kV2HiddenDim> x_buf_{};
  std::array<float, kV2HiddenDim> h_skip_{};
  std::array<float, 3 * kV2HiddenDim> gx_buf_{};
  std::array<float, 3 * kV2HiddenDim> gh_buf_{};
  std::array<float, kNumErbBands> gains_erb_{};
  std::array<float, kDfOutDim> df_out_{};
};

}  // namespace cabin_ecnr
