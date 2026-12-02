#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <string>

#include "cabin_ecnr/config.hpp"

namespace cabin_ecnr {

constexpr int kNumErbBands = 32;
constexpr int kErbInputDim = 3 * kNumErbBands;  // 96
constexpr int kErbHiddenDim = 128;

/**
 * Pure C++17 causal ERB-GRU neural post-filter (~215k parameters, 0 lookahead).
 * Fixed-size internal arrays guarantee zero heap allocations during inference.
 */
class ErbGruNet {
 public:
  ErbGruNet() { reset(); }

  bool loadFromFile(const std::string& path);
  void reset();

  void extractFeatures(
      const std::complex<float> e_spec[kNumBins],
      const std::complex<float> x_spec[kNumBins],
      const std::complex<float> y_spec[kNumBins],
      float out_feats[kErbInputDim]) const;

  void step(
      const float feats[kErbInputDim],
      float out_gains_erb[kNumErbBands],
      float release_smooth = 0.0f);

  void applyErbGains(
      const float gains_erb[kNumErbBands],
      std::complex<float> spec[kNumBins]) const;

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

  std::array<float, kErbHiddenDim * kErbInputDim> fc_in_w_{};
  std::array<float, kErbHiddenDim> fc_in_b_{};
  std::array<float, kErbHiddenDim> ln_w_{};
  std::array<float, kErbHiddenDim> ln_b_{};

  std::array<float, 3 * kErbHiddenDim * kErbHiddenDim> g1_wih_{};
  std::array<float, 3 * kErbHiddenDim * kErbHiddenDim> g1_whh_{};
  std::array<float, 3 * kErbHiddenDim> g1_bih_{};
  std::array<float, 3 * kErbHiddenDim> g1_bhh_{};

  std::array<float, 3 * kErbHiddenDim * kErbHiddenDim> g2_wih_{};
  std::array<float, 3 * kErbHiddenDim * kErbHiddenDim> g2_whh_{};
  std::array<float, 3 * kErbHiddenDim> g2_bih_{};
  std::array<float, 3 * kErbHiddenDim> g2_bhh_{};

  std::array<float, kNumErbBands * kErbHiddenDim> fc_out_w_{};
  std::array<float, kNumErbBands> fc_out_b_{};

  // Persistent recurrent & smoothing states
  std::array<float, kErbHiddenDim> h1_{};
  std::array<float, kErbHiddenDim> h2_{};
  std::array<float, kNumErbBands> prev_gains_{};
  bool has_prev_gains_ = false;

  // Pre-allocated scratch buffers
  std::array<float, kErbHiddenDim> x_buf_{};
  std::array<float, kErbHiddenDim> h_skip_{};
  std::array<float, 3 * kErbHiddenDim> gx_buf_{};
  std::array<float, 3 * kErbHiddenDim> gh_buf_{};
};

}  // namespace cabin_ecnr
