#pragma once

#include <array>
#include <complex>
#include <cstddef>
#include <memory>
#include <string>

#include "cabin_ecnr/biquad.hpp"
#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/deep_filter.hpp"
#include "cabin_ecnr/erb_gru.hpp"
#include "cabin_ecnr/pbfdkf.hpp"
#include "cabin_ecnr/stft.hpp"

namespace cabin_ecnr {

struct HybridConfig {
  PbfdkfConfig stage1{};
  bool enable_stage2 = true;
  bool enable_hp80 = false;
  bool force_partitions = false;
  float gain_release_smooth = 0.0f;
};

/**
 * Unified real-time Hybrid Causal ECNR pipeline (auto-detects v1 ERB-GRU or v2 DeepFilter-ECNR):
 *   [Optional HP80] -> [Stage 1: TwoPathPBFDKF] -> [Stage 2: ERB-GRU v1 | DeepFilter v2] -> out
 * Total algorithmic latency: 16.0 ms (8.0 ms block + 8.0 ms STFT OLA, 0 lookahead).
 * Real-time safe: zero heap allocations inside processBlock().
 */
class HybridPipeline {
 public:
  HybridPipeline() = default;

  bool init(const std::string& weights_bin_path, const HybridConfig& cfg = {});
  void reset();

  void processBlock(
      const float mic[kHopSize],
      const float farend[kHopSize],
      float out[kHopSize],
      float out_stage1[kHopSize] = nullptr);

  const HybridConfig& config() const { return cfg_; }
  int modelVersion() const { return model_version_; }
  const ErbGruNet& stage2() const { return *stage2_v1_; }
  size_t weightBytes() const;
  size_t activeRamBytes() const;

 private:
  HybridConfig cfg_{};
  TwoPathPBFDKF stage1_{};
  STFT256 stft_e_{};
  STFT256 stft_x_{};
  STFT256 stft_y_{};
  std::unique_ptr<ErbGruNet> stage2_v1_;
  std::unique_ptr<DeepFilterNetV2> stage2_v2_;
  int model_version_ = 0;
  HighPass80Hz hp_mic_{};
  HighPass80Hz hp_far_{};

  // Pre-allocated scratch buffers
  std::array<float, kHopSize> mic_hp_{};
  std::array<float, kHopSize> far_hp_{};
  std::array<float, kHopSize> e_blk_{};
  std::array<float, kHopSize> y_blk_{};
  std::array<std::complex<float>, kNumBins> spec_e_{};
  std::array<std::complex<float>, kNumBins> spec_x_{};
  std::array<std::complex<float>, kNumBins> spec_y_{};
  std::array<std::complex<float>, kNumBins> spec_out_{};
  std::array<float, kErbInputDim> feats_{};
  std::array<float, kNumErbBands> gains_erb_{};
};

}  // namespace cabin_ecnr
