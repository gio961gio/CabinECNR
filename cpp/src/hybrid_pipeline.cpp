#include "cabin_ecnr/hybrid_pipeline.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace cabin_ecnr {

bool HybridPipeline::init(const std::string& weights_bin_path, const HybridConfig& cfg) {
  cfg_ = cfg;
  model_version_ = 0;
  stage2_v1_.reset();
  stage2_v2_.reset();

  if (cfg_.enable_stage2) {
    std::ifstream in(weights_bin_path, std::ios::binary);
    if (!in) {
      return false;
    }
    char magic[4] = {};
    uint32_t version = 0;
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(&version), 4);
    in.close();

    if (!in || std::memcmp(magic, "CECN", 4) != 0) {
      return false;
    }

    if (version == 1) {
      stage2_v1_ = std::make_unique<ErbGruNet>();
      if (!stage2_v1_->loadFromFile(weights_bin_path)) {
        stage2_v1_.reset();
        return false;
      }
      model_version_ = 1;
    } else if (version == 2) {
      stage2_v2_ = std::make_unique<DeepFilterNetV2>();
      if (!stage2_v2_->loadFromFile(weights_bin_path)) {
        stage2_v2_.reset();
        return false;
      }
      model_version_ = 2;
      if (!cfg_.force_partitions && cfg_.stage1.num_partitions == kNumPartitions) {
        cfg_.stage1.num_partitions = 32;  // 256 ms default tail for v2
      }
    } else {
      return false;
    }
  }

  stage1_ = TwoPathPBFDKF(cfg_.stage1);
  reset();
  return true;
}

void HybridPipeline::reset() {
  stage1_.reset();
  stft_e_.reset();
  stft_x_.reset();
  stft_y_.reset();
  if (stage2_v1_) {
    stage2_v1_->reset();
  }
  if (stage2_v2_) {
    stage2_v2_->reset();
  }
  hp_mic_.reset();
  hp_far_.reset();

  mic_hp_.fill(0.0f);
  far_hp_.fill(0.0f);
  e_blk_.fill(0.0f);
  y_blk_.fill(0.0f);
  spec_e_.fill(std::complex<float>(0.0f, 0.0f));
  spec_x_.fill(std::complex<float>(0.0f, 0.0f));
  spec_y_.fill(std::complex<float>(0.0f, 0.0f));
  spec_out_.fill(std::complex<float>(0.0f, 0.0f));
  feats_.fill(0.0f);
  gains_erb_.fill(1.0f);
}

size_t HybridPipeline::weightBytes() const {
  if (model_version_ == 1 && stage2_v1_) {
    return stage2_v1_->weightBytes();
  }
  if (model_version_ == 2 && stage2_v2_) {
    return stage2_v2_->weightBytes();
  }
  return 0;
}

size_t HybridPipeline::activeRamBytes() const {
  size_t bytes = sizeof(HybridPipeline);
  if (stage2_v1_) {
    bytes += sizeof(ErbGruNet);
  }
  if (stage2_v2_) {
    bytes += sizeof(DeepFilterNetV2);
  }
  return bytes;
}

void HybridPipeline::processBlock(
    const float mic[kHopSize],
    const float farend[kHopSize],
    float out[kHopSize],
    float out_stage1[kHopSize]) {
  const float* m_in = mic;
  const float* f_in = farend;
  if (cfg_.enable_hp80) {
    hp_mic_.processBlock(mic, mic_hp_.data());
    hp_far_.processBlock(farend, far_hp_.data());
    m_in = mic_hp_.data();
    f_in = far_hp_.data();
  }

  stage1_.processBlock(m_in, f_in, e_blk_.data(), y_blk_.data());
  if (out_stage1 != nullptr) {
    std::copy_n(e_blk_.data(), kHopSize, out_stage1);
  }

  if (!cfg_.enable_stage2 || model_version_ == 0) {
    std::copy_n(e_blk_.data(), kHopSize, out);
    return;
  }

  stft_e_.analyze(e_blk_.data(), spec_e_.data());
  stft_x_.analyze(f_in, spec_x_.data());
  stft_y_.analyze(y_blk_.data(), spec_y_.data());

  if (model_version_ == 1 && stage2_v1_ && stage2_v1_->isLoaded()) {
    stage2_v1_->extractFeatures(spec_e_.data(), spec_x_.data(), spec_y_.data(), feats_.data());
    stage2_v1_->step(feats_.data(), gains_erb_.data(), cfg_.gain_release_smooth);
    stage2_v1_->applyErbGains(gains_erb_.data(), spec_e_.data());
    stft_e_.synthesize(spec_e_.data(), out);
  } else if (model_version_ == 2 && stage2_v2_ && stage2_v2_->isLoaded()) {
    stage2_v2_->stepAndApply(
        spec_e_.data(),
        spec_x_.data(),
        spec_y_.data(),
        spec_out_.data(),
        cfg_.gain_release_smooth);
    stft_e_.synthesize(spec_out_.data(), out);
  } else {
    std::copy_n(e_blk_.data(), kHopSize, out);
  }
}

}  // namespace cabin_ecnr
