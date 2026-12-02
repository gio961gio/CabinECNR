#pragma once

#include <cmath>

#include "cabin_ecnr/config.hpp"

namespace cabin_ecnr {

/**
 * 2nd-order Butterworth high-pass biquad at 80 Hz (16 kHz sample rate), Direct Form II Transposed.
 * Removes automotive engine/road sub-sonic rumble and DC offset with zero extra block latency.
 */
class HighPass80Hz {
 public:
  HighPass80Hz() {
    constexpr float fc = 80.0f;
    constexpr float q = 0.70710678f;
    const float w0 = 2.0f * kPi * fc / static_cast<float>(kSampleRate);
    const float cos_w0 = std::cos(w0);
    const float alpha = std::sin(w0) / (2.0f * q);
    const float a0 = 1.0f + alpha;

    b0_ = ((1.0f + cos_w0) * 0.5f) / a0;
    b1_ = -(1.0f + cos_w0) / a0;
    b2_ = ((1.0f + cos_w0) * 0.5f) / a0;
    a1_ = (-2.0f * cos_w0) / a0;
    a2_ = (1.0f - alpha) / a0;
    reset();
  }

  void reset() {
    z1_ = 0.0f;
    z2_ = 0.0f;
  }

  void processBlock(const float in[kHopSize], float out[kHopSize]) {
    for (int n = 0; n < kHopSize; ++n) {
      const float x = in[n];
      const float y = b0_ * x + z1_;
      z1_ = b1_ * x - a1_ * y + z2_;
      z2_ = b2_ * x - a2_ * y;
      out[n] = y;
    }
  }

 private:
  float b0_ = 1.0f;
  float b1_ = 0.0f;
  float b2_ = 0.0f;
  float a1_ = 0.0f;
  float a2_ = 0.0f;
  float z1_ = 0.0f;
  float z2_ = 0.0f;
};

}  // namespace cabin_ecnr
