#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/fft256.hpp"

namespace cabin_ecnr {

/**
 * Causal 256-point / 128-hop STFT using a periodic sqrt-Hann window (50% OLA).
 * Total streaming latency with 128-sample block framing is 16.0 ms (zero lookahead).
 */
class STFT256 {
 public:
  STFT256() {
    for (int n = 0; n < kFftSize; ++n) {
      const float hann = 0.5f * (1.0f - std::cos(2.0f * kPi * static_cast<float>(n) / static_cast<float>(kFftSize)));
      w_[n] = std::sqrt(hann);
    }
    reset();
  }

  void reset() {
    in_prev_.fill(0.0f);
    ola_buf_.fill(0.0f);
    frame_.fill(0.0f);
  }

  void analyze(const float block[kHopSize], std::complex<float> spec[kNumBins]) {
    for (int n = 0; n < kHopSize; ++n) {
      frame_[n] = in_prev_[n] * w_[n];
      frame_[n + kHopSize] = block[n] * w_[n + kHopSize];
    }
    std::copy_n(block, kHopSize, in_prev_.data());
    fft_.rfft(frame_.data(), spec);
  }

  void synthesize(const std::complex<float> spec[kNumBins], float out[kHopSize]) {
    fft_.irfft(spec, frame_.data());
    for (int n = 0; n < kHopSize; ++n) {
      out[n] = ola_buf_[n] + frame_[n] * w_[n];
      ola_buf_[n] = frame_[n + kHopSize] * w_[n + kHopSize];
    }
  }

 private:
  std::array<float, kFftSize> w_{};
  std::array<float, kHopSize> in_prev_{};
  std::array<float, kHopSize> ola_buf_{};
  std::array<float, kFftSize> frame_{};
  RealFFT256 fft_{};
};

}  // namespace cabin_ecnr
