#pragma once

#include <array>
#include <cmath>
#include <complex>

#include "cabin_ecnr/config.hpp"

namespace cabin_ecnr {

/**
 * Fixed-size 256-point real FFT/IFFT matching NumPy's rfft/irfft scaling.
 * Structure-of-Arrays internal buffers with contiguous stage twiddles and zero heap allocations.
 */
class RealFFT256 {
 public:
  RealFFT256() {
    for (int i = 0; i < kFftSize; ++i) {
      int x = i;
      int rev = 0;
      for (int b = 0; b < 8; ++b) {
        rev = (rev << 1) | (x & 1);
        x >>= 1;
      }
      bitrev_[i] = rev;
    }

    int off = 0;
    for (int s = 1; s <= 8; ++s) {
      const int m = 1 << s;
      const int half = m >> 1;
      stage_off_[s - 1] = off;
      for (int k = 0; k < half; ++k) {
        const float angle = -2.0f * kPi * static_cast<float>(k) / static_cast<float>(m);
        tw_re_[off] = std::cos(angle);
        tw_im_[off] = std::sin(angle);
        ++off;
      }
    }
  }

  void rfft(const float in[kFftSize], std::complex<float> out[kNumBins]) const {
    for (int i = 0; i < kFftSize; ++i) {
      const int br = bitrev_[i];
      work_re_[br] = in[i];
      work_im_[br] = 0.0f;
    }

    runButterflies(false);

    for (int k = 0; k < kNumBins; ++k) {
      out[k] = std::complex<float>(work_re_[k], work_im_[k]);
    }
  }

  void irfft(const std::complex<float> in[kNumBins], float out[kFftSize]) const {
    work_re_[bitrev_[0]] = in[0].real();
    work_im_[bitrev_[0]] = 0.0f;
    for (int k = 1; k < kFftSize / 2; ++k) {
      const int br_pos = bitrev_[k];
      const int br_neg = bitrev_[kFftSize - k];
      work_re_[br_pos] = in[k].real();
      work_im_[br_pos] = in[k].imag();
      work_re_[br_neg] = in[k].real();
      work_im_[br_neg] = -in[k].imag();
    }
    const int br_nyq = bitrev_[kFftSize / 2];
    work_re_[br_nyq] = in[kFftSize / 2].real();
    work_im_[br_nyq] = 0.0f;

    runButterflies(true);

    constexpr float inv_n = 1.0f / static_cast<float>(kFftSize);
    for (int i = 0; i < kFftSize; ++i) {
      out[i] = work_re_[i] * inv_n;
    }
  }

 private:
  void runButterflies(bool inverse) const {
    const float inv_sign = inverse ? -1.0f : 1.0f;
    for (int s = 1; s <= 8; ++s) {
      const int m = 1 << s;
      const int half = m >> 1;
      const float* tw_r = tw_re_.data() + stage_off_[s - 1];
      const float* tw_i = tw_im_.data() + stage_off_[s - 1];

      for (int start = 0; start < kFftSize; start += m) {
        float* ur_ptr = work_re_.data() + start;
        float* ui_ptr = work_im_.data() + start;
        float* vr_ptr = ur_ptr + half;
        float* vi_ptr = ui_ptr + half;
        for (int k = 0; k < half; ++k) {
          const float wr = tw_r[k];
          const float wi = inv_sign * tw_i[k];
          const float vr = vr_ptr[k];
          const float vi = vi_ptr[k];
          const float tr = wr * vr - wi * vi;
          const float ti = wr * vi + wi * vr;
          const float ur = ur_ptr[k];
          const float ui = ui_ptr[k];
          ur_ptr[k] = ur + tr;
          ui_ptr[k] = ui + ti;
          vr_ptr[k] = ur - tr;
          vi_ptr[k] = ui - ti;
        }
      }
    }
  }

  std::array<int, kFftSize> bitrev_{};
  std::array<int, 8> stage_off_{};
  std::array<float, kFftSize - 1> tw_re_{};
  std::array<float, kFftSize - 1> tw_im_{};
  mutable std::array<float, kFftSize> work_re_{};
  mutable std::array<float, kFftSize> work_im_{};
};

}  // namespace cabin_ecnr
