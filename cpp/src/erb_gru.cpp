#include "cabin_ecnr/erb_gru.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>

namespace cabin_ecnr {

namespace {

inline float sigmoidf(float x) {
  const float c = std::max(-60.0f, std::min(60.0f, x));
  return 1.0f / (1.0f + std::exp(-c));
}

inline float dotProduct8(const float* __restrict__ a, const float* __restrict__ b, int n) {
  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
  for (int j = 0; j < n; j += 8) {
    s0 += a[j + 0] * b[j + 0];
    s1 += a[j + 1] * b[j + 1];
    s2 += a[j + 2] * b[j + 2];
    s3 += a[j + 3] * b[j + 3];
    s4 += a[j + 4] * b[j + 4];
    s5 += a[j + 5] * b[j + 5];
    s6 += a[j + 6] * b[j + 6];
    s7 += a[j + 7] * b[j + 7];
  }
  return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7));
}

template <size_t N>
bool readFloatArray(std::ifstream& in, std::array<float, N>& dst, size_t& total_bytes) {
  const size_t nbytes = N * sizeof(float);
  in.read(reinterpret_cast<char*>(dst.data()), static_cast<std::streamsize>(nbytes));
  if (!in) {
    return false;
  }
  total_bytes += nbytes;
  return true;
}

void runGruLayer(
    const float* __restrict__ in_vec,
    const float* __restrict__ w_ih,
    const float* __restrict__ w_hh,
    const float* __restrict__ b_ih,
    const float* __restrict__ b_hh,
    float* __restrict__ h_state,
    float* __restrict__ gx,
    float* __restrict__ gh) {
  constexpr int H = kErbHiddenDim;
  constexpr int G = 3 * H;

  for (int i = 0; i < G; ++i) {
    gx[i] = b_ih[i] + dotProduct8(w_ih + i * H, in_vec, H);
  }

  for (int i = 0; i < G; ++i) {
    gh[i] = b_hh[i] + dotProduct8(w_hh + i * H, h_state, H);
  }

  for (int i = 0; i < H; ++i) {
    const float r = sigmoidf(gx[i] + gh[i]);
    const float z = sigmoidf(gx[H + i] + gh[H + i]);
    const float n = std::tanh(gx[2 * H + i] + r * gh[2 * H + i]);
    h_state[i] = (1.0f - z) * n + z * h_state[i];
  }
}

}  // namespace

bool ErbGruNet::loadFromFile(const std::string& path) {
  loaded_ = false;
  weight_bytes_ = 0;

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return false;
  }

  char magic[4] = {};
  uint32_t version = 0;
  uint32_t input_dim = 0;
  uint32_t hidden_dim = 0;
  uint32_t n_bands = 0;
  uint32_t n_bins = 0;
  float gain_floor = 0.0f;

  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&version), 4);
  in.read(reinterpret_cast<char*>(&input_dim), 4);
  in.read(reinterpret_cast<char*>(&hidden_dim), 4);
  in.read(reinterpret_cast<char*>(&n_bands), 4);
  in.read(reinterpret_cast<char*>(&n_bins), 4);
  in.read(reinterpret_cast<char*>(&gain_floor), 4);

  if (!in || std::memcmp(magic, "CECN", 4) != 0 || version != 1 ||
      input_dim != kErbInputDim || hidden_dim != kErbHiddenDim ||
      n_bands != kNumErbBands || n_bins != kNumBins) {
    return false;
  }

  gain_floor_ = gain_floor;
  size_t total_bytes = 28;

  bool ok = true;
  ok &= readFloatArray(in, fb_forward_, total_bytes);
  ok &= readFloatArray(in, fb_inverse_, total_bytes);
  ok &= readFloatArray(in, fc_in_w_, total_bytes);
  ok &= readFloatArray(in, fc_in_b_, total_bytes);
  ok &= readFloatArray(in, ln_w_, total_bytes);
  ok &= readFloatArray(in, ln_b_, total_bytes);
  ok &= readFloatArray(in, g1_wih_, total_bytes);
  ok &= readFloatArray(in, g1_whh_, total_bytes);
  ok &= readFloatArray(in, g1_bih_, total_bytes);
  ok &= readFloatArray(in, g1_bhh_, total_bytes);
  ok &= readFloatArray(in, g2_wih_, total_bytes);
  ok &= readFloatArray(in, g2_whh_, total_bytes);
  ok &= readFloatArray(in, g2_bih_, total_bytes);
  ok &= readFloatArray(in, g2_bhh_, total_bytes);
  ok &= readFloatArray(in, fc_out_w_, total_bytes);
  ok &= readFloatArray(in, fc_out_b_, total_bytes);

  if (!ok || in.peek() != std::ifstream::traits_type::eof()) {
    return false;
  }

  weight_bytes_ = total_bytes;
  loaded_ = true;
  reset();
  return true;
}

void ErbGruNet::reset() {
  h1_.fill(0.0f);
  h2_.fill(0.0f);
  prev_gains_.fill(1.0f);
  has_prev_gains_ = false;
  x_buf_.fill(0.0f);
  h_skip_.fill(0.0f);
  gx_buf_.fill(0.0f);
  gh_buf_.fill(0.0f);
}

void ErbGruNet::extractFeatures(
    const std::complex<float> e_spec[kNumBins],
    const std::complex<float> x_spec[kNumBins],
    const std::complex<float> y_spec[kNumBins],
    float out_feats[kErbInputDim]) const {
  const std::complex<float>* specs[3] = {e_spec, x_spec, y_spec};
  for (int s = 0; s < 3; ++s) {
    const std::complex<float>* sp = specs[s];
    const int out_off = s * kNumErbBands;
    for (int f = 0; f < kNumErbBands; ++f) {
      const float* row = fb_forward_.data() + f * kNumBins;
      float p = 0.0f;
      for (int k = 0; k < kNumBins; ++k) {
        const float re = sp[k].real();
        const float im = sp[k].imag();
        p += row[k] * (re * re + im * im);
      }
      out_feats[out_off + f] = 0.25f * std::log10(p + 1e-8f) + 1.0f;
    }
  }
}

void ErbGruNet::step(
    const float feats[kErbInputDim],
    float out_gains_erb[kNumErbBands],
    float release_smooth) {
  // 1. fc_in
  float sum = 0.0f;
  for (int i = 0; i < kErbHiddenDim; ++i) {
    const float acc = fc_in_b_[i] + dotProduct8(fc_in_w_.data() + i * kErbInputDim, feats, kErbInputDim);
    x_buf_[i] = acc;
    sum += acc;
  }

  // 2. LayerNorm + SiLU
  const float mean = sum / static_cast<float>(kErbHiddenDim);
  float var_sum = 0.0f;
  for (int i = 0; i < kErbHiddenDim; ++i) {
    const float d = x_buf_[i] - mean;
    var_sum += d * d;
  }
  const float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(kErbHiddenDim) + 1e-5f);
  for (int i = 0; i < kErbHiddenDim; ++i) {
    const float norm_x = (x_buf_[i] - mean) * inv_std * ln_w_[i] + ln_b_[i];
    x_buf_[i] = norm_x * sigmoidf(norm_x);
  }

  // 3. GRU 1 & GRU 2
  runGruLayer(
      x_buf_.data(),
      g1_wih_.data(),
      g1_whh_.data(),
      g1_bih_.data(),
      g1_bhh_.data(),
      h1_.data(),
      gx_buf_.data(),
      gh_buf_.data());

  runGruLayer(
      h1_.data(),
      g2_wih_.data(),
      g2_whh_.data(),
      g2_bih_.data(),
      g2_bhh_.data(),
      h2_.data(),
      gx_buf_.data(),
      gh_buf_.data());

  // 4. Residual skip + fc_out + sigmoid + gain floor (+ optional asymmetric release smoothing)
  for (int i = 0; i < kErbHiddenDim; ++i) {
    h_skip_[i] = h2_[i] + h1_[i];
  }

  for (int b = 0; b < kNumErbBands; ++b) {
    const float acc = fc_out_b_[b] + dotProduct8(fc_out_w_.data() + b * kErbHiddenDim, h_skip_.data(), kErbHiddenDim);
    const float raw = sigmoidf(acc);
    float g = gain_floor_ + (1.0f - gain_floor_) * raw;
    if (release_smooth > 0.0f) {
      if (!has_prev_gains_) {
        prev_gains_[b] = g;
      } else if (g < prev_gains_[b]) {
        g = release_smooth * prev_gains_[b] + (1.0f - release_smooth) * g;
      }
      prev_gains_[b] = g;
    }
    out_gains_erb[b] = g;
  }
  has_prev_gains_ = true;
}

void ErbGruNet::applyErbGains(
    const float gains_erb[kNumErbBands],
    std::complex<float> spec[kNumBins]) const {
  for (int k = 0; k < kNumBins; ++k) {
    const float g_bin = dotProduct8(fb_inverse_.data() + k * kNumErbBands, gains_erb, kNumErbBands);
    spec[k] = std::complex<float>(spec[k].real() * g_bin, spec[k].imag() * g_bin);
  }
}

}  // namespace cabin_ecnr
