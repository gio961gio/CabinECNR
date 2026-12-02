#include "cabin_ecnr/deep_filter.hpp"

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

void runGruLayerV2(
    const float* __restrict__ in_vec,
    const float* __restrict__ w_ih,
    const float* __restrict__ w_hh,
    const float* __restrict__ b_ih,
    const float* __restrict__ b_hh,
    float* __restrict__ h_state,
    float* __restrict__ gx,
    float* __restrict__ gh) {
  constexpr int H = kV2HiddenDim;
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

bool DeepFilterNetV2::loadFromFile(const std::string& path) {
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
  uint32_t df_bins = 0;
  uint32_t df_order = 0;
  float gain_floor = 0.0f;

  in.read(magic, 4);
  in.read(reinterpret_cast<char*>(&version), 4);
  in.read(reinterpret_cast<char*>(&input_dim), 4);
  in.read(reinterpret_cast<char*>(&hidden_dim), 4);
  in.read(reinterpret_cast<char*>(&n_bands), 4);
  in.read(reinterpret_cast<char*>(&n_bins), 4);
  in.read(reinterpret_cast<char*>(&df_bins), 4);
  in.read(reinterpret_cast<char*>(&df_order), 4);
  in.read(reinterpret_cast<char*>(&gain_floor), 4);

  if (!in || std::memcmp(magic, "CECN", 4) != 0 || version != 2 ||
      input_dim != kV2InputDim || hidden_dim != kV2HiddenDim ||
      n_bands != kNumErbBands || n_bins != kNumBins ||
      df_bins != kDfBins || df_order != kDfOrder) {
    return false;
  }

  gain_floor_ = gain_floor;
  size_t total_bytes = 36;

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
  ok &= readFloatArray(in, fc_erb_w_, total_bytes);
  ok &= readFloatArray(in, fc_erb_b_, total_bytes);
  ok &= readFloatArray(in, fc_df_w_, total_bytes);
  ok &= readFloatArray(in, fc_df_b_, total_bytes);

  if (!ok || in.peek() != std::ifstream::traits_type::eof()) {
    return false;
  }

  weight_bytes_ = total_bytes;
  loaded_ = true;
  reset();
  return true;
}

void DeepFilterNetV2::reset() {
  h1_.fill(0.0f);
  h2_.fill(0.0f);
  for (auto& lag_buf : e_hist_) {
    lag_buf.fill(std::complex<float>(0.0f, 0.0f));
  }
  prev_gains_.fill(1.0f);
  has_prev_gains_ = false;
  feats_.fill(0.0f);
  x_buf_.fill(0.0f);
  h_skip_.fill(0.0f);
  gx_buf_.fill(0.0f);
  gh_buf_.fill(0.0f);
  gains_erb_.fill(1.0f);
  df_out_.fill(0.0f);
}

void DeepFilterNetV2::extractFeatures(
    const std::complex<float> e_spec[kNumBins],
    const std::complex<float> x_spec[kNumBins],
    const std::complex<float> y_spec[kNumBins],
    float out_feats[kV2InputDim]) const {
  std::array<float, kNumErbBands> pe_erb{};
  std::array<float, kNumErbBands> py_erb{};

  for (int f = 0; f < kNumErbBands; ++f) {
    const float* row = fb_forward_.data() + f * kNumBins;
    float pe = 0.0f;
    float px = 0.0f;
    float py = 0.0f;
    float cre = 0.0f;
    float cim = 0.0f;

    for (int k = 0; k < kNumBins; ++k) {
      const float w = row[k];
      const float er = e_spec[k].real();
      const float ei = e_spec[k].imag();
      const float xr = x_spec[k].real();
      const float xi = x_spec[k].imag();
      const float yr = y_spec[k].real();
      const float yi = y_spec[k].imag();

      pe += w * (er * er + ei * ei);
      px += w * (xr * xr + xi * xi);
      py += w * (yr * yr + yi * yi);
      cre += w * (er * yr + ei * yi);
      cim += w * (ei * yr - er * yi);
    }

    pe_erb[f] = pe;
    py_erb[f] = py;

    out_feats[0 * kNumErbBands + f] = 0.25f * std::log10(pe + 1e-8f) + 1.0f;
    out_feats[1 * kNumErbBands + f] = 0.25f * std::log10(px + 1e-8f) + 1.0f;
    out_feats[2 * kNumErbBands + f] = 0.25f * std::log10(py + 1e-8f) + 1.0f;

    const float denom = std::sqrt(pe * py) + 1e-8f;
    out_feats[3 * kNumErbBands + f] = std::max(-1.0f, std::min(1.0f, cre / denom));
    out_feats[4 * kNumErbBands + f] = std::max(-1.0f, std::min(1.0f, cim / denom));
  }

  for (int k = 0; k < kDfBins; ++k) {
    const float er = e_spec[k].real();
    const float ei = e_spec[k].imag();
    out_feats[5 * kNumErbBands + k] = 0.25f * std::log10(er * er + ei * ei + 1e-8f) + 1.0f;
  }
}

void DeepFilterNetV2::stepAndApply(
    const std::complex<float> e_spec[kNumBins],
    const std::complex<float> x_spec[kNumBins],
    const std::complex<float> y_spec[kNumBins],
    std::complex<float> out_spec[kNumBins],
    float release_smooth) {
  extractFeatures(e_spec, x_spec, y_spec, feats_.data());

  // 1. fc_in (224 -> 160)
  float sum = 0.0f;
  for (int i = 0; i < kV2HiddenDim; ++i) {
    const float acc = fc_in_b_[i] + dotProduct8(fc_in_w_.data() + i * kV2InputDim, feats_.data(), kV2InputDim);
    x_buf_[i] = acc;
    sum += acc;
  }

  // 2. LayerNorm + SiLU
  const float mean = sum / static_cast<float>(kV2HiddenDim);
  float var_sum = 0.0f;
  for (int i = 0; i < kV2HiddenDim; ++i) {
    const float d = x_buf_[i] - mean;
    var_sum += d * d;
  }
  const float inv_std = 1.0f / std::sqrt(var_sum / static_cast<float>(kV2HiddenDim) + 1e-5f);
  for (int i = 0; i < kV2HiddenDim; ++i) {
    const float norm_x = (x_buf_[i] - mean) * inv_std * ln_w_[i] + ln_b_[i];
    x_buf_[i] = norm_x * sigmoidf(norm_x);
  }

  // 3. GRU 1 & GRU 2
  runGruLayerV2(
      x_buf_.data(),
      g1_wih_.data(),
      g1_whh_.data(),
      g1_bih_.data(),
      g1_bhh_.data(),
      h1_.data(),
      gx_buf_.data(),
      gh_buf_.data());

  runGruLayerV2(
      h1_.data(),
      g2_wih_.data(),
      g2_whh_.data(),
      g2_bih_.data(),
      g2_bhh_.data(),
      h2_.data(),
      gx_buf_.data(),
      gh_buf_.data());

  for (int i = 0; i < kV2HiddenDim; ++i) {
    h_skip_[i] = h2_[i] + h1_[i];
  }

  // 4. ERB mask gains (32 bands)
  for (int b = 0; b < kNumErbBands; ++b) {
    const float acc = fc_erb_b_[b] + dotProduct8(fc_erb_w_.data() + b * kV2HiddenDim, h_skip_.data(), kV2HiddenDim);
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
    gains_erb_[b] = g;
  }
  has_prev_gains_ = true;

  // 5. Deep filter complex weights (64 bins * (3+1) * 2 = 512)
  for (int i = 0; i < kDfOutDim; ++i) {
    df_out_[i] = fc_df_b_[i] + dotProduct8(fc_df_w_.data() + i * kV2HiddenDim, h_skip_.data(), kV2HiddenDim);
  }

  // Shift causal 3-frame spectral history before applying DF
  for (int k = 0; k < kDfBins; ++k) {
    e_hist_[2][k] = e_hist_[1][k];
    e_hist_[1][k] = e_hist_[0][k];
    e_hist_[0][k] = e_spec[k];
  }

  // 6. Apply causal complex DF + ERB gain on 0..63, and ERB gain on 64..128
  constexpr int kSplitE = kDfBins * kDfOrder * 2;  // 384
  for (int k = 0; k < kDfBins; ++k) {
    float ur = e_spec[k].real();
    float ui = e_spec[k].imag();

    for (int lag = 0; lag < kDfOrder; ++lag) {
      const int base = (k * kDfOrder + lag) * 2;
      const float wr = 1.5f * std::tanh(df_out_[base]);
      const float wi = 1.5f * std::tanh(df_out_[base + 1]);
      const float er = e_hist_[lag][k].real();
      const float ei = e_hist_[lag][k].imag();
      ur += wr * er - wi * ei;
      ui += wr * ei + wi * er;
    }

    const int y_base = kSplitE + k * 2;
    const float wyr = std::tanh(df_out_[y_base]);
    const float wyi = std::tanh(df_out_[y_base + 1]);
    const float yr = y_spec[k].real();
    const float yi = y_spec[k].imag();
    ur += wyr * yr - wyi * yi;
    ui += wyr * yi + wyi * yr;

    const float g_bin = dotProduct8(fb_inverse_.data() + k * kNumErbBands, gains_erb_.data(), kNumErbBands);
    out_spec[k] = std::complex<float>(g_bin * ur, g_bin * ui);
  }

  for (int k = kDfBins; k < kNumBins; ++k) {
    const float g_bin = dotProduct8(fb_inverse_.data() + k * kNumErbBands, gains_erb_.data(), kNumErbBands);
    out_spec[k] = std::complex<float>(g_bin * e_spec[k].real(), g_bin * e_spec[k].imag());
  }
}

}  // namespace cabin_ecnr
