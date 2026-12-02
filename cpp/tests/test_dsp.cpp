#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <iostream>
#include <new>
#include <random>
#include <vector>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/fft256.hpp"
#include "cabin_ecnr/pbfdaf.hpp"
#include "cabin_ecnr/pbfdkf.hpp"
#include "cabin_ecnr/stft.hpp"

namespace {

std::atomic<bool> g_track_alloc{false};
std::atomic<size_t> g_alloc_count{0};
std::atomic<size_t> g_alloc_bytes{0};

void resetAllocTracker(bool enable) {
  g_alloc_count.store(0, std::memory_order_relaxed);
  g_alloc_bytes.store(0, std::memory_order_relaxed);
  g_track_alloc.store(enable, std::memory_order_release);
}

void* trackedAlloc(std::size_t size) {
  if (g_track_alloc.load(std::memory_order_acquire)) {
    g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    g_alloc_bytes.fetch_add(size, std::memory_order_relaxed);
  }
  const std::size_t alloc_size = size == 0 ? 1 : size;
  void* ptr = std::malloc(alloc_size);
  if (!ptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void trackedFree(void* ptr) noexcept {
  std::free(ptr);
}

}  // namespace

void* operator new(std::size_t size) { return trackedAlloc(size); }
void* operator new[](std::size_t size) { return trackedAlloc(size); }
void operator delete(void* ptr) noexcept { trackedFree(ptr); }
void operator delete[](void* ptr) noexcept { trackedFree(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { trackedFree(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { trackedFree(ptr); }

namespace {

using cabin_ecnr::kFftSize;
using cabin_ecnr::kHopSize;
using cabin_ecnr::kNumBins;
using cabin_ecnr::kPi;
using cabin_ecnr::kSampleRate;

double meanSquare(const float* x, size_t n) {
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    acc += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  return acc / static_cast<double>(n);
}

bool testFftRoundtripAndDft() {
  cabin_ecnr::RealFFT256 fft;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

  std::array<float, kFftSize> x{};
  for (float& v : x) {
    v = dist(rng);
  }

  std::array<std::complex<float>, kNumBins> spec{};
  std::array<float, kFftSize> x_rec{};

  resetAllocTracker(true);
  fft.rfft(x.data(), spec.data());
  fft.irfft(spec.data(), x_rec.data());
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  // Reference O(N^2) DFT in double precision.
  float max_dft_err = 0.0f;
  for (int k = 0; k < kNumBins; ++k) {
    std::complex<double> ref(0.0, 0.0);
    for (int n = 0; n < kFftSize; ++n) {
      const double ang = -2.0 * static_cast<double>(kPi) * k * n / kFftSize;
      ref += static_cast<double>(x[n]) * std::complex<double>(std::cos(ang), std::sin(ang));
    }
    const float err = std::abs(spec[k] - std::complex<float>(static_cast<float>(ref.real()),
                                                             static_cast<float>(ref.imag())));
    max_dft_err = std::max(max_dft_err, err);
  }

  float max_rt_err = 0.0f;
  for (int i = 0; i < kFftSize; ++i) {
    max_rt_err = std::max(max_rt_err, std::abs(x[i] - x_rec[i]));
  }

  std::cout << "[test_fft] max_dft_err=" << max_dft_err
            << " max_roundtrip_err=" << max_rt_err
            << " alloc_bytes=" << alloc_bytes << "\n";
  return alloc_bytes == 0 && max_dft_err < 1e-3f && max_rt_err < 1e-5f;
}

bool testStftPerfectReconstructionAndLatency() {
  cabin_ecnr::STFT256 stft;
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

  constexpr int n_blocks = 20;
  constexpr int total_len = n_blocks * kHopSize;
  std::vector<float> sig(total_len, 0.0f);
  for (int i = 0; i < total_len - kHopSize; ++i) {
    sig[i] = dist(rng);
  }

  std::vector<float> out(total_len, 0.0f);
  std::array<std::complex<float>, kNumBins> spec{};

  resetAllocTracker(true);
  for (int b = 0; b < n_blocks; ++b) {
    stft.analyze(sig.data() + b * kHopSize, spec.data());
    stft.synthesize(spec.data(), out.data() + b * kHopSize);
  }
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  // STFT internal OLA latency is 128 samples (1 block). Combined with 128-sample framing = 16.0 ms.
  float max_err = 0.0f;
  for (int i = kHopSize; i < total_len; ++i) {
    max_err = std::max(max_err, std::abs(out[i] - sig[i - kHopSize]));
  }

  // Unit impulse test at sample 0 -> must peak at sample 128.
  stft.reset();
  std::array<float, kHopSize> imp_in{};
  std::array<float, kHopSize> imp_out{};
  imp_in[0] = 1.0f;
  stft.analyze(imp_in.data(), spec.data());
  stft.synthesize(spec.data(), imp_out.data());
  float early_max = 0.0f;
  for (float v : imp_out) {
    early_max = std::max(early_max, std::abs(v));
  }
  imp_in[0] = 0.0f;
  stft.analyze(imp_in.data(), spec.data());
  stft.synthesize(spec.data(), imp_out.data());
  const float peak_val = imp_out[0];

  std::cout << "[test_stft] max_recon_err=" << max_err
            << " impulse_delay_peak=" << peak_val
            << " early_max=" << early_max
            << " alloc_bytes=" << alloc_bytes << "\n";
  return alloc_bytes == 0 && max_err < 1e-5f && early_max < 1e-6f && std::abs(peak_val - 1.0f) < 1e-5f;
}

std::vector<float> makeTestRir(int len, int delay_samples, float tau_samples) {
  std::vector<float> h(len, 0.0f);
  std::mt19937 rng(7);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  double energy = 0.0;
  for (int n = delay_samples; n < len; ++n) {
    const float env = std::exp(-static_cast<float>(n - delay_samples) / tau_samples);
    h[n] = norm(rng) * env;
    energy += static_cast<double>(h[n]) * static_cast<double>(h[n]);
  }
  const float scale = static_cast<float>(0.6 / std::sqrt(energy + 1e-12));
  for (float& v : h) {
    v *= scale;
  }
  return h;
}

std::vector<float> convolveCausal(const std::vector<float>& x, const std::vector<float>& h) {
  std::vector<float> y(x.size(), 0.0f);
  for (size_t n = 0; n < x.size(); ++n) {
    double acc = 0.0;
    const size_t max_k = std::min(n + 1, h.size());
    for (size_t k = 0; k < max_k; ++k) {
      acc += static_cast<double>(h[k]) * static_cast<double>(x[n - k]);
    }
    y[n] = static_cast<float>(acc);
  }
  return y;
}

bool testPbfdafZeroAllocAndConvergence() {
  constexpr int n_seconds = 4;
  constexpr int n_samples = n_seconds * kSampleRate;
  std::mt19937 rng(99);
  std::normal_distribution<float> norm(0.0f, 0.25f);

  // Colored AR(1) far-end excitation (more speech-like spectrum than white noise).
  std::vector<float> farend(n_samples, 0.0f);
  float prev = 0.0f;
  for (int i = 0; i < n_samples; ++i) {
    prev = 0.75f * prev + norm(rng) * 0.6f;
    farend[i] = std::max(-0.95f, std::min(0.95f, prev));
  }

  // 12 ms acoustic delay + ~40 ms exponential decay RIR.
  const auto rir = makeTestRir(900, 192, 160.0f);
  const auto mic = convolveCausal(farend, rir);
  std::vector<float> out(n_samples, 0.0f);

  cabin_ecnr::TwoPathPBFDAF aec;

  resetAllocTracker(true);
  const auto t0 = std::chrono::steady_clock::now();
  for (int off = 0; off < n_samples; off += kHopSize) {
    aec.processBlock(mic.data() + off, farend.data() + off, out.data() + off);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const size_t alloc_count = g_alloc_count.load(std::memory_order_relaxed);
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  const double proc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double rtf = (proc_ms / 1000.0) / static_cast<double>(n_seconds);

  // Steady-state ERLE on the second half (2.0s .. 4.0s).
  const size_t half = n_samples / 2;
  const double mic_ms = meanSquare(mic.data() + half, half);
  const double out_ms = meanSquare(out.data() + half, half);
  const double erle_ss_db = 10.0 * std::log10((mic_ms + 1e-12) / (out_ms + 1e-12));

  std::cout << "[test_pbfdaf_conv] steady_ERLE=" << erle_ss_db << " dB"
            << " proc_ms=" << proc_ms << " RTF=" << rtf
            << " alloc_count=" << alloc_count
            << " alloc_bytes=" << alloc_bytes << "\n";

  return alloc_count == 0 && alloc_bytes == 0 && erle_ss_db > 20.0 && rtf < 0.05;
}

bool testPbfdafDoubleTalkStability() {
  constexpr int n_samples = 4 * kSampleRate;
  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 0.2f);

  std::vector<float> farend(n_samples, 0.0f);
  float prev = 0.0f;
  for (int i = 0; i < n_samples; ++i) {
    prev = 0.7f * prev + norm(rng) * 0.65f;
    farend[i] = std::max(-0.9f, std::min(0.9f, prev));
  }

  const auto rir = makeTestRir(800, 160, 140.0f);
  const auto echo = convolveCausal(farend, rir);

  // Near-end speech-like burst during t = [2.0s, 4.0s].
  std::vector<float> nearend(n_samples, 0.0f);
  for (int i = 2 * kSampleRate; i < n_samples; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
    nearend[i] = 0.25f * std::sin(2.0f * kPi * 320.0f * t) + 0.12f * std::sin(2.0f * kPi * 710.0f * t);
  }

  std::vector<float> mic(n_samples, 0.0f);
  for (int i = 0; i < n_samples; ++i) {
    mic[i] = echo[i] + nearend[i];
  }

  std::vector<float> out(n_samples, 0.0f);
  cabin_ecnr::TwoPathPBFDAF aec;

  resetAllocTracker(true);
  for (int off = 0; off < n_samples; off += kHopSize) {
    aec.processBlock(mic.data() + off, farend.data() + off, out.data() + off);
  }
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  // Measure near-end SNR improvement during double-talk (second half).
  const size_t half = n_samples / 2;
  std::vector<float> err_in(half), err_out(half);
  for (size_t i = 0; i < half; ++i) {
    err_in[i] = mic[half + i] - nearend[half + i];
    err_out[i] = out[half + i] - nearend[half + i];
  }
  const double ne_pow = meanSquare(nearend.data() + half, half);
  const double in_snr = 10.0 * std::log10((ne_pow + 1e-12) / (meanSquare(err_in.data(), half) + 1e-12));
  const double out_snr = 10.0 * std::log10((ne_pow + 1e-12) / (meanSquare(err_out.data(), half) + 1e-12));

  std::cout << "[test_pbfdaf_dt] in_SNR=" << in_snr << " dB"
            << " out_SNR=" << out_snr << " dB"
            << " delta=" << (out_snr - in_snr) << " dB"
            << " alloc_bytes=" << alloc_bytes << "\n";

  return alloc_bytes == 0 && (out_snr - in_snr) > 12.0;
}

bool testPbfdkfZeroAllocAndConvergence() {
  constexpr int n_seconds = 4;
  constexpr int n_samples = n_seconds * kSampleRate;
  std::mt19937 rng(99);
  std::normal_distribution<float> norm(0.0f, 0.25f);

  std::vector<float> farend(n_samples, 0.0f);
  float prev = 0.0f;
  for (int i = 0; i < n_samples; ++i) {
    prev = 0.75f * prev + norm(rng) * 0.6f;
    farend[i] = std::max(-0.95f, std::min(0.95f, prev));
  }

  const auto rir = makeTestRir(900, 192, 160.0f);
  const auto mic = convolveCausal(farend, rir);
  std::vector<float> out(n_samples, 0.0f);

  cabin_ecnr::TwoPathPBFDKF aec;

  resetAllocTracker(true);
  const auto t0 = std::chrono::steady_clock::now();
  for (int off = 0; off < n_samples; off += kHopSize) {
    aec.processBlock(mic.data() + off, farend.data() + off, out.data() + off);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const size_t alloc_count = g_alloc_count.load(std::memory_order_relaxed);
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  const double proc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double rtf = (proc_ms / 1000.0) / static_cast<double>(n_seconds);

  const size_t half = n_samples / 2;
  const double mic_ms = meanSquare(mic.data() + half, half);
  const double out_ms = meanSquare(out.data() + half, half);
  const double erle_ss_db = 10.0 * std::log10((mic_ms + 1e-12) / (out_ms + 1e-12));

  std::cout << "[test_pbfdkf_conv] steady_ERLE=" << erle_ss_db << " dB"
            << " proc_ms=" << proc_ms << " RTF=" << rtf
            << " alloc_count=" << alloc_count
            << " alloc_bytes=" << alloc_bytes << "\n";

  return alloc_count == 0 && alloc_bytes == 0 && erle_ss_db > 35.0 && rtf < 0.05;
}

bool testPbfdkfDoubleTalkStability() {
  constexpr int n_samples = 4 * kSampleRate;
  std::mt19937 rng(2026);
  std::normal_distribution<float> norm(0.0f, 0.2f);

  std::vector<float> farend(n_samples, 0.0f);
  float prev = 0.0f;
  for (int i = 0; i < n_samples; ++i) {
    prev = 0.7f * prev + norm(rng) * 0.65f;
    farend[i] = std::max(-0.9f, std::min(0.9f, prev));
  }

  const auto rir = makeTestRir(800, 160, 140.0f);
  const auto echo = convolveCausal(farend, rir);

  std::vector<float> nearend(n_samples, 0.0f);
  for (int i = 2 * kSampleRate; i < n_samples; ++i) {
    const float t = static_cast<float>(i) / static_cast<float>(kSampleRate);
    nearend[i] = 0.25f * std::sin(2.0f * kPi * 320.0f * t) + 0.12f * std::sin(2.0f * kPi * 710.0f * t);
  }

  std::vector<float> mic(n_samples, 0.0f);
  for (int i = 0; i < n_samples; ++i) {
    mic[i] = echo[i] + nearend[i];
  }

  std::vector<float> out(n_samples, 0.0f);
  cabin_ecnr::TwoPathPBFDKF aec;

  resetAllocTracker(true);
  for (int off = 0; off < n_samples; off += kHopSize) {
    aec.processBlock(mic.data() + off, farend.data() + off, out.data() + off);
  }
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  const size_t half = n_samples / 2;
  std::vector<float> err_in(half), err_out(half);
  for (size_t i = 0; i < half; ++i) {
    err_in[i] = mic[half + i] - nearend[half + i];
    err_out[i] = out[half + i] - nearend[half + i];
  }
  const double ne_pow = meanSquare(nearend.data() + half, half);
  const double in_snr = 10.0 * std::log10((ne_pow + 1e-12) / (meanSquare(err_in.data(), half) + 1e-12));
  const double out_snr = 10.0 * std::log10((ne_pow + 1e-12) / (meanSquare(err_out.data(), half) + 1e-12));

  std::cout << "[test_pbfdkf_dt] in_SNR=" << in_snr << " dB"
            << " out_SNR=" << out_snr << " dB"
            << " delta=" << (out_snr - in_snr) << " dB"
            << " alloc_bytes=" << alloc_bytes << "\n";

  return alloc_bytes == 0 && (out_snr - in_snr) > 20.0;
}

bool testPbfdkfEchoPathChange() {
  constexpr int n_samples = 4 * kSampleRate;
  std::mt19937 rng(314);
  std::normal_distribution<float> norm(0.0f, 0.25f);

  std::vector<float> farend(n_samples, 0.0f);
  float prev = 0.0f;
  for (int i = 0; i < n_samples; ++i) {
    prev = 0.75f * prev + norm(rng) * 0.6f;
    farend[i] = std::max(-0.95f, std::min(0.95f, prev));
  }

  const auto rir_a = makeTestRir(800, 128, 140.0f);
  const auto rir_b = makeTestRir(900, 256, 160.0f);
  const auto echo_a = convolveCausal(farend, rir_a);
  const auto echo_b = convolveCausal(farend, rir_b);

  std::vector<float> mic(n_samples, 0.0f);
  const int switch_idx = 2 * kSampleRate;
  for (int i = 0; i < switch_idx; ++i) {
    mic[i] = echo_a[i];
  }
  for (int i = switch_idx; i < n_samples; ++i) {
    mic[i] = echo_b[i];
  }

  std::vector<float> out(n_samples, 0.0f);
  cabin_ecnr::TwoPathPBFDKF aec;

  resetAllocTracker(true);
  for (int off = 0; off < n_samples; off += kHopSize) {
    aec.processBlock(mic.data() + off, farend.data() + off, out.data() + off);
  }
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  const int eval_start = 3 * kSampleRate;
  const size_t eval_len = kSampleRate;
  const double mic_ms = meanSquare(mic.data() + eval_start, eval_len);
  const double out_ms = meanSquare(out.data() + eval_start, eval_len);
  const double erle_post_db = 10.0 * std::log10((mic_ms + 1e-12) / (out_ms + 1e-12));

  std::cout << "[test_pbfdkf_epc] post_switch_ERLE=" << erle_post_db << " dB"
            << " alloc_bytes=" << alloc_bytes << "\n";

  return alloc_bytes == 0 && erle_post_db > 15.0;
}

}  // namespace

int main() {
  bool ok = true;
  ok &= testFftRoundtripAndDft();
  ok &= testStftPerfectReconstructionAndLatency();
  ok &= testPbfdafZeroAllocAndConvergence();
  ok &= testPbfdafDoubleTalkStability();
  ok &= testPbfdkfZeroAllocAndConvergence();
  ok &= testPbfdkfDoubleTalkStability();
  ok &= testPbfdkfEchoPathChange();

  if (!ok) {
    std::cerr << "FAILED: one or more C++ DSP tests failed.\n";
    return 1;
  }
  std::cout << "ALL C++ DSP TESTS PASSED.\n";
  return 0;
}
