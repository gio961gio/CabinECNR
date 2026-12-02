#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <new>
#include <random>
#include <vector>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/hybrid_pipeline.hpp"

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

using cabin_ecnr::kHopSize;
using cabin_ecnr::kSampleRate;

double meanSquare(const float* x, size_t n) {
  double acc = 0.0;
  for (size_t i = 0; i < n; ++i) {
    acc += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  return acc / static_cast<double>(n);
}

std::vector<float> makeCabinRir(int len, int delay, float tau) {
  std::vector<float> h(len, 0.0f);
  std::mt19937 rng(7);
  std::normal_distribution<float> norm(0.0f, 1.0f);
  double energy = 0.0;
  for (int n = delay; n < len; ++n) {
    h[n] = norm(rng) * std::exp(-static_cast<float>(n - delay) / tau);
    energy += static_cast<double>(h[n]) * static_cast<double>(h[n]);
  }
  const float scale = static_cast<float>(0.65 / std::sqrt(energy + 1e-12));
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

bool testHybridLoadZeroAllocAndRtf(const std::string& weights_path, double max_rtf) {
  auto pipe = std::make_unique<cabin_ecnr::HybridPipeline>();
  if (!pipe->init(weights_path)) {
    std::cerr << "Failed to load weights from: " << weights_path << "\n";
    return false;
  }

  constexpr int n_seconds = 10;
  constexpr int n_samples = n_seconds * kSampleRate;
  std::mt19937 rng(42);
  std::normal_distribution<float> norm(0.0f, 0.22f);

  std::vector<float> farend(n_samples, 0.0f);
  float prev = 0.0f;
  for (int i = 0; i < n_samples; ++i) {
    prev = 0.78f * prev + norm(rng) * 0.55f;
    farend[i] = std::max(-0.92f, std::min(0.92f, prev));
  }

  std::vector<float> far_nl(n_samples, 0.0f);
  for (int i = 0; i < n_samples; ++i) {
    far_nl[i] = std::tanh(3.0f * farend[i]) / 3.0f;
  }

  const auto rir = makeCabinRir(900, 160, 150.0f);
  const auto mic = convolveCausal(far_nl, rir);
  std::vector<float> out(n_samples, 0.0f);

  resetAllocTracker(true);
  const auto t0 = std::chrono::steady_clock::now();
  for (int off = 0; off < n_samples; off += kHopSize) {
    pipe->processBlock(mic.data() + off, farend.data() + off, out.data() + off);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const size_t alloc_count = g_alloc_count.load(std::memory_order_relaxed);
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  const double proc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const double rtf = (proc_ms / 1000.0) / static_cast<double>(n_seconds);
  const double ram_kb = static_cast<double>(pipe->activeRamBytes()) / 1024.0;
  const double weights_kb = static_cast<double>(pipe->weightBytes()) / 1024.0;

  // Evaluate ERLE on second half after initial adaptation + STFT shift
  const size_t eval_start = 5 * kSampleRate;
  const size_t eval_len = 4 * kSampleRate;
  const double mic_ms = meanSquare(mic.data() + eval_start, eval_len);
  const double out_ms = meanSquare(out.data() + eval_start + kHopSize, eval_len);
  const double erle_db = 10.0 * std::log10((mic_ms + 1e-12) / (out_ms + 1e-12));

  std::cout << "[test_hybrid_v" << pipe->modelVersion() << "_end2end] P=" << pipe->config().stage1.num_partitions
            << " ERLE=" << erle_db << " dB"
            << " proc_ms=" << proc_ms << " (10s)"
            << " RTF=" << rtf
            << " RAM_KB=" << ram_kb
            << " weights_KB=" << weights_kb
            << " alloc_count=" << alloc_count
            << " alloc_bytes=" << alloc_bytes << "\n";

  return alloc_count == 0 && alloc_bytes == 0 && rtf < max_rtf && erle_db > 25.0;
}

bool testHybridHp80AndSmoothZeroAlloc(const std::string& weights_path) {
  auto pipe = std::make_unique<cabin_ecnr::HybridPipeline>();
  cabin_ecnr::HybridConfig cfg;
  cfg.enable_hp80 = true;
  cfg.gain_release_smooth = 0.55f;
  if (!pipe->init(weights_path, cfg)) {
    return false;
  }

  constexpr int n_samples = 4 * kSampleRate;
  std::mt19937 rng(123);
  std::normal_distribution<float> norm(0.0f, 0.15f);
  std::vector<float> mic(n_samples, 0.0f);
  std::vector<float> farend(n_samples, 0.0f);
  std::vector<float> out(n_samples, 0.0f);
  for (int i = 0; i < n_samples; ++i) {
    mic[i] = norm(rng);
    farend[i] = norm(rng);
  }

  resetAllocTracker(true);
  for (int off = 0; off < n_samples; off += kHopSize) {
    pipe->processBlock(mic.data() + off, farend.data() + off, out.data() + off);
  }
  const size_t alloc_bytes = g_alloc_bytes.load(std::memory_order_relaxed);
  resetAllocTracker(false);

  bool finite_ok = true;
  for (float v : out) {
    if (!std::isfinite(v)) {
      finite_ok = false;
      break;
    }
  }

  std::cout << "[test_hybrid_hp80_smooth] finite=" << finite_ok
            << " alloc_bytes=" << alloc_bytes << "\n";
  return alloc_bytes == 0 && finite_ok;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string weights_path = (argc >= 2) ? argv[1] : "weights/cabin_ecnr_erbgru.bin";

  bool ok = true;
  ok &= testHybridLoadZeroAllocAndRtf(weights_path, 0.05);
  ok &= testHybridHp80AndSmoothZeroAlloc(weights_path);

  const std::filesystem::path v2_path =
      std::filesystem::path(weights_path).parent_path() / "cabin_ecnr_v2_df.bin";
  if (std::filesystem::exists(v2_path)) {
    ok &= testHybridLoadZeroAllocAndRtf(v2_path.string(), 0.08);
    ok &= testHybridHp80AndSmoothZeroAlloc(v2_path.string());
  }

  if (!ok) {
    std::cerr << "FAILED: one or more C++ hybrid tests failed.\n";
    return 1;
  }
  std::cout << "ALL C++ HYBRID TESTS PASSED.\n";
  return 0;
}
