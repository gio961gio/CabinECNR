#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/hybrid_pipeline.hpp"
#include "wav_io.hpp"

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "Usage: cabin_ecnr <mic.wav> <farend.wav> <out.wav> --weights <model.bin>"
              << " [--partitions N] [--float32] [--hp80] [--smooth <0..0.9>] [--stage1-out <s1.wav>] [--raw-stream]\n";
    return 1;
  }

  const std::string mic_path = argv[1];
  const std::string farend_path = argv[2];
  const std::string out_path = argv[3];
  std::string weights_path;
  std::string stage1_out_path;
  bool write_float32 = false;
  bool raw_stream = false;
  cabin_ecnr::HybridConfig cfg;

  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--weights" && i + 1 < argc) {
      weights_path = argv[++i];
    } else if (arg == "--stage1-out" && i + 1 < argc) {
      stage1_out_path = argv[++i];
    } else if (arg == "--partitions" && i + 1 < argc) {
      const int p = std::stoi(argv[++i]);
      if (p < 1 || p > cabin_ecnr::kMaxPartitions) {
        std::cerr << "Error: --partitions must be in 1.." << cabin_ecnr::kMaxPartitions << "\n";
        return 1;
      }
      cfg.stage1.num_partitions = p;
      cfg.force_partitions = true;
    } else if (arg == "--float32") {
      write_float32 = true;
    } else if (arg == "--hp80") {
      cfg.enable_hp80 = true;
    } else if (arg == "--smooth" && i + 1 < argc) {
      cfg.gain_release_smooth = std::max(0.0f, std::min(0.95f, std::stof(argv[++i])));
    } else if (arg == "--raw-stream") {
      raw_stream = true;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      return 1;
    }
  }

  if (weights_path.empty()) {
    std::cerr << "Error: --weights <erbgru.bin> is required.\n";
    return 1;
  }

  try {
    const auto mic = cabin_ecnr::wav_io::readMonoWav(mic_path);
    const auto farend = cabin_ecnr::wav_io::readMonoWav(farend_path);
    if (mic.sample_rate != cabin_ecnr::kSampleRate || farend.sample_rate != cabin_ecnr::kSampleRate) {
      std::cerr << "Error: expected 16000 Hz sample rate (got mic=" << mic.sample_rate
                << " Hz, farend=" << farend.sample_rate << " Hz).\n";
      return 1;
    }

    const size_t n_orig = std::min(mic.samples.size(), farend.samples.size());
    if (n_orig == 0) {
      std::cerr << "Error: empty audio input.\n";
      return 1;
    }

    auto pipe = std::make_unique<cabin_ecnr::HybridPipeline>();
    if (!pipe->init(weights_path, cfg)) {
      std::cerr << "Error: failed to load ERB-GRU weights from " << weights_path << "\n";
      return 1;
    }

    const size_t hop = static_cast<size_t>(cabin_ecnr::kHopSize);
    const size_t n_data_padded = ((n_orig + hop - 1) / hop) * hop;
    const size_t n_total = n_data_padded + hop;  // +1 flush block for causal STFT OLA

    std::vector<float> mic_pad(n_total, 0.0f);
    std::vector<float> far_pad(n_total, 0.0f);
    std::copy_n(mic.samples.data(), n_orig, mic_pad.data());
    std::copy_n(farend.samples.data(), n_orig, far_pad.data());

    std::vector<float> out_stream(n_total, 0.0f);
    std::vector<float> s1_stream;
    if (!stage1_out_path.empty()) {
      s1_stream.assign(n_total, 0.0f);
    }

    const auto t0 = std::chrono::steady_clock::now();
    for (size_t off = 0; off < n_total; off += hop) {
      float* s1_ptr = s1_stream.empty() ? nullptr : (s1_stream.data() + off);
      pipe->processBlock(mic_pad.data() + off, far_pad.data() + off, out_stream.data() + off, s1_ptr);
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double proc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double audio_sec = static_cast<double>(n_total) / static_cast<double>(cabin_ecnr::kSampleRate);
    const double rtf = (proc_ms / 1000.0) / audio_sec;

    std::vector<float> final_out(n_orig, 0.0f);
    const size_t start_idx = raw_stream ? 0 : hop;
    std::copy_n(out_stream.data() + start_idx, n_orig, final_out.data());
    cabin_ecnr::wav_io::writeMonoWav(out_path, final_out, cabin_ecnr::kSampleRate, write_float32);

    if (!stage1_out_path.empty()) {
      std::vector<float> s1_out(s1_stream.begin(), s1_stream.begin() + static_cast<std::ptrdiff_t>(n_orig));
      cabin_ecnr::wav_io::writeMonoWav(stage1_out_path, s1_out, cabin_ecnr::kSampleRate, write_float32);
    }

    double mic_pow = 0.0;
    double out_pow = 0.0;
    for (size_t i = 0; i < n_orig; ++i) {
      mic_pow += static_cast<double>(mic.samples[i]) * static_cast<double>(mic.samples[i]);
      out_pow += static_cast<double>(final_out[i]) * static_cast<double>(final_out[i]);
    }
    const double erle_db = 10.0 * std::log10((mic_pow + 1e-12) / (out_pow + 1e-12));
    const double ram_kb = static_cast<double>(pipe->activeRamBytes()) / 1024.0;
    const double weights_kb = static_cast<double>(pipe->weightBytes()) / 1024.0;

    std::cout << std::fixed << std::setprecision(4)
              << "[hybrid-v" << pipe->modelVersion() << "] Processed " << audio_sec << " s in " << proc_ms << " ms"
              << " | P=" << pipe->config().stage1.num_partitions
              << " | RTF=" << rtf
              << " | Latency=16.0 ms"
              << " | RAM=" << std::setprecision(1) << ram_kb << " KB"
              << " | Weights=" << weights_kb << " KB"
              << " | ERLE=" << std::setprecision(2) << erle_db << " dB\n";
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
