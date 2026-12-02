#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "cabin_ecnr/config.hpp"
#include "cabin_ecnr/pbfdaf.hpp"
#include "cabin_ecnr/pbfdkf.hpp"
#include "wav_io.hpp"

int main(int argc, char** argv) {
  if (argc < 4) {
    std::cerr << "Usage: cabin_ecnr_pbfdaf <mic.wav> <farend.wav> <out.wav> [--algo pbfdkf|pbfdaf] [--partitions N] [--float32] [--echo-out <echo.wav>]\n";
    return 1;
  }

  const std::string mic_path = argv[1];
  const std::string farend_path = argv[2];
  const std::string out_path = argv[3];
  std::string algo = "pbfdkf";
  int partitions = cabin_ecnr::kNumPartitions;
  bool write_float32 = false;
  std::string echo_out_path;

  for (int i = 4; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--float32") {
      write_float32 = true;
    } else if (arg == "--algo" && i + 1 < argc) {
      algo = argv[++i];
      if (algo != "pbfdkf" && algo != "pbfdaf") {
        std::cerr << "Unknown --algo '" << algo << "' (expected pbfdkf or pbfdaf)\n";
        return 1;
      }
    } else if (arg == "--partitions" && i + 1 < argc) {
      partitions = std::stoi(argv[++i]);
      if (partitions < 1 || partitions > cabin_ecnr::kMaxPartitions) {
        std::cerr << "Invalid --partitions " << partitions << " (expected 1.." << cabin_ecnr::kMaxPartitions << ")\n";
        return 1;
      }
    } else if (arg == "--echo-out" && i + 1 < argc) {
      echo_out_path = argv[++i];
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      return 1;
    }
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

    const size_t hop = static_cast<size_t>(cabin_ecnr::kHopSize);
    const size_t n_padded = ((n_orig + hop - 1) / hop) * hop;

    std::vector<float> mic_pad(n_padded, 0.0f);
    std::vector<float> farend_pad(n_padded, 0.0f);
    std::copy_n(mic.samples.data(), n_orig, mic_pad.data());
    std::copy_n(farend.samples.data(), n_orig, farend_pad.data());

    std::vector<float> out_buf(n_padded, 0.0f);
    std::vector<float> echo_buf;
    if (!echo_out_path.empty()) {
      echo_buf.assign(n_padded, 0.0f);
    }

    const auto t0 = std::chrono::steady_clock::now();
    if (algo == "pbfdkf") {
      cabin_ecnr::PbfdkfConfig cfg;
      cfg.num_partitions = partitions;
      cabin_ecnr::TwoPathPBFDKF aec(cfg);
      for (size_t offset = 0; offset < n_padded; offset += hop) {
        float* echo_ptr = echo_buf.empty() ? nullptr : (echo_buf.data() + offset);
        aec.processBlock(mic_pad.data() + offset, farend_pad.data() + offset, out_buf.data() + offset, echo_ptr);
      }
    } else {
      cabin_ecnr::TwoPathPBFDAF aec;
      for (size_t offset = 0; offset < n_padded; offset += hop) {
        float* echo_ptr = echo_buf.empty() ? nullptr : (echo_buf.data() + offset);
        aec.processBlock(mic_pad.data() + offset, farend_pad.data() + offset, out_buf.data() + offset, echo_ptr);
      }
    }
    const auto t1 = std::chrono::steady_clock::now();

    const double proc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double audio_sec = static_cast<double>(n_orig) / static_cast<double>(cabin_ecnr::kSampleRate);
    const double rtf = (proc_ms / 1000.0) / audio_sec;

    out_buf.resize(n_orig);
    cabin_ecnr::wav_io::writeMonoWav(out_path, out_buf, cabin_ecnr::kSampleRate, write_float32);

    if (!echo_out_path.empty()) {
      echo_buf.resize(n_orig);
      cabin_ecnr::wav_io::writeMonoWav(echo_out_path, echo_buf, cabin_ecnr::kSampleRate, write_float32);
    }

    double mic_pow = 0.0;
    double out_pow = 0.0;
    for (size_t i = 0; i < n_orig; ++i) {
      mic_pow += static_cast<double>(mic.samples[i]) * static_cast<double>(mic.samples[i]);
      out_pow += static_cast<double>(out_buf[i]) * static_cast<double>(out_buf[i]);
    }
    const double erle_db = 10.0 * std::log10((mic_pow + 1e-12) / (out_pow + 1e-12));

    std::cout << std::fixed << std::setprecision(4)
              << "[" << algo << "] Processed " << audio_sec << " s in " << proc_ms << " ms"
              << " | RTF=" << rtf
              << " | Latency=8.0 ms (Stage1 block) / 16.0 ms (full pipeline)"
              << " | ERLE=" << std::setprecision(2) << erle_db << " dB\n";
  } catch (const std::exception& ex) {
    std::cerr << "Error: " << ex.what() << "\n";
    return 1;
  }

  return 0;
}
