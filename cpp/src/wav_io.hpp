#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace cabin_ecnr::wav_io {

struct WavData {
  int sample_rate = 0;
  std::vector<float> samples;
};

inline WavData readMonoWav(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open WAV file for reading: " + path);
  }

  char riff_header[12];
  in.read(riff_header, 12);
  if (!in || std::memcmp(riff_header, "RIFF", 4) != 0 || std::memcmp(riff_header + 8, "WAVE", 4) != 0) {
    throw std::runtime_error("Invalid RIFF/WAVE header in: " + path);
  }

  bool has_fmt = false;
  bool has_data = false;
  uint16_t audio_format = 0;
  uint16_t num_channels = 0;
  uint32_t sample_rate = 0;
  uint16_t bits_per_sample = 0;
  std::vector<uint8_t> raw_data;

  while (in) {
    char chunk_id[4];
    uint32_t chunk_size = 0;
    in.read(chunk_id, 4);
    if (!in) {
      break;
    }
    in.read(reinterpret_cast<char*>(&chunk_size), 4);
    if (!in) {
      throw std::runtime_error("Truncated chunk header in: " + path);
    }

    if (std::memcmp(chunk_id, "fmt ", 4) == 0) {
      if (chunk_size < 16) {
        throw std::runtime_error("Invalid fmt chunk size in: " + path);
      }
      std::vector<uint8_t> fmt(chunk_size);
      in.read(reinterpret_cast<char*>(fmt.data()), chunk_size);
      if (!in) {
        throw std::runtime_error("Truncated fmt chunk in: " + path);
      }
      std::memcpy(&audio_format, fmt.data() + 0, 2);
      std::memcpy(&num_channels, fmt.data() + 2, 2);
      std::memcpy(&sample_rate, fmt.data() + 4, 4);
      std::memcpy(&bits_per_sample, fmt.data() + 14, 2);
      has_fmt = true;
    } else if (std::memcmp(chunk_id, "data", 4) == 0) {
      raw_data.resize(chunk_size);
      if (chunk_size > 0) {
        in.read(reinterpret_cast<char*>(raw_data.data()), chunk_size);
        if (!in) {
          throw std::runtime_error("Truncated data chunk in: " + path);
        }
      }
      has_data = true;
    } else {
      in.seekg(static_cast<std::streamoff>(chunk_size), std::ios::cur);
      if (!in) {
        throw std::runtime_error("Failed skipping chunk in: " + path);
      }
    }

    // RIFF chunks are word-aligned (padded with 1 byte if odd size).
    if (chunk_size & 1U) {
      in.seekg(1, std::ios::cur);
    }
  }

  if (!has_fmt || !has_data) {
    throw std::runtime_error("Missing fmt or data chunk in: " + path);
  }
  if (num_channels != 1) {
    throw std::runtime_error("Only mono WAV files are supported: " + path);
  }

  WavData out;
  out.sample_rate = static_cast<int>(sample_rate);

  if (audio_format == 1 && bits_per_sample == 16) {
    const size_t n_samples = raw_data.size() / 2;
    out.samples.resize(n_samples);
    for (size_t i = 0; i < n_samples; ++i) {
      int16_t s = 0;
      std::memcpy(&s, raw_data.data() + i * 2, 2);
      out.samples[i] = static_cast<float>(s) / 32768.0f;
    }
  } else if (audio_format == 3 && bits_per_sample == 32) {
    const size_t n_samples = raw_data.size() / 4;
    out.samples.resize(n_samples);
    std::memcpy(out.samples.data(), raw_data.data(), n_samples * 4);
  } else {
    throw std::runtime_error("Unsupported WAV format (expected PCM_16 or IEEE_FLOAT 32): " + path);
  }

  return out;
}

inline void writeMonoWav(const std::string& path, const std::vector<float>& samples, int sample_rate, bool float32) {
  std::ofstream out(path, std::ios::binary);
  if (!out) {
    throw std::runtime_error("Failed to open WAV file for writing: " + path);
  }

  const uint16_t audio_format = float32 ? 3 : 1;
  const uint16_t num_channels = 1;
  const uint16_t bits_per_sample = float32 ? 32 : 16;
  const uint16_t block_align = bits_per_sample / 8;
  const uint32_t sr = static_cast<uint32_t>(sample_rate);
  const uint32_t byte_rate = sr * block_align;
  const uint32_t data_bytes = static_cast<uint32_t>(samples.size() * block_align);
  const uint32_t riff_size = 36u + data_bytes;
  const uint32_t fmt_size = 16u;

  out.write("RIFF", 4);
  out.write(reinterpret_cast<const char*>(&riff_size), 4);
  out.write("WAVE", 4);
  out.write("fmt ", 4);
  out.write(reinterpret_cast<const char*>(&fmt_size), 4);
  out.write(reinterpret_cast<const char*>(&audio_format), 2);
  out.write(reinterpret_cast<const char*>(&num_channels), 2);
  out.write(reinterpret_cast<const char*>(&sr), 4);
  out.write(reinterpret_cast<const char*>(&byte_rate), 4);
  out.write(reinterpret_cast<const char*>(&block_align), 2);
  out.write(reinterpret_cast<const char*>(&bits_per_sample), 2);
  out.write("data", 4);
  out.write(reinterpret_cast<const char*>(&data_bytes), 4);

  if (float32) {
    out.write(reinterpret_cast<const char*>(samples.data()), data_bytes);
  } else {
    std::vector<int16_t> pcm(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
      const float clamped = std::max(-1.0f, std::min(1.0f, samples[i]));
      long v = static_cast<long>(std::lrint(clamped * 32767.0f));
      v = std::max(-32768L, std::min(32767L, v));
      pcm[i] = static_cast<int16_t>(v);
    }
    out.write(reinterpret_cast<const char*>(pcm.data()), data_bytes);
  }

  if (!out) {
    throw std::runtime_error("Failed writing WAV data to: " + path);
  }
}

}  // namespace cabin_ecnr::wav_io
