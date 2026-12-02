#pragma once

namespace cabin_ecnr {

constexpr int kSampleRate = 16000;
constexpr int kHopSize = 128;        // 8.0 ms
constexpr int kFftSize = 256;        // 16.0 ms
constexpr int kNumBins = kFftSize / 2 + 1;  // 129
constexpr int kNumPartitions = 16;   // 16 * 8 ms = 128.0 ms echo tail (v1 default)
constexpr int kMaxPartitions = 32;   // up to 256.0 ms echo tail (v2)
constexpr float kPi = 3.14159265358979323846f;

}  // namespace cabin_ecnr
