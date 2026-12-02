# CabinECNR — Real-Time Causal Hybrid ECNR in Pure C++17

Real-time, strictly causal **Echo Cancellation & Noise Reduction (ECNR)** engine for automotive hands-free telephony and in-cabin voice assistants. **CabinECNR** combines a **Two-Path Frequency-Domain Adaptive Kalman Filter (`PBFDKF`)** linear Stage 1 with a compact causal neural post-filter (`ERB-GRU` v1 or `DeepFilter-ECNR` v2) running in pure **C++17** with **zero dynamic heap allocations** inside `processBlock()` and **`16.0 ms` algorithmic latency** (`0` lookahead).

An interactive synchronized A/B/C/D listening demo and 4-panel spectrogram explorer is live at **[gio961gio.github.io/CabinECNR](https://gio961gio.github.io/CabinECNR/)** (source in [`docs/index.html`](docs/index.html)).

---

## Architecture & Real-Time Budgets

```text
mic(n) + farend(n)  [128 samples / 8.0 ms hop @ 16 kHz]
   └──► [Optional 80 Hz Butterworth Biquad HPF (--hp80)]
           └──► [Stage 1: Two-Path PBFDKF (Kalman + 0.85 Pre-Whitening + EPC Recovery)]
                   ├──► out_stage1 (e) + echo estimate (y_hat)
                   └──► [Stage 2: Causal Neural Post-Filter (256-pt STFT, 50% sqrt-Hann OLA)]
                           ├── v1: ERB-GRU (32 ERB bands, 2xGRU-128, -35 dB floor)
                           └── v2: DeepFilter-ECNR (32 ERB + 64-bin Re/Im coherence + 3-tap DF, 2xGRU-160)
                                   └──► clean_out(n)  [16.0 ms total algorithmic latency, 0 lookahead]
```

| Profile | Stage 1 Linear Tail | Stage 2 Architecture | Weights (`.bin`) | Active RAM | C++ Single-Core RTF | Callback Heap Alloc | Python &harr; C++ Parity |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **v1 (`ERB-GRU`)** | `P=16` (`128 ms`) | `96 -> 2xGRU(128) -> 32 ERB` (`214,944` params) | `871.9 KB` | `1037.9 KB` | **`0.0176`** (`57x` real-time) | **`0 bytes`** | `< 3.0e-6` |
| **v2 (`DeepFilter-ECNR`)** | `P=32` (`256 ms`) | `224 -> 2xGRU(160) -> ERB + 64-bin 3-tap DF` (`433,024` params) | `1723.8 KB` | `1895.5 KB` | **`0.0406`** (`25x` real-time) | **`0 bytes`** | `< 1.0e-4` |

`cabin_ecnr.exe` inspects the `CECN` binary header automatically and switches cleanly between v1 and v2 pipelines (`--partitions N` optionally overrides the linear tail up to `32` partitions / `256 ms`).

---

## Repository Structure

```text
CabinECNR/
├── cpp/
│   ├── include/cabin_ecnr/   # config.hpp, fft256.hpp, stft.hpp, pbfdaf.hpp, pbfdkf.hpp, biquad.hpp, erb_gru.hpp, deep_filter.hpp, hybrid_pipeline.hpp
│   ├── src/                  # pbfdaf.cpp, pbfdkf.cpp, erb_gru.cpp, deep_filter.cpp, hybrid_pipeline.cpp, CLIs, wav_io.hpp
│   ├── tests/                # test_dsp.cpp (7 DSP tests, 0-alloc check), test_hybrid.cpp (v1 & v2 0-alloc + RTF checks)
│   ├── CMakeLists.txt
│   └── Makefile
├── python/
│   ├── dsp/                  # Float32/complex64 reference mirrors (STFT256, PBFDAF, PBFDKF) + SNR/ERLE metrics
│   ├── model/                # ERB filterbanks, ErbGruPostFilter (v1), DeepFilterEcnr (v2), EcnrLoss, binary exporters & trainers
│   ├── data/                 # Automotive/room mix generator (profile v1/v2) + parallel C++ Stage 1 shard builder
│   ├── eval/                 # H2H + H2M metrics (ERLE, SI-SDR, STOI, WB-PESQ, DNSMOS P.835, Whisper WER) + benchmark runner
│   ├── scripts/              # generate_week1_samples.py, record_real_aec.py (WASAPI Cold/Warm), build_demo_assets.py
│   ├── notebooks/            # Colab GPU training notebooks for v1 & v2
│   └── tests/                # 30-test suite (Stage 1 parity, v1 & v2 causality/streaming/export, end-to-end parity)
├── weights/                  # Tracked .bin deployment weights (v1 ERB-GRU & v2 DeepFilter-ECNR)
├── samples/week1_pbfdaf/     # Controlled listening scenarios + reference inputs for automated parity tests
└── docs/                     # Static GitHub Pages A/B/C/D demo (index.html, assets/, benchmark JSONs, training curves)
```

---

## Build, CLI & Verification

### 1. Build C++17 Binaries
```bash
mingw32-make -C cpp
```
*(Or configure with CMake >= 3.16 using `cpp/CMakeLists.txt`.)*

### 2. Run C++ Zero-Allocation & Real-Time Profiling Tests
```bash
./cpp/build/test_dsp.exe
./cpp/build/test_hybrid.exe weights/cabin_ecnr_erbgru.bin
```
Both binaries verify `alloc_count = 0` and `alloc_bytes = 0` across every callback via a global `operator new` instrumentation tracker.

### 3. Process Audio with Unified Hybrid CLI
```bash
# v1 (ERB-GRU, 128 ms Stage 1 tail)
./cpp/build/cabin_ecnr.exe mic.wav farend.wav out_v1.wav --weights weights/cabin_ecnr_erbgru.bin --stage1-out s1.wav

# v2 (DeepFilter-ECNR, 256 ms Stage 1 tail) + optional 80 Hz HPF & release smoothing
./cpp/build/cabin_ecnr.exe mic.wav farend.wav out_v2.wav --weights weights/cabin_ecnr_v2_df.bin --hp80 --smooth 0.55
```

### 4. Run Python Parity & Unit Suite (30 Tests)
```bash
pytest python/tests/ -v
```

### 5. Local Preview of the Interactive Audio Demo
```bash
python -m http.server -d docs 8080
```
Open `http://localhost:8080`.

---

## Benchmarks & Quantitative Results

All benchmarks below evaluate outputs produced directly by compiled **C++17 `cabin_ecnr.exe`**.

### Stage 1 Linear Adaptive Filter Ablation (Controlled 9 s Automotive Clips)

| Algorithm | `case1` `0-1 s` | `case1` `1-2 s` | `case1` `2-9 s` | `case2` Double-Talk SNR | `case3` NL+Noise SNR | `case4` EPC (`5.5-9 s`) | Avg C++ RTF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Two-Path PBFDAF (NLMS)** | `1.22 dB` | `7.86 dB` | `12.97 dB` | `5.44 -> 15.77 dB` | `3.58 -> 4.78 dB` | `9.41 dB` | `0.0141` |
| **Two-Path PBFDKF (Kalman)** | **`2.73 dB`** | **`9.90 dB`** | **`18.33 dB`** | **`5.44 -> 21.55 dB`** | **`3.58 -> 5.07 dB`** | **`17.29 dB`** | `0.0181` |

### Benchmark A — Controlled Automotive H2H + H2M (24 Unseen Clips: 8 FE-ST, 8 NE-ST, 8 Double-Talk)

| Scenario & Metric | `Input` | `Solo PBFDKF (v1 P=16 / v2 P=32)` | **`Hybrid v1 (ERB-GRU)`** | **`Hybrid v2 (DeepFilter)`** |
| :--- | :---: | :---: | :---: | :---: |
| **`FE-ST` ERLE** (&uarr;) | `0.00 dB` | `4.13 dB` / `3.17 dB` | `36.99 dB` | **`54.49 dB`** |
| **`NE-ST` SI-SDR / STOI** (&uarr;) | `4.24 dB` / `0.953` | `4.24 dB` / `0.953` | **`8.91 dB` / `0.961`** | `8.30 dB` / `0.959` |
| **`NE-ST` WB-PESQ / DNSMOS OVRL** (&uarr;) | `1.11` / `2.09` | `1.11` / `2.09` | `1.61` / `2.71` | **`1.72` / `2.76`** |
| **`NE-ST` Whisper `base.en` WER** (&darr;) | `15.1%` | `15.1%` | **`15.1%`** | **`15.1%`** |
| **`DT` SI-SDR / STOI** (&uarr;) | `0.12 dB` / `0.815` | `5.43 dB` / `0.919` (`P=16`) | **`7.65 dB` / `0.933`** | `5.85 dB` / `0.909` |
| **`DT` WB-PESQ / DNSMOS OVRL** (&uarr;) | `1.09` / `1.83` | `1.14` / `1.91` (`P=16`) | `1.43` / `2.45` | `1.41` / **`2.55`** |
| **`DT` Whisper `base.en` WER** (&darr;) | `41.4%`–`43.0%` | **`13.6%`** (`P=16`) | `16.7%` | `17.9%` |

### Benchmark B — Microsoft AEC-Challenge Blind Test & Live WASAPI Hardware Captures

Real recordings span out-of-domain laptop/room blind-test clips (`31.1–85.2 ms` coarse OS loopback delay aligned) and live PC loudspeaker captures recorded over Windows WASAPI (`68–79 ms` loopback delay) after disabling Realtek Fortemedia SAM driver-level AEC:

| Real-World Evaluation | Metric | `Input` | `Solo PBFDKF` | **`Hybrid v1`** | **`Hybrid v2`** |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **AEC-Challenge** `farend_singletalk` (4 clips) | ERLE (&uarr;) | `0.00 dB` | `4.83 dB` | `8.53 dB` | **`8.59 dB`** |
| **AEC-Challenge** `nearend_singletalk` (4 clips) | DNSMOS OVRL / BAK (&uarr;) | `2.83 / 3.45` | `2.83 / 3.45` | **`2.92 / 3.70`** | `2.87 / 3.59` |
| **AEC-Challenge** `doubletalk` (4 clips) | DNSMOS OVRL / BAK (&uarr;) | `2.68 / 2.91` | `2.70 / 3.01` | **`2.91 / 3.57`** | `2.87 / 3.50` |
| **Live Desk Take 1** (`user_real_take1_fest`) | ERLE full / `2–8 s` (&uarr;) | `0.00 dB` | `4.83 / 6.90 dB` | `35.03 / 36.86 dB` | **`39.66 / 42.40 dB`** |
| **Live Desk Take 2** (`user_real_take2_dt`) | DNSMOS OVRL / far xcorr (&darr;) | `2.21 / 0.0969` | `2.04 / 0.0478` | `2.51 / 0.0415` | **`2.67 / 0.0277`** |
| **Live Continuous Stream** `4–12 s` Warm-Start | DNSMOS OVRL / SIG (&uarr;) | `1.15 / 1.31` | `1.14 / —` | `2.17 / 2.99` | **`2.36 / 3.16`** |

---

## Engineering Trade-Offs, Failure Analysis & Roadmap

- **Synthetic-to-laptop domain gap:** Both v1 and v2 checkpoints were trained on ~7–8 hours of dry anechoic LibriSpeech + DEMAND noise using synthetic RIRs (`30–260 ms`) and analytic `tanh`/quadratic speaker distortion. Real desktop laptop captures include `400–600 ms` room tails and reverberant near-end speech unseen during training.
- **Stage 1 partition count trade-off (`P=16` vs `P=32`):** Doubling the filter tail from `128 ms` to `256 ms` raises the theoretical coherence ceiling on long room acoustics (`8.24 -> 11.56 dB` on live desktop Take 1), but doubles Kalman covariance degrees of freedom and slows initial convergence on short `4–6 s` automotive clips (`DT SI-SDR 5.43 -> 3.16 dB`).
- **Residual syllabic gating:** Scalar ERB masking (v1) leaves audible noise/echo modulation inside active speech bands. Moving to complex coherence features and causal 3-tap deep filtering (v2) reduced live far-end correlation by `33%` and raised DNSMOS across live captures, while complete elimination of residual intra-band pumping requires large-scale measured room training data plus explicit harmonic pitch/comb filtering.
- **Clock-locked warm-start behavior:** Restarting separate OS audio streams shifted WASAPI loopback latency by `+28` samples (`1.75 ms`), degrading pre-converged weights. Inside a single uninterrupted stream (`4 s` silence pre-roll -> `8 s` double-talk), Warm-Start consistently outperforms Cold-Start on both v1 (`SIG 2.74 -> 2.99`) and v2 (`SIG 3.13 -> 3.16`).
- **Production scaling path:** Keep `v1` (`1.0 MB` RAM, `0.018` RTF) for low-power MCUs/ECUs and `v2` (`1.9 MB` RAM, `0.041` RTF) for infotainment SoCs; add continuous fractional delay estimation for non-I2S audio paths and train on measured cabin/room RIRs with reverberant near-end speech.
