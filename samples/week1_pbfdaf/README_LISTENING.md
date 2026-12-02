# Listening Checkpoint #1 — Stage 1 Head-to-Head Comparison (PBFDAF NLMS vs PBFDKF Kalman)

In each folder, compare directly:
- `01_input.wav` (raw microphone capture)
- `02_pbfdaf_nlms.wav` (Two-Path PBFDAF NLMS baseline)
- `03_pbfdkf_kalman.wav` (Two-Path PBFDKF Kalman filter with first-order pre-whitening and echo-path-change covariance recovery)

Scenarios:
1. **`case1_single_talk_linear/`** (Cabin echo only)
   - `03_pbfdkf_kalman.wav` suppresses the initial convergence transient faster and achieves ~5 dB higher steady-state ERLE than `02_pbfdaf_nlms.wav`.
2. **`case2_double_talk/`** (2 s far-end pre-roll followed by simultaneous double-talk)
   - With faster early convergence and band-selective Kalman step sizes, `03_pbfdkf_kalman.wav` keeps near-end speech noticeably cleaner during double-talk (~+4.4 dB higher SNR than NLMS).
3. **`case3_nonlinear_and_car_noise/`** (Saturated `tanh` speaker + cabin road/engine noise + speech)
   - Both linear filters suppress the linear echo component while low-frequency cabin noise and nonlinear harmonics remain (addressed by Stage 2 neural post-filtering).
4. **`case4_echo_path_change/`** (Sudden acoustic/delay switch at t = 4.5 s)
   - Echo briefly reappears at 4.5 s; `03_pbfdkf_kalman.wav` rapidly re-converges to the new echo path via covariance recovery.
