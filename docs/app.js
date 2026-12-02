(function () {
  "use strict";

  const CLIPS = [
    {
      id: "val_dt",
      tabTitle: "Automotive Double-Talk",
      tabTag: "Unseen LibriSpeech + DEMAND",
      description:
        "Unseen validation mixture (-4.7 dB SER/SNR): distorted car door-speaker echo, DEMAND cabin noise, and simultaneous near-end speech.",
      spectrogram: "assets/spectrograms/val_dt_spec.png",
      metrics: [
        { label: "Near-End SNR", value: "-4.67 -> +15.31 dB (v1)" },
        { label: "SI-SDR", value: "-4.70 -> +15.18 dB (v1)" },
        { label: "STOI", value: "0.786 -> 0.932 (v1)" },
        { label: "DNSMOS OVRL", value: "2.92 -> 3.14 (v2)" }
      ],
      tracks: [
        { key: "A", name: "Mic Input", metric: "SNR -4.67 dB | OVRL 2.92", src: "assets/audio/val_dt_input.wav" },
        { key: "B", name: "Stage 1 (PBFDKF)", metric: "SNR -1.62 dB | STOI 0.880", src: "assets/audio/val_dt_pbfdkf.wav" },
        { key: "C", name: "Hybrid v1 (ERB-GRU)", metric: "SNR 15.31 dB | PESQ 1.65", src: "assets/audio/val_dt_v1.wav" },
        { key: "D", name: "Hybrid v2 (DeepFilter)", metric: "SNR 12.52 dB | OVRL 3.14", src: "assets/audio/val_dt_v2.wav" }
      ]
    },
    {
      id: "case3",
      tabTitle: "Nonlinear + Car Noise",
      tabTag: "tanh Speaker + 78 Hz Rumble",
      description:
        "Controlled automotive stress test: hard-clipped door-speaker excitation, low-frequency road/engine rumble, and near-end speech.",
      spectrogram: "assets/spectrograms/case3_spec.png",
      metrics: [
        { label: "SNR (2-9 s)", value: "3.58 -> 8.28 dB (v1)" },
        { label: "SI-SDR", value: "3.39 -> 8.52 dB (v1)" },
        { label: "WB-PESQ", value: "1.12 -> 1.54 (v2)" },
        { label: "DNSMOS BAK", value: "1.31 -> 3.60 (v1)" }
      ],
      tracks: [
        { key: "A", name: "Mic Input", metric: "SNR 3.58 dB | OVRL 1.18", src: "assets/audio/case3_input.wav" },
        { key: "B", name: "Stage 1 (PBFDKF)", metric: "SNR 5.07 dB | OVRL 1.71", src: "assets/audio/case3_pbfdkf.wav" },
        { key: "C", name: "Hybrid v1 (ERB-GRU)", metric: "SNR 8.28 dB | STOI 0.956", src: "assets/audio/case3_v1.wav" },
        { key: "D", name: "Hybrid v2 (DeepFilter)", metric: "SNR 7.65 dB | PESQ 1.54", src: "assets/audio/case3_v2.wav" }
      ]
    },
    {
      id: "real_aec_dt",
      tabTitle: "Microsoft AEC-Challenge",
      tabTag: "Out-of-Domain Blind Test",
      description:
        "Unseen real-room laptop recording from the Microsoft AEC-Challenge noisy blind test set (coarse OS loopback delay aligned).",
      spectrogram: "assets/spectrograms/real_aec_dt_spec.png",
      metrics: [
        { label: "DNSMOS OVRL", value: "2.54 -> 3.09 (v2)" },
        { label: "DNSMOS BAK", value: "2.69 -> 3.85 (v2)" },
        { label: "DNSMOS SIG", value: "3.58 -> 3.48 (v2)" },
        { label: "Regime", value: "Unseen Room Acoustics" }
      ],
      tracks: [
        { key: "A", name: "Mic Input", metric: "OVRL 2.54 | BAK 2.69", src: "assets/audio/real_aec_dt_input.wav" },
        { key: "B", name: "Stage 1 (PBFDKF)", metric: "OVRL 2.69 | BAK 2.92", src: "assets/audio/real_aec_dt_pbfdkf.wav" },
        { key: "C", name: "Hybrid v1 (ERB-GRU)", metric: "OVRL 2.96 | BAK 3.66", src: "assets/audio/real_aec_dt_v1.wav" },
        { key: "D", name: "Hybrid v2 (DeepFilter)", metric: "OVRL 3.09 | BAK 3.85", src: "assets/audio/real_aec_dt_v2.wav" }
      ]
    },
    {
      id: "live_desk",
      tabTitle: "Live Laptop Desk",
      tabTag: "WASAPI Raw Mic Capture",
      description:
        "Live double-talk captured over PC speakers via Windows WASAPI after bypassing Realtek driver AEC (instant speech over far-end).",
      spectrogram: "assets/spectrograms/live_desk_spec.png",
      metrics: [
        { label: "DNSMOS OVRL", value: "2.21 -> 2.67 (v2)" },
        { label: "DNSMOS BAK", value: "2.29 -> 3.68 (v2)" },
        { label: "Far-End xcorr", value: "0.0969 -> 0.0277 (v2)" },
        { label: "OS Delay", value: "79.6 ms (WASAPI)" }
      ],
      tracks: [
        { key: "A", name: "Mic Input", metric: "OVRL 2.21 | xcorr 0.0969", src: "assets/audio/live_desk_input.wav" },
        { key: "B", name: "Stage 1 (PBFDKF)", metric: "OVRL 2.04 | xcorr 0.0478", src: "assets/audio/live_desk_pbfdkf.wav" },
        { key: "C", name: "Hybrid v1 (ERB-GRU)", metric: "OVRL 2.51 | xcorr 0.0415", src: "assets/audio/live_desk_v1.wav" },
        { key: "D", name: "Hybrid v2 (DeepFilter)", metric: "OVRL 2.67 | xcorr 0.0277", src: "assets/audio/live_desk_v2.wav" }
      ]
    }
  ];

  const clipTabsEl = document.getElementById("clip-tabs");
  const trackGridEl = document.getElementById("track-grid");
  const clipDescEl = document.getElementById("clip-desc");
  const metricStripEl = document.getElementById("metric-strip");
  const specImgEl = document.getElementById("spec-img");
  const playBtn = document.getElementById("play-btn");
  const scrubber = document.getElementById("scrubber");
  const timeReadout = document.getElementById("time-readout");

  let activeClipIdx = 0;
  let activeTrackIdx = 2; // Default to Hybrid v1 for immediate comparison
  let isPlaying = false;
  let audioPool = [];
  let rafId = null;

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return "0:00.0";
    const mins = Math.floor(sec / 60);
    const rem = (sec % 60).toFixed(1).padStart(4, "0");
    return mins + ":" + rem;
  }

  function stopPool() {
    for (const a of audioPool) {
      a.pause();
    }
    isPlaying = false;
    playBtn.textContent = "Play";
    if (rafId !== null) {
      cancelAnimationFrame(rafId);
      rafId = null;
    }
  }

  function updateTransportUI() {
    const curAudio = audioPool[activeTrackIdx];
    if (!curAudio) return;
    const dur = Number.isFinite(curAudio.duration) && curAudio.duration > 0 ? curAudio.duration : 0;
    const pos = curAudio.currentTime || 0;
    scrubber.value = dur > 0 ? String(Math.round((pos / dur) * 1000)) : "0";
    timeReadout.textContent = fmtTime(pos) + " / " + fmtTime(dur);
    if (isPlaying) {
      rafId = requestAnimationFrame(updateTransportUI);
    }
  }

  function loadClip(clipIdx) {
    stopPool();
    activeClipIdx = clipIdx;
    const clip = CLIPS[clipIdx];

    // Render clip selector tabs
    clipTabsEl.innerHTML = "";
    CLIPS.forEach((c, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "clip-tab" + (idx === activeClipIdx ? " is-active" : "");
      btn.setAttribute("aria-pressed", String(idx === activeClipIdx));
      btn.innerHTML =
        '<span class="clip-tab-title">' +
        c.tabTitle +
        '</span><span class="clip-tab-tag">' +
        c.tabTag +
        "</span>";
      btn.addEventListener("click", () => {
        if (idx !== activeClipIdx) loadClip(idx);
      });
      clipTabsEl.appendChild(btn);
    });

    clipDescEl.textContent = clip.description;
    specImgEl.src = clip.spectrogram;
    specImgEl.alt = clip.tabTitle + " 4-panel time-frequency spectrogram comparison";

    // Render metric strip
    metricStripEl.innerHTML = "";
    for (const m of clip.metrics) {
      const div = document.createElement("div");
      div.className = "metric-chip";
      div.innerHTML =
        '<span class="metric-chip-label">' +
        m.label +
        '</span><span class="metric-chip-val">' +
        m.value +
        "</span>";
      metricStripEl.appendChild(div);
    }

    // Build synchronized HTMLAudioElement pool
    audioPool = clip.tracks.map((tr) => {
      const a = new Audio(tr.src);
      a.preload = "auto";
      a.addEventListener("loadedmetadata", () => {
        if (audioPool[activeTrackIdx] === a) updateTransportUI();
      });
      a.addEventListener("ended", () => {
        if (audioPool[activeTrackIdx] === a) {
          isPlaying = false;
          playBtn.textContent = "Play";
          updateTransportUI();
        }
      });
      return a;
    });

    renderTrackButtons();
    scrubber.value = "0";
    timeReadout.textContent = "0:00.0 / 0:00.0";
  }

  function renderTrackButtons() {
    const clip = CLIPS[activeClipIdx];
    trackGridEl.innerHTML = "";
    clip.tracks.forEach((tr, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "track-btn" + (idx === activeTrackIdx ? " is-active" : "");
      btn.setAttribute("aria-pressed", String(idx === activeTrackIdx));
      btn.innerHTML =
        '<div><span class="track-key">[' +
        (idx + 1) +
        "] " +
        tr.key +
        '</span><span class="track-name">' +
        tr.name +
        '</span></div><span class="track-metric">' +
        tr.metric +
        "</span>";
      btn.addEventListener("click", () => switchTrack(idx));
      trackGridEl.appendChild(btn);
    });
  }

  function switchTrack(nextIdx) {
    if (nextIdx === activeTrackIdx || nextIdx < 0 || nextIdx >= audioPool.length) return;
    const prevAudio = audioPool[activeTrackIdx];
    const nextAudio = audioPool[nextIdx];
    const pos = prevAudio ? prevAudio.currentTime : 0;
    const wasPlaying = isPlaying;

    if (prevAudio) prevAudio.pause();
    activeTrackIdx = nextIdx;
    renderTrackButtons();

    if (nextAudio) {
      const dur = Number.isFinite(nextAudio.duration) && nextAudio.duration > 0 ? nextAudio.duration : pos;
      nextAudio.currentTime = Math.min(pos, dur);
      if (wasPlaying) {
        isPlaying = true;
        playBtn.textContent = "Pause";
        nextAudio.play().catch(() => {
          isPlaying = false;
          playBtn.textContent = "Play";
        });
        updateTransportUI();
      } else {
        updateTransportUI();
      }
    }
  }

  function togglePlay() {
    const cur = audioPool[activeTrackIdx];
    if (!cur) return;
    if (isPlaying) {
      cur.pause();
      isPlaying = false;
      playBtn.textContent = "Play";
      if (rafId !== null) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      updateTransportUI();
    } else {
      isPlaying = true;
      playBtn.textContent = "Pause";
      cur.play().catch(() => {
        isPlaying = false;
        playBtn.textContent = "Play";
      });
      updateTransportUI();
    }
  }

  playBtn.addEventListener("click", togglePlay);

  scrubber.addEventListener("input", () => {
    const cur = audioPool[activeTrackIdx];
    if (!cur || !Number.isFinite(cur.duration) || cur.duration <= 0) return;
    const target = (Number(scrubber.value) / 1000) * cur.duration;
    cur.currentTime = target;
    updateTransportUI();
  });

  document.addEventListener("keydown", (ev) => {
    const tag = (ev.target && ev.target.tagName) || "";
    if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
    if (ev.code === "Space") {
      ev.preventDefault();
      togglePlay();
    } else if (ev.key >= "1" && ev.key <= "4") {
      switchTrack(Number(ev.key) - 1);
    }
  });

  loadClip(0);
})();
