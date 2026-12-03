/**
 * SarcasTone — Speech & Meaning Lab Client
 */

const state = {
  samples: [],
  activeSampleId: null,
  activeAnalysis: null,
  activeAudioUrl: null,
  recordedWavBlob: null,
  uploadedFile: null,
  isRecording: false,
  recContext: null,
  recStream: null,
  recChunks: [],
  recSampleRate: 16000,
  recStartMs: 0,
  recTimerId: null,
  speechRec: null,
  rafId: null,
};

const el = (id) => document.getElementById(id);

// ---------- Top Tab Navigation ----------
document.querySelectorAll(".tab-link").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-link").forEach((b) => {
      b.classList.remove("is-active");
      b.setAttribute("aria-selected", "false");
    });
    document.querySelectorAll(".tab-view").forEach((p) => p.classList.remove("is-active"));
    btn.classList.add("is-active");
    btn.setAttribute("aria-selected", "true");
    el(`tab-${btn.dataset.tab}`).classList.add("is-active");
    if (btn.dataset.tab === "studio" && state.activeAnalysis) {
      drawProsodyCanvas(state.activeAnalysis.contours, getPlayRatio());
    }
  });
});

// ---------- Source Mode Switch ----------
document.querySelectorAll(".src-tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".src-tab").forEach((b) => b.classList.remove("is-active"));
    document.querySelectorAll(".mode-pane").forEach((m) => m.classList.remove("is-active"));
    btn.classList.add("is-active");
    el(`mode-${btn.dataset.mode}`).classList.add("is-active");
  });
});

// ---------- Audio Player ----------
const audioPlayer = el("audioPlayer");
const playPauseBtn = el("playPauseBtn");
const audioScrubber = el("audioScrubber");

function getPlayRatio() {
  if (!audioPlayer.duration || Number.isNaN(audioPlayer.duration)) return 0;
  return Math.min(1, Math.max(0, audioPlayer.currentTime / audioPlayer.duration));
}

function setAudioSource(url) {
  if (state.activeAudioUrl && state.activeAudioUrl.startsWith("blob:")) {
    URL.revokeObjectURL(state.activeAudioUrl);
  }
  state.activeAudioUrl = url;
  audioPlayer.src = url;
  playPauseBtn.disabled = false;
  audioScrubber.disabled = false;
  audioScrubber.value = 0;
  el("currentTime").textContent = "0.00s";
}

function syncTransportUI() {
  const dur = audioPlayer.duration || state.activeAnalysis?.prosody?.duration_sec || 0;
  const cur = audioPlayer.currentTime || 0;
  el("currentTime").textContent = `${cur.toFixed(2)}s`;
  el("totalTime").textContent = `${dur.toFixed(2)}s`;
  if (dur > 0) {
    audioScrubber.value = Math.round((cur / dur) * 1000);
  }
  if (state.activeAnalysis) {
    drawProsodyCanvas(state.activeAnalysis.contours, dur > 0 ? cur / dur : 0);
  }
}

function animatePlayhead() {
  syncTransportUI();
  if (!audioPlayer.paused && !audioPlayer.ended) {
    state.rafId = requestAnimationFrame(animatePlayhead);
  }
}

playPauseBtn.addEventListener("click", () => {
  if (audioPlayer.paused) audioPlayer.play();
  else audioPlayer.pause();
});

audioPlayer.addEventListener("play", () => {
  el("playIcon").style.display = "none";
  el("pauseIcon").style.display = "block";
  animatePlayhead();
});

audioPlayer.addEventListener("pause", () => {
  el("playIcon").style.display = "block";
  el("pauseIcon").style.display = "none";
  cancelAnimationFrame(state.rafId);
  syncTransportUI();
});

audioPlayer.addEventListener("ended", () => {
  el("playIcon").style.display = "block";
  el("pauseIcon").style.display = "none";
  cancelAnimationFrame(state.rafId);
  syncTransportUI();
});

audioPlayer.addEventListener("loadedmetadata", syncTransportUI);

audioScrubber.addEventListener("input", () => {
  if (!audioPlayer.duration) return;
  audioPlayer.currentTime = (audioScrubber.value / 1000) * audioPlayer.duration;
  syncTransportUI();
});

// ---------- Render Analysis ----------
function renderAnalysis(data) {
  state.activeAnalysis = data;
  const isSarc = data.verdict.is_sarcastic;

  const vBadge = el("verdictBadge");
  vBadge.textContent = isSarc ? "Sarcastic" : "Sincere";
  vBadge.classList.toggle("is-sarcastic", isSarc);
  vBadge.classList.toggle("is-sincere", !isSarc);

  el("regimeBadge").textContent = data.verdict.regime;
  el("verdictProb").textContent = `${Math.round(data.verdict.probability * 100)}%`;
  el("utteranceQuote").textContent = `“${data.text}”`;
  el("retestTextInput").value = data.text;
  el("verdictExplanation").textContent = data.verdict.explanation;

  const attr = data.attribution;
  el("mismatchScoreTag").textContent = `Divergence ${Math.round(attr.mismatch_index * 100)}%`;
  setBipolarBar("litValenceBar", "litValenceVal", attr.literal_valence);
  setBipolarBar("vocValenceBar", "vocValenceVal", attr.vocal_valence);

  const tPct = Math.round(attr.text_weight * 100);
  const sPct = 100 - tPct;
  el("modalitySplitLabel").textContent = `Words ${tPct}% · Voice ${sPct}%`;
  el("splitTextFill").style.width = `${tPct}%`;
  el("splitSpeechFill").style.width = `${sPct}%`;

  const chips = el("lexicalChips");
  chips.innerHTML = "";
  if (attr.lexical_tokens && attr.lexical_tokens.length > 0) {
    attr.lexical_tokens.forEach((tok) => {
      const span = document.createElement("span");
      span.className = `word-item mono ${tok.valence >= 0 ? "is-pos" : "is-neg"}`;
      span.textContent = `${tok.word} (${tok.valence >= 0 ? "+" : ""}${tok.valence.toFixed(2)})`;
      chips.appendChild(span);
    });
  } else {
    const span = document.createElement("span");
    span.className = "quiet-metric";
    span.textContent = "Neutral lexical wording";
    chips.appendChild(span);
  }

  setModelRow("TextOnly", data.models.text_only);
  setModelRow("SpeechOnly", data.models.speech_only);
  setModelRow("Multimodal", data.models.multimodal);

  const p = data.prosody;
  el("mF0Mean").textContent = `${p.f0_mean_hz} Hz`;
  el("mF0Range").textContent = `${p.f0_range_hz} Hz`;
  el("mRate").textContent = `${p.speaking_rate_sps} syl/s`;
  el("mPauses").textContent = `${Math.round(p.pause_ratio * 100)}% (${p.pause_count})`;
  el("mJitter").textContent = `${p.jitter_pct}%`;
  el("mTilt").textContent = `${p.spectral_tilt_db} dB`;
  el("totalTime").textContent = `${p.duration_sec.toFixed(2)}s`;

  drawProsodyCanvas(data.contours, getPlayRatio());
}

function setBipolarBar(barId, labelId, val) {
  const bar = el(barId);
  const lbl = el(labelId);
  const clamped = Math.max(-1, Math.min(1, val));
  lbl.textContent = `${clamped >= 0 ? "+" : ""}${clamped.toFixed(2)}`;
  const halfWidth = Math.abs(clamped) * 50;
  if (clamped >= 0) {
    bar.style.left = "50%";
    bar.style.width = `${halfWidth}%`;
    bar.style.backgroundColor = "#375d4b";
  } else {
    bar.style.left = `${50 - halfWidth}%`;
    bar.style.width = `${halfWidth}%`;
    bar.style.backgroundColor = "#9e472c";
  }
}

function setModelRow(suffix, m) {
  const pct = Math.round(m.probability * 100);
  const isSarc = m.probability >= 0.5;
  const fill = el(`bar${suffix}`);
  fill.style.width = `${pct}%`;
  fill.style.backgroundColor = isSarc ? "#9e472c" : "#375d4b";
  el(`val${suffix}`).textContent = `${m.prediction} · ${pct}%`;
}

// ---------- Tufte-Style Acoustic Trace Canvas ----------
function drawProsodyCanvas(contours, playRatio = 0) {
  const canvas = el("prosodyCanvas");
  if (!canvas || !contours || !contours.times_sec.length) return;

  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(320, rect.width || 720);
  const height = 205;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);

  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.clearRect(0, 0, width, height);

  const padL = 46;
  const padR = 16;
  const padT = 16;
  const padB = 24;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const times = contours.times_sec;
  const maxT = times[times.length - 1] || 1;
  const xForT = (t) => padL + (t / maxT) * plotW;

  // Hairline reference rules
  ctx.strokeStyle = "#e4dfd5";
  ctx.lineWidth = 1;
  [0.25, 0.5, 0.75, 1.0].forEach((f) => {
    const y = padT + f * plotH;
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(width - padR, y);
    ctx.stroke();
  });

  // Pause bands
  (contours.pauses || []).forEach(([s, e]) => {
    const x1 = xForT(s);
    const x2 = xForT(e);
    ctx.fillStyle = "rgba(220, 213, 199, 0.48)";
    ctx.fillRect(x1, padT, Math.max(2, x2 - x1), plotH);
  });

  // Amplitude envelope
  const waveCenterY = padT + plotH * 0.64;
  const waveAmp = plotH * 0.28;
  const wave = contours.waveform || [];
  if (wave.length > 1) {
    ctx.beginPath();
    for (let i = 0; i < wave.length; i++) {
      const x = xForT(times[i]);
      const y = waveCenterY - wave[i] * waveAmp;
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    }
    for (let i = wave.length - 1; i >= 0; i--) {
      ctx.lineTo(xForT(times[i]), waveCenterY + wave[i] * waveAmp);
    }
    ctx.closePath();
    ctx.fillStyle = "rgba(182, 175, 161, 0.45)";
    ctx.fill();
  }

  // F0 Pitch Contour
  const f0Vals = contours.f0_hz.filter((v) => v !== null && v > 0);
  const f0Min = f0Vals.length ? Math.max(60, Math.min(...f0Vals) - 20) : 80;
  const f0Max = f0Vals.length ? Math.min(400, Math.max(...f0Vals) + 25) : 260;
  const yForF0 = (hz) => padT + plotH - ((hz - f0Min) / Math.max(20, f0Max - f0Min)) * (plotH * 0.80) - plotH * 0.10;

  ctx.fillStyle = "#857f74";
  ctx.font = "10.5px 'IBM Plex Mono', monospace";
  ctx.textAlign = "right";
  ctx.fillText(`${Math.round(f0Max)}Hz`, padL - 6, padT + 12);
  ctx.fillText(`${Math.round(f0Min)}Hz`, padL - 6, padT + plotH - 4);

  ctx.strokeStyle = "#3f556b";
  ctx.lineWidth = 2.0;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";

  let inSeg = false;
  let prevX = 0;
  let prevY = 0;
  for (let i = 0; i < contours.f0_hz.length; i++) {
    const val = contours.f0_hz[i];
    if (val === null) {
      if (inSeg) { ctx.stroke(); inSeg = false; }
      continue;
    }
    const x = xForT(times[i]);
    const y = yForF0(val);
    if (!inSeg) {
      ctx.beginPath();
      ctx.moveTo(x, y);
      inSeg = true;
    } else {
      ctx.quadraticCurveTo(prevX, prevY, (prevX + x) / 2, (prevY + y) / 2);
    }
    prevX = x;
    prevY = y;
  }
  if (inSeg) ctx.stroke();

  // Stress peak ticks
  (contours.stress_peaks_sec || []).forEach((pk) => {
    const x = xForT(pk);
    ctx.fillStyle = "#9e472c";
    ctx.beginPath();
    ctx.arc(x, padT + 7, 2.6, 0, Math.PI * 2);
    ctx.fill();
  });

  // Time ticks
  ctx.fillStyle = "#857f74";
  ctx.textAlign = "center";
  [0, 0.25, 0.5, 0.75, 1].forEach((frac) => {
    const t = frac * maxT;
    ctx.fillText(`${t.toFixed(1)}s`, xForT(t), height - 6);
  });

  // Playhead
  if (playRatio > 0 && playRatio <= 1) {
    const px = padL + playRatio * plotW;
    ctx.strokeStyle = "#191816";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(px, padT);
    ctx.lineTo(px, padT + plotH);
    ctx.stroke();
  }
}

window.addEventListener("resize", () => {
  if (state.activeAnalysis) drawProsodyCanvas(state.activeAnalysis.contours, getPlayRatio());
});

// ---------- Samples & API ----------
async function loadSamples() {
  const res = await fetch("/api/samples");
  const data = await res.json();
  state.samples = data.samples || [];
  const list = el("sampleList");
  list.innerHTML = "";

  state.samples.forEach((s, idx) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "track-row";
    btn.dataset.uid = s.uid;
    const isSarc = s.label === 1;
    btn.innerHTML = `
      <span class="track-idx mono">0${idx + 1}</span>
      <span>
        <span class="track-quote">&ldquo;${escapeHtml(s.text)}&rdquo;</span>
        <span class="track-sub">${escapeHtml(s.notes)}</span>
      </span>
      <span class="track-tag ${isSarc ? "is-sarcastic" : "is-sincere"}">${isSarc ? "Sarcastic" : "Sincere"}</span>
    `;
    btn.addEventListener("click", () => selectSample(s.uid, true));
    list.appendChild(btn);
    if (idx === 0) selectSample(s.uid, false);
  });
}

async function selectSample(uid, autoplay = false, textOverride = null) {
  state.activeSampleId = uid;
  document.querySelectorAll(".track-row").forEach((item) => {
    item.classList.toggle("is-selected", item.dataset.uid === uid);
  });

  const sample = state.samples.find((s) => s.uid === uid);
  if (sample) {
    setAudioSource(sample.wav_path);
    if (autoplay) audioPlayer.play().catch(() => {});
  }

  const res = await fetch("/api/analyze/sample", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ sample_id: uid, text_override: textOverride }),
  });
  const data = await res.json();
  if (res.ok) renderAnalysis(data);
}

el("retestBtn").addEventListener("click", async () => {
  const newText = el("retestTextInput").value.trim();
  if (!newText) return;
  if (state.recordedWavBlob && document.querySelector(".src-tab[data-mode='mic']").classList.contains("is-active")) {
    await submitAudioBlob(state.recordedWavBlob, newText);
  } else if (state.uploadedFile && document.querySelector(".src-tab[data-mode='upload']").classList.contains("is-active")) {
    await submitAudioBlob(state.uploadedFile, newText);
  } else if (state.activeSampleId) {
    await selectSample(state.activeSampleId, false, newText);
  }
});

// ---------- Live Microphone WAV Recorder ----------
function encodeWav16(floatSamples, sampleRate) {
  const buffer = new ArrayBuffer(44 + floatSamples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (offset, str) => {
    for (let i = 0; i < str.length; i++) view.setUint8(offset + i, str.charCodeAt(i));
  };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + floatSamples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, floatSamples.length * 2, true);

  let offset = 44;
  for (let i = 0; i < floatSamples.length; i++) {
    const s = Math.max(-1, Math.min(1, floatSamples[i]));
    view.setInt16(offset, s < 0 ? s * 0x8000 : s * 0x7fff, true);
    offset += 2;
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function drawMicMeter(chunk) {
  const c = el("micMeterCanvas");
  const ctx = c.getContext("2d");
  ctx.clearRect(0, 0, c.width, c.height);
  if (!chunk) return;
  const bars = 40;
  const step = Math.max(1, Math.floor(chunk.length / bars));
  const barW = c.width / bars;
  ctx.fillStyle = "#3f556b";
  for (let i = 0; i < bars; i++) {
    let peak = 0;
    for (let j = 0; j < step; j++) peak = Math.max(peak, Math.abs(chunk[i * step + j] || 0));
    const h = Math.max(2, Math.min(c.height - 4, peak * c.height * 2.2));
    ctx.fillRect(i * barW + 2, (c.height - h) / 2, barW - 4, h);
  }
}

el("micToggleBtn").addEventListener("click", async () => {
  if (!state.isRecording) {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      const ctx = new AudioCtx();
      const src = ctx.createMediaStreamSource(stream);
      const proc = ctx.createScriptProcessor(2048, 1, 1);

      state.recChunks = [];
      state.recSampleRate = ctx.sampleRate;
      state.recContext = ctx;
      state.recStream = stream;
      state.isRecording = true;
      state.recStartMs = performance.now();

      proc.onaudioprocess = (ev) => {
        if (!state.isRecording) return;
        const input = ev.inputBuffer.getChannelData(0);
        state.recChunks.push(new Float32Array(input));
        drawMicMeter(input);
      };

      src.connect(proc);
      proc.connect(ctx.destination);

      const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SR) {
        const rec = new SR();
        rec.lang = "en-US";
        rec.interimResults = true;
        rec.continuous = true;
        rec.onresult = (e) => {
          const text = Array.from(e.results).map((r) => r[0].transcript).join(" ");
          if (text.trim()) el("micTranscript").value = text.trim();
        };
        rec.onerror = () => {};
        rec.start();
        state.speechRec = rec;
      }

      el("micToggleBtn").classList.add("is-recording");
      el("micBtnLabel").textContent = "Stop";
      el("analyzeMicBtn").disabled = true;

      state.recTimerId = setInterval(() => {
        const sec = (performance.now() - state.recStartMs) / 1000;
        el("micTimer").textContent = `00:${sec.toFixed(1).padStart(4, "0")}`;
      }, 100);
    } catch (_) {
      alert("Microphone access was blocked or unavailable.");
    }
  } else {
    state.isRecording = false;
    clearInterval(state.recTimerId);
    if (state.speechRec) { try { state.speechRec.stop(); } catch (_) {} }
    if (state.recStream) state.recStream.getTracks().forEach((t) => t.stop());
    if (state.recContext) await state.recContext.close();

    const totalLen = state.recChunks.reduce((acc, c) => acc + c.length, 0);
    const merged = new Float32Array(totalLen);
    let offset = 0;
    state.recChunks.forEach((c) => { merged.set(c, offset); offset += c.length; });

    state.recordedWavBlob = encodeWav16(merged, state.recSampleRate);
    setAudioSource(URL.createObjectURL(state.recordedWavBlob));
    el("micToggleBtn").classList.remove("is-recording");
    el("micBtnLabel").textContent = "Record again";
    el("analyzeMicBtn").disabled = false;
  }
});

el("analyzeMicBtn").addEventListener("click", async () => {
  if (!state.recordedWavBlob) return;
  const text = el("micTranscript").value.trim() || "That's just great.";
  await submitAudioBlob(state.recordedWavBlob, text);
});

// ---------- Upload WAV ----------
const wavInput = el("wavFileInput");
const dropzone = el("wavDropzone");

function handleSelectedWav(file) {
  if (!file) return;
  state.uploadedFile = file;
  el("uploadFileName").textContent = `${file.name} (${(file.size / 1024).toFixed(1)} KB)`;
  el("analyzeUploadBtn").disabled = false;
  setAudioSource(URL.createObjectURL(file));
}

wavInput.addEventListener("change", (e) => handleSelectedWav(e.target.files[0]));
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("is-drag"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-drag"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("is-drag");
  if (e.dataTransfer.files.length) handleSelectedWav(e.dataTransfer.files[0]);
});

el("analyzeUploadBtn").addEventListener("click", async () => {
  if (!state.uploadedFile) return;
  const text = el("uploadTranscript").value.trim() || "That's just great.";
  await submitAudioBlob(state.uploadedFile, text);
});

async function submitAudioBlob(blob, text) {
  const fd = new FormData();
  fd.append("audio", blob, "utterance.wav");
  fd.append("text", text);
  const res = await fetch("/api/analyze/upload", { method: "POST", body: fd });
  const data = await res.json();
  if (!res.ok) { alert(data.error || "Analysis failed."); return; }
  renderAnalysis(data);
}

// ---------- Benchmark & Deliverables ----------
async function loadEvaluation() {
  const res = await fetch("/api/evaluation");
  const data = await res.json();
  if (!data.models) return;

  el("evalProtocolMeta").textContent =
    `${data.dataset.cv_scheme} · ${data.dataset.total_utterances} utterances ` +
    `(${data.dataset.sarcastic_count} sarcastic, ${data.dataset.sincere_count} sincere).`;

  const tbody = el("benchmarkTable").querySelector("tbody");
  tbody.innerHTML = "";
  const rows = [
    ["Words only (TF-IDF + polarity cues)", data.models.text_only, false],
    ["Voice only (48-dim prosody MLP)", data.models.speech_only, false],
    ["Words + Voice (Cross-modal mismatch)", data.models.multimodal, true],
  ];

  rows.forEach(([name, m, hi]) => {
    const tr = document.createElement("tr");
    if (hi) tr.className = "is-highlight";
    tr.innerHTML = `
      <td>${name}</td>
      <td class="mono">${(m.accuracy * 100).toFixed(1)}%</td>
      <td class="mono">${(m.precision * 100).toFixed(1)}%</td>
      <td class="mono">${(m.recall * 100).toFixed(1)}%</td>
      <td class="mono">${(m.f1 * 100).toFixed(1)}%</td>
      <td class="mono">${m.roc_auc.toFixed(3)}</td>
    `;
    tbody.appendChild(tr);
  });

  const quadNames = {
    sarcastic_mismatch: "Positive words + tense voice (Sarcastic)",
    sincere_positive: "Positive words + warm voice (Sincere)",
    sincere_negative: "Negative words + frustrated voice (Sincere)",
    sarcastic_hyperbolic: "Contrastive irony + drawl (Sarcastic)",
  };
  const qc = el("quadrantChart");
  qc.innerHTML = "";
  Object.entries(data.quadrant_accuracy || {}).forEach(([k, q]) => {
    const div = document.createElement("div");
    div.innerHTML = `
      <div class="quad-head">
        <span>${quadNames[k] || k}</span>
        <span class="mono quiet-metric">n=${q.count}</span>
      </div>
      ${quadBar("Words only", q.text_only_acc, "#a2aab3")}
      ${quadBar("Voice only", q.speech_only_acc, "#5f7387")}
      ${quadBar("Combined", q.multimodal_acc, "#375d4b")}
    `;
    qc.appendChild(div);
  });

  const cmGrid = el("confusionGrid");
  cmGrid.innerHTML = "";
  rows.forEach(([name, m]) => {
    const [[tn, fp], [fn, tp]] = m.confusion_matrix;
    const card = document.createElement("div");
    card.className = "cm-box";
    card.innerHTML = `
      <div class="cm-name">${name}</div>
      <div class="cm-grid">
        <div class="cm-cell is-diag"><span class="cm-num">${tn}</span><span class="cm-sub">True sincere</span></div>
        <div class="cm-cell"><span class="cm-num">${fp}</span><span class="cm-sub">False sarcastic</span></div>
        <div class="cm-cell"><span class="cm-num">${fn}</span><span class="cm-sub">Missed sarcasm</span></div>
        <div class="cm-cell is-diag"><span class="cm-num">${tp}</span><span class="cm-sub">True sarcastic</span></div>
      </div>
    `;
    cmGrid.appendChild(card);
  });
}

function quadBar(label, val, color) {
  const pct = (val * 100).toFixed(1);
  return `
    <div class="quad-bar-row">
      <span>${label}</span>
      <div class="quad-track"><div class="quad-fill" style="width:${pct}%;background:${color}"></div></div>
      <span class="mono">${pct}%</span>
    </div>
  `;
}

async function loadDeliverables() {
  const res = await fetch("/api/deliverables");
  const data = await res.json();
  const grid = el("deliverablesGrid");
  grid.innerHTML = "";

  (data.deliverables || []).forEach((d) => {
    const row = document.createElement("div");
    row.className = "deliv-row";
    const isHtml = d.filename.endsWith(".html");
    row.innerHTML = `
      <div>
        <h3 class="deliv-title">${escapeHtml(d.title)}</h3>
        <p class="deliv-desc">${escapeHtml(d.description)}</p>
      </div>
      <div class="deliv-actions">
        <span class="mono quiet-metric">${d.size_kb} KB</span>
        <a class="deliv-btn" href="${d.url}" ${isHtml ? 'target="_blank"' : 'download'}>
          ${isHtml ? "Open" : "Download"}
        </a>
      </div>
    `;
    grid.appendChild(row);
  });
}

function escapeHtml(s) {
  return String(s).replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

(async function init() {
  await Promise.all([loadSamples(), loadEvaluation(), loadDeliverables()]);
})();
