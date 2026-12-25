/**
 * Portable 30-second on-device Sehat Scan widget (Face POS rPPG + Rear-Camera Fingertip PPG)
 * for Sehatyar AI Patient Triage (sehatyar-ai-mvp). Zero video leaves the browser.
 */
(function () {
  const TARGET_FS = 30;
  const SCAN_SEC = 30;
  const FRAME_W = 128;
  const FRAME_H = 96;

  function mean(arr) {
    return arr.length ? arr.reduce((a, b) => a + b, 0) / arr.length : 0;
  }
  function std(arr, m) {
    if (arr.length < 2) return 0;
    const avg = m ?? mean(arr);
    let s = 0;
    for (let i = 0; i < arr.length; i += 1) s += (arr[i] - avg) ** 2;
    return Math.sqrt(s / (arr.length - 1));
  }
  function resample(tMs, vals, fs) {
    if (tMs.length < 2) return [];
    const dt = 1000 / fs;
    const len = Math.floor((tMs[tMs.length - 1] - tMs[0]) / dt) + 1;
    const out = new Float64Array(len);
    let j = 0;
    for (let k = 0; k < len; k += 1) {
      const t = tMs[0] + k * dt;
      while (j < tMs.length - 2 && tMs[j + 1] < t) j += 1;
      const a = tMs[j + 1] > tMs[j] ? Math.max(0, Math.min(1, (t - tMs[j]) / (tMs[j + 1] - tMs[j]))) : 0;
      out[k] = vals[j] + a * (vals[j + 1] - vals[j]);
    }
    return out;
  }
  function extractPos(r, g, b) {
    const n = r.length;
    const L = Math.min(n, 48);
    const out = new Float64Array(n);
    const cnt = new Float64Array(n);
    for (let s = 0; s <= n - L; s += 1) {
      let mR = 0; let mG = 0; let mB = 0;
      for (let i = 0; i < L; i += 1) { mR += r[s + i]; mG += g[s + i]; mB += b[s + i]; }
      mR = mR / L || 1; mG = mG / L || 1; mB = mB / L || 1;
      const s1 = new Float64Array(L);
      const s2 = new Float64Array(L);
      for (let i = 0; i < L; i += 1) {
        const rn = r[s + i] / mR - 1; const gn = g[s + i] / mG - 1; const bn = b[s + i] / mB - 1;
        s1[i] = gn - bn; s2[i] = gn + bn - 2 * rn;
      }
      const alpha = std(s2) > 1e-8 ? std(s1) / std(s2) : 0;
      let hM = 0;
      for (let i = 0; i < L; i += 1) hM += s1[i] + alpha * s2[i];
      hM /= L;
      for (let i = 0; i < L; i += 1) { out[s + i] -= (s1[i] + alpha * s2[i] - hM); cnt[s + i] += 1; }
    }
    for (let i = 0; i < n; i += 1) if (cnt[i] > 0) out[i] /= cnt[i];
    return out;
  }
  function estimateSpectrum(sig, fs, minHz, maxHz) {
    const n = sig.length;
    const m = mean(sig);
    let bestF = 0; let bestP = 0; let totalP = 0;
    const steps = 160;
    for (let k = 0; k <= steps; k += 1) {
      const f = minHz + (k / steps) * (maxHz - minHz);
      let re = 0; let im = 0;
      const w = (2 * Math.PI * f) / fs;
      for (let i = 0; i < n; i += 1) {
        const hw = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (n - 1)));
        const x = (sig[i] - m) * hw;
        re += x * Math.cos(w * i);
        im -= x * Math.sin(w * i);
      }
      const p = re * re + im * im;
      totalP += p;
      if (p > bestP) { bestP = p; bestF = f; }
    }
    const snrRatio = totalP > bestP ? bestP / ((totalP - bestP) / steps) : 1;
    const snrDb = 10 * Math.log10(Math.max(0.05, snrRatio));
    return { freqHz: bestF, snrDb };
  }

  window.openSehatScanWidget = function openSehatScanWidget(onComplete) {
    const existing = document.getElementById("sehatScanOverlay");
    if (existing) existing.remove();

    let mode = "face";
    let stream = null;
    let rafId = null;
    const tMs = []; const rArr = []; const gArr = []; const bArr = [];

    const overlay = document.createElement("div");
    overlay.id = "sehatScanOverlay";
    overlay.className = "fixed inset-0 z-50 bg-slate-900/70 backdrop-blur-sm flex items-center justify-center p-4";
    overlay.innerHTML = `
      <div class="bg-white rounded-2xl max-w-md w-full p-5 space-y-4 shadow-xl border border-slate-200">
        <div class="flex items-center justify-between">
          <div>
            <h3 class="font-bold text-slate-900 text-base">Sehat Scan — 30s Camera Vital Check</h3>
            <p class="text-xs text-slate-500">100% on-device. Video never leaves your browser.</p>
          </div>
          <button id="ssClose" type="button" class="text-slate-400 hover:text-slate-700 text-xl font-bold px-2">&times;</button>
        </div>
        <div class="flex gap-2 text-xs">
          <button id="ssFaceBtn" type="button" class="flex-1 py-1.5 rounded-lg font-semibold bg-teal-700 text-white">Face Scan (Selfie)</button>
          <button id="ssFingerBtn" type="button" class="flex-1 py-1.5 rounded-lg font-semibold bg-slate-100 text-slate-700">Fingertip + Flash</button>
        </div>
        <div class="relative aspect-[4/3] rounded-xl overflow-hidden bg-black">
          <video id="ssVideo" playsinline muted class="w-full h-full object-cover -scale-x-100"></video>
          <div id="ssHud" class="absolute inset-x-2 bottom-2 bg-black/75 text-white text-xs text-center py-1.5 px-2 rounded-lg">
            Press Start and hold still facing soft light for 30 seconds.
          </div>
        </div>
        <div class="w-full h-2 rounded-full bg-slate-200 overflow-hidden">
          <div id="ssBar" class="h-full bg-teal-600 transition-all" style="width:0%"></div>
        </div>
        <div class="flex justify-end gap-2">
          <button id="ssCancel" type="button" class="px-3 py-2 text-xs rounded-lg border border-slate-300 text-slate-700">Cancel</button>
          <button id="ssStart" type="button" class="px-4 py-2 text-xs rounded-lg bg-teal-700 text-white font-semibold">Start 30s Scan</button>
        </div>
      </div>
    `;
    document.body.appendChild(overlay);

    const stop = () => {
      if (rafId) cancelAnimationFrame(rafId);
      if (stream) stream.getTracks().forEach((t) => t.stop());
      stream = null;
    };
    const close = () => { stop(); overlay.remove(); };
    overlay.querySelector("#ssClose").onclick = close;
    overlay.querySelector("#ssCancel").onclick = close;

    const faceBtn = overlay.querySelector("#ssFaceBtn");
    const fingerBtn = overlay.querySelector("#ssFingerBtn");
    const video = overlay.querySelector("#ssVideo");
    const hud = overlay.querySelector("#ssHud");
    const bar = overlay.querySelector("#ssBar");

    const setMode = (m) => {
      mode = m;
      faceBtn.className = `flex-1 py-1.5 rounded-lg font-semibold ${m === "face" ? "bg-teal-700 text-white" : "bg-slate-100 text-slate-700"}`;
      fingerBtn.className = `flex-1 py-1.5 rounded-lg font-semibold ${m === "finger" ? "bg-teal-700 text-white" : "bg-slate-100 text-slate-700"}`;
      video.classList.toggle("-scale-x-100", m === "face");
    };
    faceBtn.onclick = () => setMode("face");
    fingerBtn.onclick = () => setMode("finger");

    overlay.querySelector("#ssStart").onclick = async () => {
      stop();
      tMs.length = 0; rArr.length = 0; gArr.length = 0; bArr.length = 0;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: false,
          video: { facingMode: mode === "finger" ? { ideal: "environment" } : { ideal: "user" }, width: 640, height: 480, frameRate: { ideal: 30 } },
        });
        const track = stream.getVideoTracks()[0];
        if (mode === "finger" && track?.applyConstraints) {
          track.applyConstraints({ advanced: [{ torch: true }] }).catch(() => {});
        }
        video.srcObject = stream;
        await video.play();
      } catch (e) {
        hud.textContent = "Camera unavailable: " + (e.message || "permission denied");
        return;
      }

      const canvas = document.createElement("canvas");
      canvas.width = FRAME_W; canvas.height = FRAME_H;
      const ctx = canvas.getContext("2d", { willReadFrequently: true });
      const startAt = performance.now();

      const tick = (now) => {
        if (!stream) return;
        const elapsed = (now - startAt) / 1000;
        bar.style.width = `${Math.min(100, Math.round((elapsed / SCAN_SEC) * 100))}%`;
        hud.textContent = `Scanning (${mode}) — ${Math.max(0, Math.ceil(SCAN_SEC - elapsed))}s remaining. Hold still...`;

        if (video.readyState >= 2) {
          ctx.drawImage(video, 0, 0, FRAME_W, FRAME_H);
          const d = ctx.getImageData(FRAME_W * 0.3, FRAME_H * 0.2, FRAME_W * 0.4, FRAME_H * 0.5).data;
          let rS = 0; let gS = 0; let bS = 0; const px = d.length / 4;
          for (let i = 0; i < d.length; i += 4) { rS += d[i]; gS += d[i + 1]; bS += d[i + 2]; }
          tMs.push(now); rArr.push(rS / px); gArr.push(gS / px); bArr.push(bS / px);
        }

        if (elapsed >= SCAN_SEC) {
          stop();
          const uR = resample(tMs, rArr, TARGET_FS);
          const uG = resample(tMs, gArr, TARGET_FS);
          const uB = resample(tMs, bArr, TARGET_FS);
          const bvp = mode === "finger" ? uG.map((v) => -v) : extractPos(uR, uG, uB);
          const spec = estimateSpectrum(bvp, TARGET_FS, 0.75, 3.2);
          const quality = Math.round(Math.max(0.2, Math.min(0.95, (spec.snrDb + 2) / 14)) * 100) / 100;
          const pulse = Math.round(spec.freqHz * 60);
          const respSpec = estimateSpectrum(bvp, TARGET_FS, 0.14, 0.5);
          const resp = Math.round(respSpec.freqHz * 60);
          const bpBand = pulse > 102 ? "borderline_check_cuff" : "normal_likely";
          close();
          if (typeof onComplete === "function") {
            onComplete({ mode, pulse_bpm: pulse, resp_rate_bpm: resp, bp_risk_band: bpBand, signal_quality: quality });
          }
          return;
        }
        rafId = requestAnimationFrame(tick);
      };
      rafId = requestAnimationFrame(tick);
    };
  };
})();
