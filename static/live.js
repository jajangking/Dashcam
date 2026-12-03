/* Mode LIVE: ambil frame dari kamera -> POST ke /live/frame -> gambar overlay lokal. */
(() => {
  'use strict';
  const $ = id => document.getElementById(id);

  const canvas   = $('view');
  const ctx      = canvas.getContext('2d');
  const video    = $('cam');
  const placeholder = $('placeholder');

  const btnCam   = $('btn-cam');
  const fileInput= $('file-input');
  const alertBox = $('alert');

  const hudTitle = $('hud-title');
  const hudStatus= $('hud-status');
  const sCap     = $('s-cap');
  const sProc    = $('s-proc');
  const sLat     = $('s-lat');
  const sSpan    = $('s-span');

  const optOverlay = $('opt-overlay');
  const optHz    = $('opt-hz');
  const optQ     = $('opt-q');
  const lblHz    = $('lbl-hz');
  const lblQ     = $('lbl-q');
  const optDevice= $('opt-device');

  const videoResult = $('video-result');
  const videoProg   = $('video-progress');
  const videoBar    = $('video-bar');
  const videoOut    = $('video-out');

  const TARGET_WIDTH = Number(document.querySelector('script[data-target-width]')?.dataset.targetWidth || 640);
  const MAX_CANVAS_WIDTH = 1280;

  let stream = null, running = false;
  let loopGen = 0;              // tiap kali kamera dinyalakan dapat nomor sendiri
  let sid = null;
  let lastResult = null;
  let sourceImage = null;       // gambar input untuk mode file (gambar)
  let sentFrames = 0, procFrames = 0, capFrames = 0;
  let lastCapT = performance.now(), lastProcT = performance.now();
  let errorStreak = 0;
  let jobToken = 0;             // membatalkan polling job video lama

  const sleep = ms => new Promise(r => setTimeout(r, ms));

  const showAlert = (msg, kind) => {
    alertBox.textContent = msg;
    alertBox.className = 'alert' + (kind === 'info' ? ' info' : '');
  };
  const clearAlert = () => alertBox.className = 'alert hidden';

  function setCanvasSize(w, h) {
    w = Math.max(2, Math.round(w));
    h = Math.max(2, Math.round(h));
    if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
  }

  // ---------- kamera ----------
  async function listDevices() {
    try {
      const devs = await navigator.mediaDevices.enumerateDevices();
      const cams = devs.filter(d => d.kind === 'videoinput');
      const current = optDevice.value;
      optDevice.innerHTML = '<option value="">default</option>';
      cams.forEach((d, i) => {
        const o = document.createElement('option');
        o.value = d.deviceId;
        o.textContent = d.label || `kamera ${i + 1}`;
        optDevice.appendChild(o);
      });
      if (current && cams.some(d => d.deviceId === current)) optDevice.value = current;
    } catch (_) { /* label kosong sebelum izin diberikan: tidak masalah */ }
  }

  async function startCamera(deviceId) {
    if (!window.isSecureContext) {
      showAlert('Kamera diblokir: halaman ini bukan HTTPS. Buat browser mengizinkan kamera ' +
                'hanya lewat https:// atau http://localhost. Pakai Mode file sebagai gantinya.');
      return;
    }
    if (!navigator.mediaDevices?.getUserMedia) {
      showAlert('Browser ini tidak mendukung akses kamera (getUserMedia). Pakai Mode file.');
      return;
    }
    stopCamera();
    clearAlert();
    const gen = ++loopGen;
    try {
      const s = await navigator.mediaDevices.getUserMedia({
        video: deviceId ? { deviceId: { exact: deviceId } } : { facingMode: { ideal: 'environment' } },
        audio: false,
      });
      if (gen !== loopGen) {           // sudah ada start/stop lain sementara menunggu izin
        s.getTracks().forEach(t => t.stop());
        return;
      }
      stream = s;
      video.srcObject = stream;
      await video.play().catch(() => {});
      placeholder.classList.add('hidden');
      btnCam.textContent = 'Matikan kamera';
      btnCam.classList.add('danger');
      btnCam.classList.remove('primary');
      running = true;
      errorStreak = 0;
      await listDevices();
      loop(gen);
    } catch (err) {
      if (gen !== loopGen) return;
      const name = err?.name || '';
      const inFrame = window.self !== window.top;
      let msg = `Gagal mengakses kamera (${name || err}).`;
      if (name === 'NotAllowedError') {
        msg = 'Izin kamera ditolak. Cek ikon kamera di address bar, lalu muat ulang.';
        // Di preview yang di-embed sebagai iframe, kebijakan izin induk sering
        // memblokir kamera walau originnya sudah HTTPS.
        if (inFrame) {
          msg = 'Izin kamera ditolak. Halaman ini berjalan di dalam iframe, dan banyak induk ' +
                'memblokir kamera untuknya — coba buka preview di tab baru, lalu tekan ' +
                '“Nyalakan kamera” lagi.';
        }
      } else if (name === 'NotFoundError') msg = 'Tidak ada kamera terdeteksi di perangkat ini.';
      else if (name === 'NotReadableError') msg = 'Kamera sedang dipakai aplikasi lain.';
      else if (name === 'SecurityError' && inFrame) {
        msg = 'Iframe ini tidak diizinkan memakai kamera. Buka preview di tab baru.';
      }
      showAlert(msg + ' Anda masih bisa memakai Mode file.');
    }
  }

  function stopCamera() {
    loopGen++;                      // membatalkan loop yang sedang berjalan
    running = false;
    if (stream) stream.getTracks().forEach(t => t.stop());
    stream = null;
    video.srcObject = null;
    sid = null;                     // sesi berikutnya mulai dari state kosong
    lastResult = null;
    sourceImage = null;
    btnCam.textContent = 'Nyalakan kamera';
    btnCam.classList.remove('danger');
    btnCam.classList.add('primary');
    placeholder.classList.remove('hidden');
    sCap.textContent = '–';
    sProc.textContent = '–';
  }

  // ---------- loop kirim frame ----------
  async function loop(gen) {
    const off = document.createElement('canvas');
    const offCtx = off.getContext('2d');
    let stall = 0;

    while (running && gen === loopGen) {
      const t0 = performance.now();

      if (document.hidden) {        // tab tidak terlihat: jangan buang kuota
        await sleep(400);
        continue;
      }

      const track = stream?.getVideoTracks?.()[0];
      if (track && track.readyState === 'ended') {
        stopCamera();
        showAlert('Kamera berhenti mengirim frame (mungkin dicabut atau dipakai aplikasi lain).');
        return;
      }

      if (video.readyState >= 2 && video.videoWidth) {
        stall = 0;
        const w = TARGET_WIDTH;
        const h = Math.max(2, Math.round(TARGET_WIDTH * video.videoHeight / video.videoWidth));
        setCanvasSize(w, h);        // rasio canvas mengikuti rasio kamera
        off.width = w; off.height = h;
        offCtx.drawImage(video, 0, 0, w, h);
        capFrames++;

        const blob = await new Promise(res => off.toBlob(res, 'image/jpeg', Number(optQ.value) / 100));
        if (blob && running && gen === loopGen) {
          const fd = new FormData();
          fd.append('frame', blob, 'f.jpg');
          if (sid) fd.append('sid', sid);
          try {
            const r = await fetch('/live/frame', { method: 'POST', body: fd });
            if (r.ok) {
              const res = await r.json();
              if (!running || gen !== loopGen) return;   // kamera sudah dimatikan
              sid = res.sid || sid;
              lastResult = res;
              sentFrames++; procFrames++;
              errorStreak = 0;
              clearAlert();
              draw(res);
              updateHud(res);
            } else {
              errorStreak++;
              const body = await r.json().catch(() => ({}));
              if (errorStreak >= 3) showAlert('Server menolak frame: ' + (body.error || r.status));
            }
          } catch (e) {
            errorStreak++;
            if (errorStreak >= 3) showAlert('Tidak bisa menghubungi server: ' + e.message);
          }
        }
      } else if (++stall === 40) {
        showAlert('Kamera belum mengirim frame…', 'info');
      }

      // jaga laju
      const target = 1000 / Number(optHz.value);
      const spent = performance.now() - t0;
      await sleep(Math.max(0, target - spent));
      updateRates();
    }
  }

  function updateRates() {
    const now = performance.now();
    if (now - lastCapT > 1000) {
      sCap.textContent = capFrames.toFixed(0) + ' fps';
      capFrames = 0; lastCapT = now;
    }
    if (now - lastProcT > 1000) {
      sProc.textContent = procFrames.toFixed(0) + ' fps';
      procFrames = 0; lastProcT = now;
    }
  }

  // ---------- gambar overlay ----------
  function draw(res) {
    const w = canvas.width, h = canvas.height;
    // latar: gambar input (mode file) atau frame kamera terakhir
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, w, h);
    if (sourceImage) ctx.drawImage(sourceImage, 0, 0, w, h);
    else if (video.readyState >= 2 && video.videoWidth) ctx.drawImage(video, 0, 0, w, h);

    if (!optOverlay.checked || !res || (!res.left && !res.right)) return;

    const sx = w / (res.w || w), sy = h / (res.h || h);
    const toXY = p => [p[0] * sx, p[1] * sy];

    // area jalur
    if (res.left && res.right) {
      ctx.beginPath();
      res.left.forEach((p, i) => { const [x, y] = toXY(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      [...res.right].reverse().forEach(p => { const [x, y] = toXY(p); ctx.lineTo(x, y); });
      ctx.closePath();
      ctx.fillStyle = (res.left_estimated || res.right_estimated) ? 'rgba(0,190,60,.10)' : 'rgba(0,190,60,.20)';
      ctx.fill();
    }

    const line = (pts, estimated, color) => {
      if (!pts || pts.length < 2) return;
      ctx.beginPath();
      pts.forEach((p, i) => { const [x, y] = toXY(p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); });
      ctx.lineWidth = 3;
      ctx.strokeStyle = color;
      ctx.setLineDash(estimated ? [10, 7] : []);
      ctx.stroke();
      ctx.setLineDash([]);
    };
    line(res.left, res.left_estimated, '#facc15');
    line(res.right, res.right_estimated, '#facc15');
  }

  function updateHud(res) {
    hudTitle.textContent = res.title || '—';
    const okSides = (res.left ? 1 : 0) + (res.right ? 1 : 0);
    const weak = okSides === 0;
    hudTitle.className = 'pill ' + (weak ? 'bad' : (okSides === 2 && !res.left_estimated && !res.right_estimated ? 'ok' : 'warn'));
    hudStatus.textContent = res.status || '';
    sLat.textContent = res.server_ms != null ? res.server_ms.toFixed(0) + ' ms' : '–';
    sSpan.textContent = `${res.left_span_pct ?? '–'}% / ${res.right_span_pct ?? '–'}%`;
  }

  // ---------- mode file ----------
  fileInput.addEventListener('change', async () => {
    const f = fileInput.files?.[0];
    fileInput.value = '';              // supaya berkas yang sama bisa dipilih lagi
    if (!f) return;
    stopCamera();
    const token = ++jobToken;
    videoResult.classList.add('hidden');
    videoOut.classList.add('hidden');
    videoOut.removeAttribute('src');
    placeholder.classList.add('hidden');
    ctx.fillStyle = '#000';
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    showAlert('Mengirim berkas…', 'info');

    const fd = new FormData();
    fd.append('file', f);
    let res;
    try {
      const r = await fetch('/live/file', { method: 'POST', body: fd });
      res = await r.json();
      if (!r.ok) throw new Error(res.error || r.status);
    } catch (e) {
      showAlert('Gagal memproses berkas: ' + e.message);
      return;
    }
    errorStreak = 0;

    if (res.kind === 'image') {
      await showImage(f, res);
    } else {
      showAlert('Video sedang diproses di server…', 'info');
      pollJob(res.job, token);
    }
  });

  async function showImage(file, res) {
    let img = null;
    const url = URL.createObjectURL(file);
    try {
      img = await new Promise((ok, bad) => {
        const i = new Image();
        i.onload = () => ok(i);
        i.onerror = () => bad(new Error('format tidak didukung browser'));
        i.src = url;
      });
    } catch (e) {
      showAlert('Gambar diproses, tetapi tidak bisa ditampilkan di browser (' + e.message + ').', 'info');
    } finally {
      URL.revokeObjectURL(url);
    }
    sourceImage = img;
    const scale = Math.min(1, MAX_CANVAS_WIDTH / res.w);
    setCanvasSize(res.w * scale, res.h * scale);
    lastResult = res;
    draw(res);
    updateHud(res);
    if (img) showAlert(`Gambar ${res.w}×${res.h} — ${res.title || ''}`, 'info');
  }

  async function pollJob(job, token) {
    videoResult.classList.remove('hidden');
    videoProg.textContent = 'Memproses video…';
    videoBar.style.width = '2%';
    for (;;) {
      await sleep(700);
      if (token !== jobToken) return;   // sudah ada berkas lain yang dipilih
      let d;
      try {
        const r = await fetch('/live/job/' + encodeURIComponent(job));
        d = await r.json();
        if (!r.ok) throw new Error(d.error || r.status);
      } catch (e) {
        videoProg.textContent = '';
        showAlert('Job hilang: ' + e.message);
        return;
      }
      const pct = Math.max(0, Math.min(100, d.percent || 0));
      videoBar.style.width = pct + '%';
      videoProg.textContent = `${d.status} · ${pct.toFixed(1)}%` +
        (d.total ? ` (${d.frames}/${d.total} frame)` : '') + (d.stage ? ` · ${d.stage}` : '');
      if (d.status === 'done') {
        videoOut.src = d.result_url || ('/results/' + d.result);
        videoOut.classList.remove('hidden');
        videoProg.textContent = 'Selesai.';
        clearAlert();
        return;
      }
      if (d.status === 'error') {
        videoProg.textContent = '';
        showAlert('Gagal: ' + d.error);
        return;
      }
    }
  }

  // ---------- kontrol ----------
  btnCam.addEventListener('click', () => {
    if (running) { stopCamera(); clearAlert(); return; }
    startCamera(optDevice.value || undefined);
  });

  optHz.addEventListener('input', () => { lblHz.textContent = optHz.value; });
  optQ.addEventListener('input', () => { lblQ.textContent = optQ.value; });
  optDevice.addEventListener('change', () => { if (running) startCamera(optDevice.value || undefined); });
  optOverlay.addEventListener('change', () => draw(lastResult));

  window.addEventListener('beforeunload', stopCamera);

  listDevices();
})();
