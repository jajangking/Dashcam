// Uji asap static/live.js di DOM tiruan (jsdom): kamera, mode file (gambar/video), galat.
// Butuh Node + jsdom (tidak ikut requirements Python):
//   npm i --no-save jsdom && node tests/live_ui_smoke.js
// Semua jaringan dipalsukan; yang diuji adalah logika di live.js, bukan server.
const fs = require('fs');
const path = require('path');
const { JSDOM } = require('jsdom');   // pasang dulu: npm i --no-save jsdom

const ROOT = path.join(__dirname, '..');
const sleep = ms => new Promise(r => setTimeout(r, ms));
let failures = 0;
function check(name, cond, extra = '') {
  console.log(`${cond ? 'PASS' : 'FAIL'}  ${name}${extra ? '  — ' + extra : ''}`);
  if (!cond) failures++;
}

const html = fs.readFileSync(path.join(ROOT, 'templates/live.html'), 'utf8')
  .replace(/<script[^>]*live\.js[^>]*><\/script>/, '')
  .replace(/\{\{[^}]*\}\}/g, '');
const js = fs.readFileSync(path.join(ROOT, 'static/live.js'), 'utf8');

async function makePage() {
  const dom = new JSDOM(html, { url: 'https://localhost/', pretendToBeVisual: true, runScripts: 'dangerously' });
  const { window } = dom;
  const { document } = window;
  const state = {
    requests: [], drawImage: [], strokes: 0, fills: 0, images: [],
    frameMode: 'ok', jobCalls: 0, track: { readyState: 'live', stop() { this.readyState = 'ended'; } },
  };

  Object.defineProperty(window, 'isSecureContext', { value: true });
  Object.defineProperty(document, 'hidden', { get: () => false });
  window.performance.now = () => Date.now();

  const cam = document.getElementById('cam');
  let srcObject = null;
  Object.defineProperty(cam, 'srcObject', { get: () => srcObject, set: v => { srcObject = v; } });
  Object.defineProperty(cam, 'readyState', { get: () => (srcObject ? 4 : 0) });
  Object.defineProperty(cam, 'videoWidth', { get: () => 640 });
  Object.defineProperty(cam, 'videoHeight', { get: () => 360 });
  window.HTMLMediaElement.prototype.play = () => Promise.resolve();

  window.navigator.mediaDevices = {
    getUserMedia: async () => {
      state.track = { readyState: 'live', stop() { this.readyState = 'ended'; } };   // track baru per stream
      return { getTracks: () => [state.track], getVideoTracks: () => [state.track] };
    },
    enumerateDevices: async () => [{ kind: 'videoinput', deviceId: 'cam1', label: 'Kamera uji' }],
  };

  const ctx = {
    fillStyle: '', strokeStyle: '', lineWidth: 1,
    fillRect() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
    setLineDash() {},
    stroke() { state.strokes++; },
    fill() { state.fills++; },
    drawImage(src) { state.drawImage.push(src); },
  };
  window.HTMLCanvasElement.prototype.getContext = () => ctx;
  window.HTMLCanvasElement.prototype.toBlob = function (cb, type) {
    cb(new window.Blob(['jpeg'], { type: type || 'image/jpeg' }));
  };

  window.URL.createObjectURL = () => 'blob:uji';
  window.URL.revokeObjectURL = () => {};
  window.Image = class FakeImage {
    set src(v) { state.images.push(this); setTimeout(() => this.onload && this.onload(), 0); }
  };

  const curve = { left: [[100, 360], [200, 216]], right: [[540, 360], [440, 216]] };
  const base = {
    sid: 's1', w: 640, h: 360, ...curve, left_estimated: false, right_estimated: false,
    status: 'offset 0.1% ke kanan', title: 'Jalur terdeteksi (kiri+kanan)', offset_pct: 0.1,
    turn: 'lurus', left_quality: 0.9, right_quality: 0.9, left_span_pct: 40, right_span_pct: 40,
    server_ms: 21.3,
  };
  window.fetch = async (url, opts) => {
    const body = opts && opts.body;
    const rec = { url, body };
    state.requests.push(rec);
    if (url === '/live/frame') {
      if (state.frameMode === 'error') {
        return { ok: false, status: 500, json: async () => ({ error: 'boom' }) };
      }
      return { ok: true, json: async () => ({ ...base, sid: state.sid || 's1' }) };
    }
    if (url === '/live/file') {
      const name = body.get('file').name;
      if (name.endsWith('.txt')) {
        return { ok: false, status: 400, json: async () => ({ error: 'format tidak didukung: .txt' }) };
      }
      if (name.endsWith('.jpg')) {
        return { ok: true, json: async () => ({ kind: 'image', ...base, sid: 'j1', w: 1280, h: 720, server_ms: 45.2 }) };
      }
      return { ok: true, json: async () => ({ kind: 'video', job: 'job1' }) };
    }
    if (url === '/live/job/job1') {
      state.jobCalls++;
      if (state.jobCalls < 2) {
        return { ok: true, json: async () => ({ status: 'running', percent: 50, frames: 5, total: 10, stage: 'deteksi' }) };
      }
      return { ok: true, json: async () => ({ status: 'done', percent: 100, frames: 10, total: 10, result: 'job1_result.mp4', result_url: '/results/job1_result.mp4' }) };
    }
    return { ok: false, status: 404, json: async () => ({ error: 'tidak ditemukan' }) };
  };

  window.eval(js);
  return { window, document, state, cam };
}

(async () => {
  // ---------- 1. kamera ----------
  {
    const { document, state, cam } = await makePage();
    const btn = document.getElementById('btn-cam');
    document.getElementById('opt-hz').value = '10';
    btn.click();
    await sleep(1300);
    const frames = state.requests.filter(r => r.url === '/live/frame');
    check('kamera: frame terkirim', frames.length >= 5 && frames.length <= 16, `${frames.length} frame dalam 1,3 dtk @10 fps`);
    check('kamera: request pertama tanpa sid, berikutnya memakai sid',
      !frames[0].body.has('sid') && frames[1].body.has('sid') && frames[1].body.get('sid') === 's1');
    check('kamera: HUD terisi', document.getElementById('hud-title').textContent === 'Jalur terdeteksi (kiri+kanan)'
      && document.getElementById('hud-title').className === 'pill ok'
      && document.getElementById('s-lat').textContent === '21 ms'
      && document.getElementById('s-span').textContent === '40% / 40%');
    check('kamera: overlay digambar di atas frame kamera',
      state.drawImage.length > 0 && state.drawImage.every(s => s === cam) && state.strokes >= 2 && state.fills >= 1);
    check('kamera: rasio canvas mengikuti kamera', document.getElementById('view').width === 640
      && document.getElementById('view').height === 360);
    check('kamera: tombol berubah', btn.textContent === 'Matikan kamera' && btn.classList.contains('danger'));

    btn.click();                       // matikan
    await sleep(200);
    const afterStop = state.requests.length;
    await sleep(500);
    check('kamera: berhenti total setelah dimatikan', state.requests.length === afterStop && btn.textContent === 'Nyalakan kamera');
    check('kamera: placeholder muncul lagi', !document.getElementById('placeholder').classList.contains('hidden'));

    const idx = state.requests.length;
    btn.click();                       // nyalakan lagi: sesi baru
    await sleep(300);
    const first = state.requests[idx];
    check('kamera: sesi baru tidak memakai sid lama', !!first && first.url === '/live/frame' && !first.body.has('sid'));
    btn.click();
    await sleep(150);
  }

  // ---------- 2. kamera berhenti sendiri di tengah loop ----------
  {
    const { document, state } = await makePage();
    const btn = document.getElementById('btn-cam');
    document.getElementById('opt-hz').value = '10';
    btn.click();
    await sleep(400);
    state.track.readyState = 'ended';
    await sleep(400);
    check('kamera: track ended -> berhenti + pesan', btn.textContent === 'Nyalakan kamera'
      && document.getElementById('alert').textContent.includes('Kamera berhenti mengirim frame'));
  }

  // ---------- 3. server menolak frame ----------
  {
    const { document, state } = await makePage();
    document.getElementById('opt-hz').value = '10';
    document.getElementById('btn-cam').click();
    state.frameMode = 'error';
    await sleep(900);
    check('galat: 3 penolakan -> alert', document.getElementById('alert').textContent.includes('Server menolak frame: boom'));
    document.getElementById('btn-cam').click();
  }

  // ---------- 4. dua loop tidak boleh tumpang tindih ----------
  {
    const { document, state } = await makePage();
    const btn = document.getElementById('btn-cam');
    document.getElementById('opt-hz').value = '10';
    btn.click();
    await sleep(60);
    document.getElementById('opt-device').dispatchEvent(new document.defaultView.Event('change'));  // ganti kamera
    await sleep(1500);
    const n = state.requests.filter(r => r.url === '/live/frame').length;
    check('loop: ganti kamera tidak menggandakan laju', n <= 22, `${n} frame dalam ±1,6 dtk @10 fps`);
    btn.click();
    await sleep(200);
  }

  // ---------- 5. mode file: gambar ----------
  {
    const { window, document, state } = await makePage();
    const input = document.getElementById('file-input');
    const file = new window.File(['abc'], 'jalan ками.jpg', { type: 'image/jpeg' });
    Object.defineProperty(input, 'files', { value: [file], configurable: true });
    input.dispatchEvent(new window.Event('change'));
    await sleep(400);
    const view = document.getElementById('view');
    check('gambar: dikirim ke /live/file', state.requests.some(r => r.url === '/live/file'));
    check('gambar: kanvas mengikuti ukuran gambar', view.width === 1280 && view.height === 720);
    check('gambar: gambar input dilukis di kanvas', state.images.length === 1 && state.drawImage.includes(state.images[0]));
    check('gambar: overlay + HUD', state.strokes >= 2 && document.getElementById('hud-title').textContent === 'Jalur terdeteksi (kiri+kanan)'
      && document.getElementById('s-span').textContent === '40% / 40%');
    check('gambar: pesan info', document.getElementById('alert').className === 'alert info'
      && document.getElementById('alert').textContent.startsWith('Gambar 1280×720'));
    check('gambar: panel video tersembunyi', document.getElementById('video-result').classList.contains('hidden'));

    // overlay dimatikan -> gambar tetap dilukis, garis tidak
    const before = state.strokes;
    document.getElementById('opt-overlay').checked = false;
    document.getElementById('opt-overlay').dispatchEvent(new window.Event('change'));
    check('gambar: matikan overlay hanya menghapus garis', state.strokes === before && state.drawImage.length > 0);
    document.getElementById('opt-overlay').checked = true;

    // kamera setelah mode file: sesi baru
    document.getElementById('btn-cam').click();
    await sleep(400);
    const frames = state.requests.filter(r => r.url === '/live/frame');
    check('gambar -> kamera: frame pertama tanpa sid', frames.length >= 1 && !frames[0].body.has('sid'));
    document.getElementById('btn-cam').click();
  }

  // ---------- 6. mode file: video ----------
  {
    const { window, document, state } = await makePage();
    const input = document.getElementById('file-input');
    const file = new window.File(['abc'], 'clip.mp4', { type: 'video/mp4' });
    Object.defineProperty(input, 'files', { value: [file], configurable: true });
    input.dispatchEvent(new window.Event('change'));
    await sleep(2600);
    check('video: job dipantau', state.jobCalls >= 2);
    check('video: hasil ditampilkan', document.getElementById('video-out').getAttribute('src') === '/results/job1_result.mp4'
      && !document.getElementById('video-out').classList.contains('hidden')
      && !document.getElementById('video-result').classList.contains('hidden')
      && document.getElementById('video-progress').textContent === 'Selesai.');
    check('video: alert dibersihkan', document.getElementById('alert').className === 'alert hidden');
  }

  // ---------- 7. mode file: galat ----------
  {
    const { window, document } = await makePage();
    const input = document.getElementById('file-input');
    const file = new window.File(['abc'], 'a.txt', { type: 'text/plain' });
    Object.defineProperty(input, 'files', { value: [file], configurable: true });
    input.dispatchEvent(new window.Event('change'));
    await sleep(300);
    check('galat: format ditolak -> pesan', document.getElementById('alert').textContent.startsWith('Gagal memproses berkas: format tidak didukung'));
  }

  console.log(failures ? `\n${failures} FAIL` : '\nSemua uji DOM lulus');
  process.exit(failures ? 1 : 0);
})();
