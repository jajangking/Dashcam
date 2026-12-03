#!/usr/bin/env python3
"""Aplikasi web unggah: gambar/video dashcam -> deteksi jalur (lane_v2).

  PORT=5000 python web_app.py

Job diproses di thread latar; halaman job auto-refresh sampai selesai.
State akhir job disimpan di results/<id>_job.json supaya halaman job tetap
bisa dibuka setelah server restart.
"""

import json
import os
import re
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2
from flask import Flask, jsonify, redirect, render_template_string, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from lane_detect import process_image, process_video

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"
SAMPLES_DIR = BASE_DIR / "samples"
for _d in (UPLOAD_DIR, RESULT_DIR):
    _d.mkdir(exist_ok=True)

ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = 300
KEEP_UPLOADS = 20
KEEP_RESULTS = 40

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

JOBS = {}
JOBS_LOCK = threading.Lock()
PROCESS_LOCK = threading.Semaphore(1)      # satu job diproses pada satu waktu

INDEX_HTML = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Prototipe Deteksi Jalan</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    .card { max-width: 900px; margin: 0 auto; background: #111827; padding: 20px; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,.3); }
    h1 { margin-top: 0; font-size: 1.5rem; }
    .row { margin: 12px 0; }
    input[type=file] { width: 100%; padding: 10px; background: #0b1220; color: #e2e8f0; border: 1px solid #334155; border-radius: 8px; }
    button { background: #2563eb; color: white; border: none; padding: 10px 16px; border-radius: 8px; cursor: pointer; font-size: 1rem; }
    button:hover { background: #1d4ed8; }
    .muted { color: #94a3b8; font-size: .95rem; }
    .error { color: #fecaca; background: #7f1d1d; padding: 10px; border-radius: 8px; }
    a { color: #93c5fd; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Prototipe Deteksi Jalan / Marka Jalur</h1>
    <p class="muted">Unggah gambar atau video dashcam. Setelah dikirim, halaman progres akan menampilkan status pemrosesan secara real-time.</p>
    {% if error %}<div class="error">{{ error }}</div>{% endif %}
    <form method="post" action="/process" enctype="multipart/form-data">
      <div class="row"><input type="file" name="file" accept="image/*,video/*" required></div>
      <div class="row"><button type="submit">Proses</button></div>
    </form>
    <p class="muted">Format: JPG/PNG/BMP/WebP atau MP4/AVI/MOV/MKV/WebM, maksimum {{ max_mb }} MB.</p>
    <p class="muted"><a href="/tests">Lihat contoh uji (input vs hasil) →</a></p>
  </div>
</body>
</html>
"""

JOB_HTML = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  {% if auto_refresh %}<meta http-equiv="refresh" content="3">{% endif %}
  <title>Status Proses - Deteksi Jalan</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    .card { max-width: 900px; margin: 0 auto; background: #111827; padding: 20px; border-radius: 12px; box-shadow: 0 10px 30px rgba(0,0,0,.3); }
    h1 { margin-top: 0; font-size: 1.4rem; }
    .muted { color: #94a3b8; font-size: .95rem; }
    .bar-wrap { width: 100%; height: 18px; background: #1f2937; border-radius: 999px; overflow: hidden; margin: 10px 0; border: 1px solid #334155; }
    .bar { height: 100%; width: 0%; background: linear-gradient(90deg, #2563eb, #22c55e); transition: width .3s ease; }
    .stat { display: grid; grid-template-columns: 160px 1fr; gap: 6px 12px; margin: 12px 0; }
    .k { color: #94a3b8; }
    .log { background: #0b1220; border: 1px solid #334155; border-radius: 8px; padding: 10px; max-height: 260px; overflow: auto; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 13px; white-space: pre-wrap; }
    .error { color: #fecaca; background: #7f1d1d; padding: 10px; border-radius: 8px; margin: 10px 0; }
    .ok { color: #bbf7d0; }
    img, video { max-width: 100%; border-radius: 8px; margin-top: 12px; background: #000; }
    a { color: #93c5fd; }
    button { background: #334155; color: white; border: none; padding: 8px 12px; border-radius: 8px; cursor: pointer; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Status Pemrosesan</h1>
    <p class="muted">Job ID: <code>{{ job_id }}</code> · <a href="/">Unggah file lain</a></p>

    <div class="bar-wrap"><div class="bar" style="width: {{ bar_pct }}%"></div></div>
    <div class="stat">
      <div class="k">Status</div><div><b>{{ status }}</b></div>
      <div class="k">Tahap</div><div>{{ stage }}</div>
      <div class="k">Progres</div><div>{{ progress_text }}</div>
      <div class="k">Kecepatan</div><div>{{ speed_text }}</div>
      <div class="k">Waktu berjalan</div><div>{{ elapsed_text }}</div>
      <div class="k">File</div><div>{{ filename }}</div>
      <div class="k">Info halaman</div><div class="muted">{{ ui_info }}</div>
    </div>

    {% if stats_rows %}
    <h3>Stabilitas &amp; cakupan garis</h3>
    <div class="stat">
      {% for k, v in stats_rows %}<div class="k">{{ k }}</div><div>{{ v }}</div>{% endfor %}
    </div>
    <p class="muted">Goyangan = median pergeseran posisi garis bawah antar frame. Makin kecil makin stabil (di bawah ~2 px/frame sudah halus).</p>
    {% endif %}

    {% if error %}<div class="error">{{ error }}</div>{% endif %}

    <h3>Log proses</h3>
    <div class="log">{{ log_text }}</div>

    {% if result_url %}
      <h3 class="ok">Hasil selesai</h3>
      {% if kind == 'image' %}
        <img src="{{ result_url }}" alt="Hasil deteksi">
        {% if result_mask_url %}
          <h3>Masker deteksi</h3>
          <p class="muted">Area yang dianggap marka (putih/kuning terang di dalam ROI). Kalau garis terlihat aneh, biasanya karena masker ini ikut menangkap objek lain (dinding, mobil, bayangan terang).</p>
          <img src="{{ result_mask_url }}" alt="Masker deteksi">
        {% endif %}
      {% else %}
        <video controls preload="metadata" src="{{ result_url }}"></video>
      {% endif %}
      <p><a href="{{ result_url }}" download>Unduh hasil</a> · <a href="{{ result_url }}" target="_blank" rel="noopener">Buka file</a></p>
    {% endif %}

    <p class="muted" style="margin-top:16px;">
      <a href="{{ url_for('job_page', job_id=job_id) }}">Refresh sekarang</a>
      {% if auto_refresh %}· halaman ini auto-refresh tiap 3 detik{% endif %}
    </p>
  </div>
</body>
</html>
"""

TESTS_HTML = """
<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  {% if running %}<meta http-equiv="refresh" content="3">{% endif %}
  <title>Contoh Uji Deteksi Jalur</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }
    .wrap { max-width: 1100px; margin: 0 auto; }
    .card { background: #111827; padding: 16px; border-radius: 12px; margin-bottom: 18px; }
    h1 { font-size: 1.4rem; }
    h2 { font-size: 1.05rem; margin: 0 0 10px; }
    .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
    .grid3 { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 10px; }
    @media (max-width: 700px) { .grid, .grid3 { grid-template-columns: 1fr; } }
    img, video { width: 100%; border-radius: 8px; background: #000; }
    .cap { font-size: .82rem; color: #94a3b8; margin-bottom: 4px; }
    a { color: #93c5fd; }
    button { background: #2563eb; color: white; border: none; padding: 9px 14px; border-radius: 8px; cursor: pointer; font-size: .95rem; }
    button[disabled] { background: #334155; cursor: not-allowed; }
    .bar-wrap { width: 100%; height: 10px; background: #1f2937; border-radius: 999px; overflow: hidden; margin: 10px 0; }
    .bar { height: 100%; width: 0%; background: linear-gradient(90deg, #2563eb, #22c55e); }
    .error { color: #fecaca; background: #7f1d1d; padding: 10px; border-radius: 8px; margin: 10px 0; }
  </style>
</head>
<body>
<div class="wrap">
  <h1>Contoh Uji Deteksi Jalur</h1>
  <p class="muted">Input sintetis dari <code>make_tests.py</code> (samples/) dan hasil deteksi. <a href="/">← kembali</a></p>

  <div class="card">
    <form method="post" action="/tests/run" style="margin:0">
      <button type="submit" {% if running %}disabled{% endif %}>
        {% if running %}Sedang memproses…{% else %}Proses semua contoh{% endif %}
      </button>
      <span class="cap" style="margin-left:10px">
        {% if run.status == 'running' %}{{ run.done }}/{{ run.total }} — {{ run.current }}
        {% elif run.status == 'done' %}Selesai ({{ run.total }} berkas).
        {% elif run.status == 'error' %}Gagal: {{ run.error }}
        {% else %}Belum ada hasil: tekan tombol untuk memproses {{ n_images }} gambar + {{ n_videos }} video.
        {% endif %}
      </span>
    </form>
    {% if running %}<div class="bar-wrap"><div class="bar" style="width: {{ run_pct }}%"></div></div>{% endif %}
  </div>

  {% for it in items %}
  <div class="card">
    <h2>{{ it.name }}</h2>
    <div class="grid3">
      <div>
        <div class="cap">INPUT</div>
        <img src="{{ it.src }}" alt="input" loading="lazy">
      </div>
      <div>
        <div class="cap">HASIL DETEKSI</div>
        {% if it.out %}<img src="{{ it.out }}" alt="hasil" loading="lazy">{% else %}<div class="cap">belum diproses</div>{% endif %}
      </div>
      <div>
        <div class="cap">MASKER MARKA</div>
        {% if it.mask %}<img src="{{ it.mask }}" alt="masker" loading="lazy">{% else %}<div class="cap">belum diproses</div>{% endif %}
      </div>
    </div>
  </div>
  {% endfor %}

  {% for v in videos %}
  <div class="card">
    <h2>{{ v.name }}</h2>
    <div class="cap">HASIL VIDEO</div>
    {% if v.out %}<video controls preload="metadata" src="{{ v.out }}"></video>{% else %}<div class="cap">belum diproses</div>{% endif %}
  </div>
  {% endfor %}
</div>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# state job
# ---------------------------------------------------------------------------
PUBLIC_FIELDS = (
    "id", "status", "stage", "kind", "filename", "percent",
    "processed_frames", "total_frames", "fps", "elapsed_sec", "error",
)


def _log(job_id, msg):
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job["logs"].append(line)
        if len(job["logs"]) > 400:
            job["logs"] = job["logs"][-400:]
        job["stage"] = msg


def _set(job_id, **kw):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job.update(kw)


def _job_file(job_id):
    return RESULT_DIR / f"{job_id}_job.json"


def _save_job(job_id):
    """Simpan state job ke disk (dipanggil saat job selesai/gagal)."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        data = dict(job)
        data.pop("_in", None)
        data["logs"] = list(job.get("logs") or [])[-120:]
    if data.get("status") not in ("done", "error"):
        return
    try:
        tmp = _job_file(job_id).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(data, default=str), encoding="utf-8")
        tmp.replace(_job_file(job_id))
    except OSError:
        pass


def _get_job(job_id):
    """Job dari memori, atau dari disk kalau server sudah restart."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            return dict(job)
    path = _job_file(job_id)
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
    return None


_RESULT_FILE_RE = re.compile(r"^([0-9a-f]{12})_(?:result\.\w+|mask\.jpg)$")
_JSON_SUFFIX = "_job.json"


def _prune_old_files(keep=None):
    """Buang job lama (memori + disk) dan unggahan lama supaya RAM/disk tidak penuh.

    Berkas hasil satu job (<id>_result.*, <id>_mask.jpg, <id>_job.json) selalu
    dibuang bersamaan, supaya halaman job tidak menunjuk file yang sudah hilang.
    Job yang sedang berjalan dan job `keep` (yang baru selesai) tidak pernah dibuang.
    """
    with JOBS_LOCK:
        finished = sorted(
            (j for j in JOBS.values() if j.get("status") in ("done", "error")),
            key=lambda j: j.get("created_at", 0),
        )
        for job in finished[: max(0, len(finished) - KEEP_RESULTS)]:
            if job.get("id") != keep:
                JOBS.pop(job["id"], None)
        live_ids = set(JOBS)
        busy_uploads = {j.get("_in") for j in JOBS.values() if j.get("status") in ("queued", "running")}
    try:
        job_files = sorted(RESULT_DIR.glob(f"*{_JSON_SUFFIX}"), key=lambda p: p.stat().st_mtime, reverse=True)
        kept = job_files[:KEEP_RESULTS]
        for jf in job_files[KEEP_RESULTS:]:
            if jf.name[: -len(_JSON_SUFFIX)] not in live_ids:
                jf.unlink(missing_ok=True)
        if len(kept) == KEEP_RESULTS:      # baru ada tekanan ruang: buang yang lebih tua dari job tertua yang disimpan
            cutoff = kept[-1].stat().st_mtime
            known = live_ids | {p.name[: -len(_JSON_SUFFIX)] for p in kept}
            for p in RESULT_DIR.iterdir():
                m = _RESULT_FILE_RE.match(p.name)
                if m and m.group(1) not in known and p.stat().st_mtime < cutoff:
                    p.unlink(missing_ok=True)
        files = sorted(UPLOAD_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for old in files[KEEP_UPLOADS:]:
            if old.name not in busy_uploads:
                old.unlink(missing_ok=True)
    except OSError:
        pass


def process_job(job_id, in_path, out_path, kind, orig_name):
    started = time.time()
    _set(job_id, status="queued", started_at=started)
    _log(job_id, f"Mulai memproses: {orig_name} ({kind})")
    try:
        if not PROCESS_LOCK.acquire(blocking=False):
            _log(job_id, "Menunggu giliran (ada job lain yang sedang diproses)")
            PROCESS_LOCK.acquire()
        try:
            _set(job_id, status="running", started_at=time.time())
            _run_job(job_id, in_path, out_path, kind, orig_name)
        finally:
            PROCESS_LOCK.release()
        elapsed = time.time() - started
        _set(job_id, status="done", percent=100.0, elapsed_sec=elapsed, finished_at=time.time())
        _log(job_id, f"Job selesai dalam {elapsed:.1f} detik")
        _set(job_id, stage="Selesai")
    except Exception as e:
        tb = traceback.format_exc(limit=3)
        elapsed = time.time() - started
        _set(job_id, status="error", error=str(e), elapsed_sec=elapsed)
        _log(job_id, f"ERROR: {e}")
        _log(job_id, tb.strip())
        _set(job_id, stage="Gagal")
    finally:
        try:
            _log(job_id, f"File asli disimpan untuk pengujian ulang: {in_path.name}")
        except Exception:
            pass
        _save_job(job_id)
        _prune_old_files(keep=job_id)


def _run_job(job_id, in_path, out_path, kind, orig_name):
    started = time.time()
    if kind == "image":
        _log(job_id, "Membaca dan mendeteksi jalur pada gambar")
        mask_out = RESULT_DIR / f"{job_id}_mask.jpg"
        process_image(str(in_path), str(out_path), mask_path=str(mask_out))
        _log(job_id, "Gambar hasil disimpan")
        if mask_out.exists():
            _set(job_id, result_mask=mask_out.name)
            _log(job_id, "Gambar debug masker disimpan (lihat di bawah)")
        _set(job_id, processed_frames=1, total_frames=1, percent=100.0)
        _log(job_id, "Selesai")
        return

    cap = cv2.VideoCapture(str(in_path))
    if not cap.isOpened():
        raise RuntimeError("Gagal membuka video.")
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    _log(job_id, f"Info video: {w}x{h}, fps={fps_in:.2f}, total_frame={total or 'tidak diketahui'}")
    _set(job_id, total_frames=total)

    def cb(frames, total_frames):
        now = time.time()
        elapsed = now - started
        avg_fps = (frames / elapsed) if elapsed > 0 else 0
        pct = (frames / total_frames * 100.0) if total_frames else 0.0
        _set(job_id, processed_frames=frames, total_frames=total_frames, percent=pct, fps=avg_fps)
        if frames == 1 or frames % 30 == 0 or (total_frames and frames >= total_frames):
            if total_frames:
                _log(job_id, f"Memproses frame {frames}/{total_frames} ({pct:.1f}%) · {avg_fps:.2f} fps")
            else:
                _log(job_id, f"Memproses frame {frames} · {avg_fps:.2f} fps")

    _log(job_id, "Memulai deteksi jalur per-frame")
    stats = {}
    process_video(
        str(in_path),
        str(out_path),
        show=False,
        progress_cb=cb,
        status_cb=lambda m: _log(job_id, m),
        stats_out=stats,
    )
    _log(job_id, "Output video selesai")
    if stats:
        _set(job_id, stats=stats)
        jl = stats.get("left_jitter_px")
        jr = stats.get("right_jitter_px")
        _log(
            job_id,
            "Stabilitas garis (median geser per frame): "
            f"kiri {('%.2f px' % jl) if jl is not None else '-'} · "
            f"kanan {('%.2f px' % jr) if jr is not None else '-'}",
        )
        _log(
            job_id,
            "Terdeteksi: kiri %d%% (%d%% estimasi) · kanan %d%% (%d%% estimasi)"
            % (
                round(100 * stats.get("left_frames", 0) / max(1, stats.get("frames", 1))),
                round(100 * stats.get("left_est", 0) / max(1, stats.get("frames", 1))),
                round(100 * stats.get("right_frames", 0) / max(1, stats.get("frames", 1))),
                round(100 * stats.get("right_est", 0) / max(1, stats.get("frames", 1))),
            ),
        )


# ---------------------------------------------------------------------------
# rute
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def index():
    error = request.args.get("error")
    return render_template_string(INDEX_HTML, error=error, max_mb=MAX_UPLOAD_MB)


def _upload_name(filename):
    """(stem aman, ekstensi) — ekstensi diambil dari nama ASLI, karena
    secure_filename bisa menghapus seluruh nama (mis. nama non-Latin)."""
    ext = Path(filename).suffix.lower()
    stem = secure_filename(Path(filename).stem)[:60]
    return stem or "berkas", ext


@app.route("/process", methods=["POST"])
def process():
    f = request.files.get("file")
    if not f or not f.filename:
        return redirect(url_for("index", error="File tidak dipilih."))
    stem, ext = _upload_name(f.filename)
    if ext in ALLOWED_IMAGE:
        kind = "image"
        out_name = "result.jpg"
    elif ext in ALLOWED_VIDEO:
        kind = "video"
        out_name = "result.mp4"
    else:
        return redirect(url_for("index", error=f"Format tidak didukung: {ext or '(tanpa ekstensi)'}"))

    job_id = uuid.uuid4().hex[:12]
    in_path = UPLOAD_DIR / f"{job_id}_{stem}{ext}"
    out_path = RESULT_DIR / f"{job_id}_{out_name}"
    try:
        f.save(in_path)
    except OSError as e:
        return redirect(url_for("index", error=f"Gagal menyimpan unggahan: {e}"))

    job = {
        "id": job_id,
        "_in": in_path.name,          # nama unggahan (internal; tidak ikut /status)
        "status": "queued",
        "stage": "Menunggu antrean",
        "filename": f.filename,
        "kind": kind,
        "result": out_path.name,
        "percent": 0.0,
        "processed_frames": 0,
        "total_frames": 0,
        "fps": 0.0,
        "logs": [],
        "error": None,
        "created_at": time.time(),
        "started_at": None,
        "elapsed_sec": 0.0,
    }
    with JOBS_LOCK:
        JOBS[job_id] = job
    _log(job_id, "File diterima, job dibuat")

    t = threading.Thread(target=process_job, args=(job_id, in_path, out_path, kind, f.filename), daemon=True)
    t.start()
    return redirect(url_for("job_page", job_id=job_id))


@app.route("/job/<job_id>")
def job_page(job_id):
    data = _get_job(job_id)
    if not data:
        return redirect(url_for("index", error="Job tidak ditemukan."))

    status = data.get("status") or "-"
    pct = float(data.get("percent") or 0.0)
    pct = max(0.0, min(100.0, pct))

    elapsed = float(data.get("elapsed_sec") or 0.0)
    if status in ("queued", "running") and data.get("started_at"):
        elapsed = time.time() - float(data["started_at"])

    pf = int(data.get("processed_frames") or 0)
    tf = int(data.get("total_frames") or 0)

    progress_text = f"{pct:.1f}%"
    if tf:
        progress_text += f" ({pf}/{tf} frame)"
    elif pf:
        progress_text += f" ({pf} frame)"

    logs = data.get("logs") or []
    log_text = "\n".join(logs) if logs else "Belum ada log."

    try:
        speed = float(data.get("fps") or 0.0)
    except (TypeError, ValueError):
        speed = 0.0

    result_url = None
    if status == "done" and data.get("result"):
        result_url = url_for("serve_result", filename=data["result"])
    result_mask_url = None
    if status == "done" and data.get("result_mask"):
        result_mask_url = url_for("serve_result", filename=data["result_mask"])

    stats_rows = []
    st = data.get("stats") or {}
    if st:
        def _px(v):
            return f"{v:.2f} px/frame" if isinstance(v, (int, float)) else "-"
        frames = max(1, int(st.get("frames") or 1))
        for key, label in (("left", "kiri"), ("right", "kanan")):
            j = st.get(key + "_jitter_px")
            if j is not None:
                stats_rows.append((f"Goyangan garis {label}", _px(j)))
            fr = int(st.get(key + "_frames") or 0)
            es = int(st.get(key + "_est") or 0)
            if fr:
                stats_rows.append(
                    (
                        f"Cakupan {label}",
                        f"{100 * fr / frames:.0f}% frame" + (f" (dari itu {100 * es / frames:.0f}% estimasi)" if es else ""),
                    )
                )
            q = st.get(key + "_quality")
            if q is not None:
                stats_rows.append((f"Kualitas {label}", f"{float(q):.2f}"))

    return render_template_string(
        JOB_HTML,
        job_id=job_id,
        status=status,
        stage=data.get("stage") or "-",
        bar_pct=f"{pct:.1f}",
        progress_text=progress_text,
        speed_text=(f"{speed:.2f} frame/detik" if speed > 0 else "-"),
        elapsed_text=(f"{int(elapsed // 60)}:{int(elapsed) % 60:02d}" if elapsed > 0 else "-"),
        filename=data.get("filename") or "-",
        ui_info=f"dirender server pada {time.strftime('%H:%M:%S')}",
        error=data.get("error"),
        log_text=log_text,
        result_url=result_url,
        result_mask_url=result_mask_url,
        kind=data.get("kind"),
        auto_refresh=(status in ("queued", "running")),
        stats_rows=stats_rows,
    )


@app.route("/status/<job_id>")
def job_status(job_id):
    """Status ringkas untuk polling (tanpa log, path server, atau traceback)."""
    data = _get_job(job_id)
    if not data:
        return jsonify({"error": "not found"}), 404
    if data.get("status") == "running" and data.get("started_at"):
        data["elapsed_sec"] = time.time() - data["started_at"]
    out = {k: data.get(k) for k in PUBLIC_FIELDS}
    if out.get("status") == "done" and data.get("result"):
        out["result_url"] = url_for("serve_result", filename=data["result"])
    return jsonify(out)


@app.route("/results/<path:filename>")
def serve_result(filename):
    return send_from_directory(RESULT_DIR, filename, as_attachment=False)


@app.route("/samples/<path:filename>")
def serve_sample(filename):
    return send_from_directory(SAMPLES_DIR, filename, as_attachment=False)


# ---------------------------------------------------------------------------
# contoh uji: proses semua berkas di samples/
# ---------------------------------------------------------------------------
TESTS_RUN = {"status": "idle", "current": "", "done": 0, "total": 0, "error": None}
TESTS_LOCK = threading.Lock()


def _run_samples():
    import make_tests

    try:
        images = sorted(SAMPLES_DIR.glob("*.jpg"))
        videos = sorted(SAMPLES_DIR.glob("*.mp4"))
        with TESTS_LOCK:
            TESTS_RUN.update(status="running", done=0, total=len(images) + len(videos),
                             current="", error=None)

        def progress(done, total, name):
            with TESTS_LOCK:
                TESTS_RUN.update(done=done, total=total, current=name)

        make_tests.run_all(images, videos, out_dir=RESULT_DIR, progress_cb=progress)
        with TESTS_LOCK:
            TESTS_RUN.update(status="done", current="")
    except Exception as e:
        with TESTS_LOCK:
            TESTS_RUN.update(status="error", error=str(e))


@app.route("/tests")
def tests_page():
    items = []
    for s in sorted(SAMPLES_DIR.glob("*.jpg")):
        r = RESULT_DIR / f"test_{s.stem}.jpg"
        m = RESULT_DIR / f"test_{s.stem}_mask.jpg"
        items.append({
            "name": s.stem.replace("case_", "").replace("_", " "),
            "src": url_for("serve_sample", filename=s.name),
            "out": (url_for("serve_result", filename=r.name) if r.exists() else None),
            "mask": (url_for("serve_result", filename=m.name) if m.exists() else None),
        })

    videos = []
    for v in sorted(SAMPLES_DIR.glob("*.mp4")):
        r = RESULT_DIR / f"test_{v.stem}.mp4"
        videos.append({
            "name": v.stem.replace("case_", "").replace("_", " "),
            "out": (url_for("serve_result", filename=r.name) if r.exists() else None),
        })

    with TESTS_LOCK:
        run = dict(TESTS_RUN)
    total = max(1, int(run.get("total") or 0))
    return render_template_string(
        TESTS_HTML,
        items=items,
        videos=videos,
        run=run,
        running=(run["status"] == "running"),
        run_pct=f"{100.0 * run['done'] / total:.1f}",
        n_images=len(items),
        n_videos=len(videos),
    )


@app.route("/tests/run", methods=["POST"])
def tests_run():
    with TESTS_LOCK:
        if TESTS_RUN["status"] == "running":
            return redirect(url_for("tests_page"))
        TESTS_RUN.update(status="running", done=0, total=0, current="", error=None)
    threading.Thread(target=_run_samples, daemon=True).start()
    return redirect(url_for("tests_page"))


@app.route("/tests/status")
def tests_status():
    with TESTS_LOCK:
        return jsonify(dict(TESTS_RUN))


# ---------------------------------------------------------------------------
# error
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def _404(_):
    return redirect(url_for("index", error="Halaman tidak ditemukan."))


@app.errorhandler(413)
def _413(_):
    return redirect(url_for("index", error=f"File terlalu besar (maksimum {MAX_UPLOAD_MB} MB)."))


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
