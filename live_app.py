#!/usr/bin/env python3
"""
Mode LIVE: deteksi jalur real-time dari kamera (webcam HP / USB / dashcam).

Cara kerja:
  Browser mengambil frame dari kamera (getUserMedia), mengirim JPEG kecil ke
  /live/frame, server mengembalikan koordinat kurva + angka TANPA mengirim balik
  gambar (jauh lebih hemat kuota daripada streaming video).

Catatan penting:
  - getUserMedia HANYA jalan di secure context (https:// atau http://localhost).
    Membuka http://<ip-hp>:5001 dari HP lain TIDAK akan memunculkan izin kamera.
  - Kalau kamera gagal, halaman tetap berguna: ada "Mode file" untuk menguji
    frame gambar/video lewat pipeline yang sama.

Pakai:
  PORT=5001 python -u live_app.py
"""

import os
import re
import shutil
import threading
import time
import uuid
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from werkzeug.utils import secure_filename

from lane_detect import encoded_size, process_video, read_image
from lane_v2 import LaneDetector

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
RESULT_DIR = BASE_DIR / "results"
UPLOAD_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)

ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_MB = 300
MAX_FRAME_BYTES = 4 * 1024 * 1024      # frame kamera: kecil saja, tolak yang aneh
MAX_FRAME_PIXELS = 16 * 1024 * 1024    # tahan "JPEG bomb" (4 MB bisa jadi 100 MP)
TARGET_WIDTH = 640                     # sisi kamera di-resize ke lebar ini
KEEP_UPLOADS = 20
KEEP_JOBS = 40

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

# ---------- sesi deteksi ----------
# Satu LaneDetector per klien: detektor menyimpan state antar-frame
# (koefisien sebelumnya, kualitas, lebar jalur). Kalau dipakai bersama,
# dua orang yang membuka halaman akan saling merusak smooth-nya.
SESSIONS = {}
SESSIONS_LOCK = threading.Lock()
SESSION_TTL = 15 * 60          # detik tanpa frame -> sesi dibuang
MAX_SESSIONS = 32              # cegah kebocoran memori
SID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _prune_sessions():
    now = time.time()
    with SESSIONS_LOCK:
        for sid, sess in list(SESSIONS.items()):
            if now - sess["last_seen"] > SESSION_TTL:
                SESSIONS.pop(sid, None)


def _get_session(sid):
    with SESSIONS_LOCK:
        sess = SESSIONS.get(sid)
        if sess is None:
            # Kalau penuh, usir sesi yang paling lama tidak dipakai — bukan
            # menolak pengguna baru. Sesi lama biasanya sudah mati (tab ditutup)
            # tapi belum lewat TTL.
            if len(SESSIONS) >= MAX_SESSIONS:
                oldest = sorted(SESSIONS.items(), key=lambda kv: kv[1]["last_seen"])
                for old_sid, _ in oldest[: len(SESSIONS) - MAX_SESSIONS + 1]:
                    SESSIONS.pop(old_sid, None)
            sess = {"det": LaneDetector(), "last_seen": time.time(), "frames": 0}
            SESSIONS[sid] = sess
        sess["last_seen"] = time.time()
        sess["frames"] += 1
        return sess


def _decode_frame(raw):
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return None
    h, w = frame.shape[:2]
    if w * h > MAX_FRAME_PIXELS:
        return None
    if w > TARGET_WIDTH * 1.5:            # klien nakal / resolusi besar
        scale = TARGET_WIDTH / float(w)
        frame = cv2.resize(frame, (TARGET_WIDTH, max(2, int(h * scale))), interpolation=cv2.INTER_AREA)
    return frame


def _curve_points(coeff, h, w, steps=32):
    if coeff is None:
        return None
    ys = np.linspace(h - 1, h * 0.60, steps)
    xs = [float(np.polyval(coeff, y / float(h))) for y in ys]
    pts = [[round(x, 1), round(float(y), 1)] for x, y in zip(xs, ys) if -0.2 * w <= x <= 1.2 * w]
    return pts or None


def _payload(sid, det, info, h, w, t0):
    return {
        "sid": sid,
        "w": w,
        "h": h,
        "left": _curve_points(det.left_draw, h, w),
        "right": _curve_points(det.right_draw, h, w),
        "left_estimated": bool(info["left_estimated"]),
        "right_estimated": bool(info["right_estimated"]),
        "status": _status_text(info),
        "title": _title_text(info),
        "offset_pct": info["offset_pct"],
        "turn": info["turn"],
        "left_quality": info["left_quality"],
        "right_quality": info["right_quality"],
        "left_span_pct": info["left_span_pct"],
        "right_span_pct": info["right_span_pct"],
        "server_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


@app.route("/")
def index():
    return render_template(
        "live.html",
        target_width=TARGET_WIDTH,
        has_ffmpeg=bool(shutil.which("ffmpeg")),
        max_mb=MAX_UPLOAD_MB,
    )


# ---------- endpoint kamera ----------
@app.route("/live/frame", methods=["POST"])
def live_frame():
    _prune_sessions()
    sid = (request.form.get("sid") or request.headers.get("X-Session-Id") or "").strip()
    if not SID_RE.match(sid):
        sid = uuid.uuid4().hex
    if "frame" not in request.files:
        return jsonify({"error": "field 'frame' tidak ada"}), 400
    raw = request.files["frame"].read(MAX_FRAME_BYTES + 1)
    if not raw:
        return jsonify({"error": "frame kosong"}), 400
    if len(raw) > MAX_FRAME_BYTES:
        return jsonify({"error": "frame terlalu besar"}), 413
    size = encoded_size(raw)          # tolak dimensi raksasa sebelum di-decode
    if size and size[0] * size[1] > MAX_FRAME_PIXELS:
        return jsonify({"error": f"frame terlalu besar: {size[0]}x{size[1]}"}), 413

    t0 = time.perf_counter()
    frame = _decode_frame(raw)
    if frame is None:
        return jsonify({"error": "frame tidak bisa dibaca sebagai gambar"}), 400

    sess = _get_session(sid)
    det = sess["det"]
    try:
        _, info = det.process(frame)
    except Exception as e:                      # jangan biarkan 1 frame jelek mematikan live
        return jsonify({"error": f"gagal memproses frame: {e}"}), 500

    h, w = frame.shape[:2]
    return jsonify(_payload(sid, det, info, h, w, t0))


def _title_text(info):
    ld, rd = info["left"], info["right"]
    le, re_ = info["left_estimated"], info["right_estimated"]
    if ld and rd and not le and not re_:
        return "Jalur terdeteksi (kiri+kanan)"
    if (ld and re_) or (rd and le):
        return "Jalur terdeteksi (satu sisi estimasi)"
    if ld or rd:
        return "Sebagian jalur"
    if info["left_stale"] or info["right_stale"]:
        return "Marka tidak terlihat"
    return "Jalur tidak terdeteksi"


def _status_text(info):
    parts = []
    if info["offset_pct"] is not None:
        side = "kiri" if info["offset_pct"] < 0 else "kanan"
        parts.append(f"offset {abs(info['offset_pct']):.1f}% ke {side}")
    if info["turn"]:
        parts.append(f"tikungan {info['turn']}")
    return " · ".join(parts)


# ---------- mode file (cadangan kalau kamera diblokir) ----------
JOBS = {}
JOBS_LOCK = threading.Lock()
PROCESS_LOCK = threading.Semaphore(1)          # satu video diproses pada satu waktu


def _set_job(job_id, **kw):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job:
            job.update(kw)


def _prune_jobs(keep=None):
    """Buang job lama beserta berkas unggahan/hasilnya.

    Job yang masih berjalan/menunggu dan job `keep` (yang baru selesai) tidak
    pernah dibuang, jadi hasil yang sedang diambil klien tidak ikut hilang.
    """
    try:
        with JOBS_LOCK:
            finished = sorted(
                (j for j in JOBS.values() if j.get("status") in ("done", "error")),
                key=lambda j: j.get("created_at", 0),
            )
            for job in finished[: max(0, len(finished) - KEEP_JOBS)]:
                if job.get("id") != keep:
                    JOBS.pop(job["id"], None)
                    for key in ("in_path", "out_path"):
                        p = job.get(key)
                        if p:
                            Path(p).unlink(missing_ok=True)
            busy = {j.get("in_path") for j in JOBS.values() if j.get("status") in ("queued", "running")}
        files = sorted(UPLOAD_DIR.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        for f in files[KEEP_UPLOADS:]:
            if str(f) not in busy:
                f.unlink(missing_ok=True)
    except OSError:
        pass


def _run_job(job_id, in_path, out_path):
    try:
        PROCESS_LOCK.acquire()
        _set_job(job_id, status="running", started_at=time.time())
        stats = {}
        process_video(
            str(in_path), str(out_path),
            progress_cb=lambda f, t: _set_job(
                job_id, frames=f, total=t,
                percent=(100.0 * f / t) if t else 0.0),
            status_cb=lambda m: _set_job(job_id, stage=m),
            stats_out=stats,
        )
        _set_job(job_id, status="done", percent=100.0, stats=stats,
                 result=Path(out_path).name, finished_at=time.time())
    except Exception as e:
        _set_job(job_id, status="error", error=str(e), finished_at=time.time())
    finally:
        PROCESS_LOCK.release()
        _prune_jobs(keep=job_id)


@app.route("/live/file", methods=["POST"])
def live_file():
    f = request.files.get("file")
    if not f or not f.filename:
        return jsonify({"error": "file tidak dipilih"}), 400
    ext = Path(f.filename).suffix.lower()          # ambil dari nama ASLI (nama non-Latin tetap jalan)
    if ext not in ALLOWED_IMAGE | ALLOWED_VIDEO:
        return jsonify({"error": f"format tidak didukung: {ext or '(tanpa ekstensi)'}"}), 400
    stem = secure_filename(Path(f.filename).stem)[:40] or "berkas"
    job_id = uuid.uuid4().hex[:12]
    in_path = UPLOAD_DIR / f"{job_id}_{stem}{ext}"

    if ext in ALLOWED_IMAGE:
        try:
            f.save(in_path)
            try:
                frame = read_image(in_path)
            except ValueError as e:
                return jsonify({"error": str(e)}), 400
            if frame is None:
                return jsonify({"error": "gambar tidak bisa dibaca"}), 400
            t0 = time.perf_counter()
            det = LaneDetector()
            _, info = det.process(frame)
            h, w = frame.shape[:2]
            return jsonify({"kind": "image", **_payload(job_id, det, info, h, w, t0)})
        except Exception as e:
            return jsonify({"error": f"gagal memproses gambar: {e}"}), 500
        finally:
            in_path.unlink(missing_ok=True)

    try:
        f.save(in_path)
    except OSError as e:
        in_path.unlink(missing_ok=True)
        return jsonify({"error": f"gagal menyimpan berkas: {e}"}), 500
    out_path = RESULT_DIR / f"{job_id}_result.mp4"
    with JOBS_LOCK:
        JOBS[job_id] = {"id": job_id, "status": "queued", "percent": 0.0, "frames": 0, "total": 0,
                        "stage": "menunggu", "error": None, "result": None,
                        "created_at": time.time(),
                        "in_path": str(in_path), "out_path": str(out_path)}
    threading.Thread(target=_run_job, args=(job_id, in_path, out_path), daemon=True).start()
    return jsonify({"kind": "video", "job": job_id})


@app.route("/live/job/<job_id>")
def live_job(job_id):
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        data = dict(job) if job else None
    if data is None:
        return jsonify({"error": "job tidak ditemukan"}), 404
    data.pop("in_path", None)
    data.pop("out_path", None)
    if data.get("status") == "done" and data.get("result"):
        data["result_url"] = url_for("serve_result", filename=data["result"])
    return jsonify(data)


@app.route("/results/<path:filename>")
def serve_result(filename):
    return send_from_directory(RESULT_DIR, filename, as_attachment=False)


@app.errorhandler(404)
def _404(_):
    return jsonify({"error": "tidak ditemukan"}), 404


@app.errorhandler(413)
def _413(_):
    return jsonify({"error": f"file terlalu besar (maks {MAX_UPLOAD_MB} MB)"}), 413


@app.errorhandler(500)
def _500(_):
    return jsonify({"error": "kesalahan server"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    app.run(host="0.0.0.0", port=port, debug=False, threaded=True)
