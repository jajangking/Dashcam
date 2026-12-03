#!/usr/bin/env python3
"""
Pemrosesan gambar/video dashcam dengan detektor jalur (lane_v2.LaneDetector).

Metode utama: masker warna + pencarian jendela + fit kurva robust dengan
filter temporal (lihat lane_v2.py). Metode lama (Canny + Hough) masih ada
sebagai baseline pembanding dan hanya dipakai kalau diminta secara eksplisit
lewat --baseline.

Contoh pakai:
  python lane_detect.py --input input.mp4 --output output.mp4
  python lane_detect.py --image frame.jpg --output out.jpg
  python lane_detect.py --input input.mp4 --output out.mp4 --baseline
"""

import argparse
import struct
import math
import os
import shutil
import subprocess
import tempfile
from typing import Optional, Tuple

import cv2
import numpy as np


def region_of_interest(img: np.ndarray, vertices: np.ndarray) -> np.ndarray:
    mask = np.zeros_like(img)
    cv2.fillPoly(mask, vertices, 255)
    return cv2.bitwise_and(img, mask)


def _notify(cb, *args) -> None:
    """Panggil callback pelapor (progres/status); kegagalannya tidak boleh
    menghentikan pemrosesan."""
    if cb is None:
        return
    try:
        cb(*args)
    except Exception:
        pass


MAX_IMAGE_PIXELS = 64 * 1024 * 1024     # 8K (33 MP) masih boleh; "JPEG bomb" ditolak

_SOF_MARKERS = frozenset(
    (0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF)
)


def encoded_size(data) -> Optional[Tuple[int, int]]:
    """(lebar, tinggi) dari header JPEG/PNG tanpa men-decode; None kalau tidak dikenal.

    Dipakai untuk menolak gambar dengan dimensi raksasa sebelum OpenCV
    mengalokasikan ratusan MB untuk men-decode-nya.
    """
    data = bytes(data[:1 << 16])
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w, h = struct.unpack(">II", data[16:24])
        return int(w), int(h)
    if data[:2] != b"\xff\xd8":
        return None
    i, n = 2, len(data)
    while i + 3 < n:
        if data[i] != 0xFF:
            i += 1
            continue
        marker = data[i + 1]
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:      # tanpa payload
            i += 2
            continue
        if marker == 0xFF:                                         # byte pengisi
            i += 1
            continue
        seg_len = (data[i + 2] << 8) | data[i + 3]
        if marker in _SOF_MARKERS and i + 9 <= n:
            h = (data[i + 5] << 8) | data[i + 6]
            w = (data[i + 7] << 8) | data[i + 8]
            return int(w), int(h)
        if seg_len < 2:
            break
        i += 2 + seg_len
    return None


def read_image(path: str) -> Optional[np.ndarray]:
    """cv2.imread yang aman untuk path dengan karakter non-ASCII.

    Mengembalikan None kalau berkas tidak ada / tidak bisa dibaca, dan
    melempar ValueError kalau gambarnya terlalu besar (lihat MAX_IMAGE_PIXELS).
    """
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    size = encoded_size(data)
    if size and size[0] * size[1] > MAX_IMAGE_PIXELS:
        raise ValueError(f"Gambar terlalu besar: {size[0]}x{size[1]} piksel")
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def write_image(path: str, img: np.ndarray) -> bool:
    """cv2.imwrite yang aman untuk path dengan karakter non-ASCII."""
    ext = os.path.splitext(str(path))[1].lower() or ".jpg"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        return False
    try:
        buf.tofile(str(path))
    except OSError:
        return False
    return True


def average_lane_lines(
    lines: Optional[np.ndarray], width: int, height: int
) -> Tuple[Optional[Tuple[int, int, int, int]], Optional[Tuple[int, int, int, int]]]:
    left, right = [], []
    left_weights, right_weights = [], []
    if lines is None:
        return None, None

    for line in lines:
        x1, y1, x2, y2 = line.reshape(4)
        if x2 == x1:
            continue
        slope = (y2 - y1) / (x2 - x1)
        length = math.hypot(x2 - x1, y2 - y1)
        # Filter garis yang terlalu horizontal
        if abs(slope) < 0.3:
            continue
        if slope < 0:
            left.append((slope, y1 - slope * x1))
            left_weights.append(length)
        else:
            right.append((slope, y1 - slope * x1))
            right_weights.append(length)

    y_bottom = height
    y_top = int(height * 0.62)

    def avg(points, weights):
        if not points:
            return None
        slope = np.average([p[0] for p in points], weights=weights)
        intercept = np.average([p[1] for p in points], weights=weights)
        if abs(slope) < 1e-3:
            return None
        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)
        # Batasi agar tidak liar keluar frame
        x_bottom = max(-width, min(2 * width, x_bottom))
        x_top = max(-width, min(2 * width, x_top))
        return x_bottom, y_bottom, x_top, y_top

    return avg(left, left_weights), avg(right, right_weights)


def detect_lanes(frame: np.ndarray):
    height, width = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    # ROI berbentuk trapesium menghadap ke depan (tune sesuai kamera dashcam)
    roi_vertices = np.array(
        [
            [
                (int(width * 0.05), height),
                (int(width * 0.45), int(height * 0.6)),
                (int(width * 0.55), int(height * 0.6)),
                (int(width * 0.95), height),
            ]
        ],
        dtype=np.int32,
    )
    masked = region_of_interest(edges, roi_vertices)

    lines = cv2.HoughLinesP(
        masked,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=max(20, width // 12),
        maxLineGap=80,
    )

    left, right = average_lane_lines(lines, width, height)
    return left, right, roi_vertices


def _transcode_h264(in_path: str, out_path: str) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg, "-y", "-i", in_path,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-an", out_path,
    ]
    try:
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return r.returncode == 0 and os.path.exists(out_path) and os.path.getsize(out_path) > 0
    except Exception:
        return False


def draw_overlay(
    frame: np.ndarray,
    left: Optional[Tuple[int, int, int, int]],
    right: Optional[Tuple[int, int, int, int]],
    roi_vertices: np.ndarray,
) -> np.ndarray:
    overlay = frame.copy()
    height, width = frame.shape[:2]

    # Gambar area ROI (opsional, transparan)
    cv2.polylines(overlay, roi_vertices, True, (80, 80, 80), 1)

    # Area jalan di antara dua marka
    if left and right:
        pts = np.array(
            [[left[0], left[1]], [left[2], left[3]], [right[2], right[3]], [right[0], right[1]]],
            dtype=np.int32,
        )
        road = overlay.copy()
        cv2.fillPoly(road, [pts], (0, 180, 0))
        overlay = cv2.addWeighted(road, 0.25, overlay, 0.75, 0)

    if left:
        cv2.line(overlay, (left[0], left[1]), (left[2], left[3]), (255, 200, 0), 8)
    if right:
        cv2.line(overlay, (right[0], right[1]), (right[2], right[3]), (255, 200, 0), 8)

    status = "Jalur terdeteksi" if (left or right) else "Jalur tidak jelas"
    color = (0, 220, 0) if (left and right) else (0, 180, 255)
    cv2.putText(
        overlay, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA
    )
    return overlay


def process_image(input_path: str, output_path: str, progress_cb=None, mask_path: Optional[str] = None) -> None:
    """Deteksi jalur pada satu gambar. mask_path (opsional) menyimpan gambar
    debug: area masker marka diwarnai di atas frame."""
    try:
        from lane_v2 import LaneDetector
    except Exception as e:  # jangan diam-diam memakai baseline
        raise RuntimeError(f"Detektor jalur tidak bisa dimuat: {e}") from e

    _notify(progress_cb, 0, 1, "Membaca gambar")
    try:
        frame = read_image(input_path)
    except ValueError as e:
        raise RuntimeError(str(e)) from e
    if frame is None:
        raise RuntimeError(f"Gagal membaca gambar: {input_path}")
    det = LaneDetector()
    _notify(progress_cb, 0, 1, "Mendeteksi jalur")
    out, info = det.process(frame)
    if mask_path:
        if not write_image(mask_path, det.debug_overlay(frame)):
            raise RuntimeError(f"Gagal menulis gambar masker: {mask_path}")
    _notify(progress_cb, 1, 1, "Menyimpan hasil")
    if not write_image(output_path, out):
        raise RuntimeError(f"Gagal menulis output: {output_path}")
    print(f"Tersimpan: {output_path} (kiri={info['left']}, kanan={info['right']})")


def process_video(
    input_path: str,
    output_path: str,
    show: bool = False,
    progress_cb=None,
    status_cb=None,
    stats_out: Optional[dict] = None,
    baseline: bool = False,
) -> int:
    """Proses video frame demi frame. baseline=True memakai metode lama
    (Canny + Hough) sebagai pembanding; kalau tidak, lane_v2 wajib tersedia."""
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise RuntimeError(f"Gagal membuka video: {input_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # Tulis ke file sementara lalu transcode ke H.264 (lebih kompatibel di browser)
    use_transcode = bool(shutil.which("ffmpeg")) and output_path.lower().endswith(".mp4")
    work_output = output_path
    tmp_path = None
    if use_transcode:
        fd, tmp_path = tempfile.mkstemp(suffix=".mp4", dir=os.path.dirname(output_path) or ".")
        os.close(fd)
        work_output = tmp_path

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(work_output, fourcc, fps, (width, height))
    if not writer.isOpened():
        cap.release()
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise RuntimeError(f"Gagal membuka penulis video: {work_output}")

    frames = 0
    det = None
    if not baseline:
        try:
            from lane_v2 import LaneDetector

            det = LaneDetector()
        except Exception as e:  # jangan diam-diam memakai baseline
            cap.release()
            writer.release()
            raise RuntimeError(f"Detektor jalur tidak bisa dimuat: {e}") from e

    stats = None
    if stats_out is not None:
        stats = {
            "frames": 0,
            "left_frames": 0,
            "right_frames": 0,
            "left_est": 0,
            "right_est": 0,
            "left_quality_sum": 0.0,
            "right_quality_sum": 0.0,
            "left_jitter": [],
            "right_jitter": [],
        }
        stats_out.clear()
        stats_out.update(stats)
    prev_x = {"L": None, "R": None}

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            info = None
            if det is not None:
                out, info = det.process(frame)
            else:
                left, right, roi = detect_lanes(frame)
                out = draw_overlay(frame, left, right, roi)
            writer.write(out)
            frames += 1

            if stats is not None and info is not None:
                stats["frames"] += 1
                for key, side in (("left", "L"), ("right", "R")):
                    if info.get(key):
                        stats[key + "_frames"] += 1
                        if info.get(key + "_estimated"):
                            stats[key + "_est"] += 1
                        stats[key + "_quality_sum"] += float(info.get(key + "_quality") or 0.0)
                        coeff = det.left_coeff if side == "L" else det.right_coeff
                        xb = det._x(coeff, height - 1) if coeff is not None else float("nan")
                        if prev_x[side] is not None and np.isfinite(xb):
                            d = abs(xb - prev_x[side])
                            if d < 0.10 * width:  # lompatan besar = pindah objek, bukan goyangan
                                stats[key + "_jitter"].append(float(d))
                        prev_x[side] = xb
                    else:
                        prev_x[side] = None

            if progress_cb and (frames == 1 or frames % 10 == 0 or (total and frames == total)):
                _notify(progress_cb, frames, total)
            if show:
                cv2.imshow("lane_detect", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    if stats is not None:
        def _med(vals):
            return float(np.median(vals)) if vals else None

        n = max(1, stats["frames"])
        stats["left_jitter_px"] = _med(stats["left_jitter"])
        stats["right_jitter_px"] = _med(stats["right_jitter"])
        stats["left_quality"] = stats["left_quality_sum"] / n
        stats["right_quality"] = stats["right_quality_sum"] / n
        stats["left_jitter"] = len(stats["left_jitter"])
        stats["right_jitter"] = len(stats["right_jitter"])
        stats_out.clear()
        stats_out.update(stats)

    if use_transcode and tmp_path:
        _notify(status_cb, "Mengonversi video ke H.264 agar bisa diputar di browser")
        ok = _transcode_h264(tmp_path, output_path)
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        if not ok:
            raise RuntimeError("Gagal mengonversi video ke H.264 untuk kompatibilitas browser")

    _notify(progress_cb, frames, total or frames)
    print(f"Selesai: {frames} frame -> {output_path}")
    return frames


def main() -> None:
    ap = argparse.ArgumentParser(description="Prototipe deteksi jalan/marka jalur")
    ap.add_argument("--input", help="Path video input (mp4/avi, dll)")
    ap.add_argument("--image", help="Path gambar input (jpg/png)")
    ap.add_argument("--output", required=True, help="Path file output")
    ap.add_argument("--show", action="store_true", help="Tampilkan preview (jika GUI tersedia)")
    ap.add_argument("--baseline", action="store_true",
                    help="Pakai metode lama (Canny + Hough) sebagai pembanding")
    args = ap.parse_args()

    if bool(args.input) == bool(args.image):
        raise SystemExit("Pilih salah satu: --input <video> atau --image <gambar>")

    if args.image:
        if args.baseline:
            raise SystemExit("--baseline hanya untuk video")
        process_image(args.image, args.output)
    else:
        process_video(args.input, args.output, show=args.show, baseline=args.baseline)


if __name__ == "__main__":
    main()
