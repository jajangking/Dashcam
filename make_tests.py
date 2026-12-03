#!/usr/bin/env python3
"""
Generator contoh uji untuk deteksi jalur.

Semua contoh di samples/ dibuat dari satu tabel (CASES dan VIDEO_CASES) di bawah,
jadi bisa dibuat ulang kapan saja dengan hasil yang persis sama:

  python make_tests.py                  # tulis ulang semua contoh ke samples/
  python make_tests.py --out DIR        # tulis ke direktori lain (samples/ tidak disentuh)
  python make_tests.py --only case_clear case_video_toll
  python make_tests.py --run            # buat + proses dengan lane_v2, hasil di results/

Model geometri (dipakai juga sebagai titik acuan di tests/test_lane.py):

    t = (y - 0.42*H) / (0.58*H)
    x(y, sisi) = W/2 + geser + tikungan * t^2 + sisi * 0.38*W * t

dengan sisi = -1 (kiri) atau +1 (kanan). Marka digambar lewat titik-titik bulat
per baris, jadi pusat marka di baris y berada di int(x(y)).
"""

import argparse
import zlib
from pathlib import Path

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
SAMPLES = BASE / "samples"
RESULTS = BASE / "results"

HORIZON = 0.42   # baris horizon sebagai pecahan tinggi frame
LANE_W = 0.38    # setengah lebar jalur di baris paling bawah (pecahan lebar frame)

# ---------------------------------------------------------------------------
# Tabel kasus gambar
#   curve      : geser tengah jalan di baris bawah (px); + = tikungan kanan
#   marking_v  : tingkat kecerahan marka; asphalt: tingkat kecerahan luar jalan
#   dash       : (panjang, jeda) marka putus-putus dalam baris
#   sides      : sisi yang diberi marka
#   noise      : simpangan baku noise Gaussian (0 = tanpa noise)
# ---------------------------------------------------------------------------
CASES = (
    dict(name="case_clear", curve=0.0, marking_v=245, asphalt=80, noise=8),
    dict(name="case_faded", curve=0.0, marking_v=140, asphalt=110, noise=8),
    dict(name="case_night", curve=0.0, marking_v=235, asphalt=25, night=True, noise=8),
    dict(name="case_curve_left", curve=-60.0, marking_v=245, asphalt=80, noise=8),
    dict(name="case_curve_right", curve=60.0, marking_v=245, asphalt=80, noise=8),
    dict(name="case_dashed", curve=0.0, marking_v=245, asphalt=80, dash=(10, 8), noise=8),
    dict(name="case_nomark", curve=0.0, marking_v=85, asphalt=95, noise=8),
    dict(name="case_portrait", size=(720, 1280), curve=0.0, marking_v=245, asphalt=80, noise=0),
    # marka penuh, tanpa noise
    dict(name="case_belok_0", curve=0.0, marking_v=245, asphalt=85, noise=0),
    dict(name="case_belok_120", curve=120.0, marking_v=245, asphalt=85, noise=0),
    dict(name="case_belok_240", curve=240.0, marking_v=245, asphalt=85, noise=0),
    dict(name="case_belok_360", curve=360.0, marking_v=245, asphalt=85, noise=0),
    dict(name="case_belok_480", curve=480.0, marking_v=245, asphalt=85, noise=0),
    # marka putus-putus, tanpa noise
    dict(name="case_dash_40_40", curve=0.0, marking_v=245, asphalt=85, dash=(40, 40), noise=0),
    dict(name="case_dash_40_80", curve=0.0, marking_v=245, asphalt=85, dash=(40, 80), noise=0),
    dict(name="case_dash_40_120", curve=0.0, marking_v=245, asphalt=85, dash=(40, 120), noise=0),
    dict(name="case_dash_40_200", curve=0.0, marking_v=245, asphalt=85, dash=(40, 200), noise=0),
    dict(name="case_dash_30_240", curve=0.0, marking_v=245, asphalt=85, dash=(30, 240), noise=0),
    dict(name="case_dash_20_300", curve=0.0, marking_v=245, asphalt=85, dash=(20, 300), noise=0),
    dict(name="case_dash_big_gap", curve=0.0, marking_v=245, asphalt=85, dash=(10, 24), noise=0),
    dict(name="case_dash_one_side_right", curve=0.0, marking_v=245, asphalt=85, dash=(10, 24),
         sides="R", noise=0),
    dict(name="case_only_left", curve=0.0, marking_v=245, asphalt=85, sides="L", noise=0),
    dict(name="case_only_right", curve=0.0, marking_v=245, asphalt=85, sides="R", noise=0),
    # putus-putus + tikungan
    dict(name="case_dash_40_120_c240", curve=240.0, marking_v=245, asphalt=85, dash=(40, 120), noise=0),
    dict(name="case_dash_40_120_c360", curve=360.0, marking_v=245, asphalt=85, dash=(40, 120), noise=0),
    dict(name="case_dash_40_200_c240", curve=240.0, marking_v=245, asphalt=85, dash=(40, 200), noise=0),
)

# ---------------------------------------------------------------------------
# Tabel kasus video (960x540, 30 fps)
#   curve(i) / shift(i) : fungsi per-frame; gate = gerbang tol (chevron)
# ---------------------------------------------------------------------------
VIDEO_CASES = (
    dict(name="case_video_clear", frames=120, marking_v=240, asphalt=80, noise=5),
    dict(name="case_video_wobble", frames=120, marking_v=240, asphalt=80, noise=5, wobble=True),
    dict(name="case_video_belok", frames=120, marking_v=240, asphalt=80, noise=4,
         curve=lambda i: max(0.0, (i - 40) * 4.0)),
    dict(name="case_video_dashgap", frames=90, marking_v=245, asphalt=85, dash=(27, 135), noise=0,
         shift=lambda i: int(12 * np.sin(i / 6.0))),
    dict(name="case_video_toll", frames=150, marking_v=245, asphalt=85, dash=(27, 135), noise=0,
         shift=lambda i: int(10 * np.sin(i / 7.0)),
         curve=lambda i: max(0.0, (i - 50) * 5.0), gate=True),
    dict(name="case_video_toll2", frames=150, marking_v=245, asphalt=85, dash=(27, 135), noise=0,
         shift=lambda i: int(10 * np.sin(i / 7.0)),
         curve=lambda i: min(150.0, max(0.0, (i - 50) * 3.0)), gate=True),
)

VIDEO_SIZE = (960, 540)
VIDEO_FPS = 30


def lane_x(w, h, y, side, curve=0.0, shift=0.0, lane_w=LANE_W):
    """Posisi x marka (px, belum dibulatkan) pada baris y untuk sisi -1 (kiri) / +1 (kanan)."""
    horizon = int(h * HORIZON)
    t = (y - horizon) / max(1, h - horizon)
    return w * 0.5 + shift + curve * (t ** 2) + side * w * lane_w * t


def road(w, h, curve=0.0, marking_v=255, asphalt=85, night=False, lane_w=LANE_W,
         dash=None, shift=0.0, sides="LR", gate=False):
    """Bikin frame jalan sintetis dengan perspektif sederhana.

    curve  : geser tengah jalan di baris paling bawah (px), positif = tikungan kanan
    shift  : geser seluruh jalan ke samping (px), mis. mobil pindah lajur
    dash   : None/False = marka penuh; (panjang, jeda) = marka putus-putus, dalam baris
    sides  : sisi yang diberi marka ("L", "R", atau "LR")
    gate   : gerbang tol (chevron) di dekat horizon
    """
    img = np.zeros((h, w, 3), np.uint8)
    sky_top = int(h * HORIZON)
    img[:sky_top] = (90, 70, 60) if night else (200, 190, 170)
    img[sky_top:] = (asphalt, asphalt, asphalt)

    vp_x = w * 0.5 + shift
    vp_y = sky_top

    def edge(y, side):
        x = lane_x(w, h, y, side, curve, shift, lane_w)
        return int(np.clip(x, -w, 2 * w))

    yy = np.arange(vp_y, h)
    left = np.array([edge(y, -1) for y in yy])
    right = np.array([edge(y, +1) for y in yy])

    # isi aspal lebih terang di antara marka
    road_pts = np.vstack([
        np.stack([left, yy], axis=1),
        np.stack([right, yy], axis=1)[::-1],
    ]).astype(np.int32)
    cv2.fillPoly(img, [road_pts], (asphalt + 18, asphalt + 18, asphalt + 18))

    thick = max(2, int(w * 0.012))
    col = (marking_v, marking_v, marking_v)
    on, off = (10, 8) if dash is True else (dash if dash else (0, 0))
    for arr, side in ((left, "L"), (right, "R")):
        if side not in sides:
            continue
        pts = np.stack([arr, yy], axis=1).astype(np.int32)
        if dash:
            for i in range(0, len(yy) - 1, on + off):
                seg = slice(i, min(i + on, len(yy)))
                cv2.polylines(img, [pts[seg]], False, col, thick, cv2.LINE_AA)
        else:
            cv2.polylines(img, [pts], False, col, thick, cv2.LINE_AA)

    if gate:
        # chevron gerbang tol: dua kaki dari titik hilang menuju tepi jalur,
        # sedikit lebih tipis dari marka jalur
        gy = vp_y + int(round(h * 26.0 / 540.0))
        for side in (-1, 1):
            cv2.line(img, (int(vp_x), vp_y), (edge(gy, side), gy),
                     col, max(2, thick - 1), cv2.LINE_AA)

    return img


def case_rng(name):
    """Generator noise yang deterministik per nama kasus (tidak bergantung urutan)."""
    return np.random.default_rng(zlib.crc32(name.encode("utf-8")))


def add_noise(img, sigma=8, rng=None):
    if not sigma:
        return img
    rng = np.random.default_rng() if rng is None else rng
    noise = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def render_case(case):
    """Frame untuk satu entri CASES (tanpa noise)."""
    w, h = case.get("size", (1280, 720))
    return road(
        w, h,
        curve=case.get("curve", 0.0),
        marking_v=case.get("marking_v", 245),
        asphalt=case.get("asphalt", 85),
        night=case.get("night", False),
        dash=case.get("dash"),
        sides=case.get("sides", "LR"),
    )


def render_frame(case, i):
    """Frame ke-i untuk satu entri VIDEO_CASES (tanpa noise)."""
    w, h = VIDEO_SIZE
    return road(
        w, h,
        curve=case["curve"](i) if "curve" in case else 0.0,
        marking_v=case.get("marking_v", 240),
        asphalt=case.get("asphalt", 80),
        dash=case.get("dash"),
        shift=case["shift"](i) if "shift" in case else 0.0,
        gate=case.get("gate", False),
    )


def make_images(out_dir=SAMPLES, only=None):
    out = []
    for case in CASES:
        if only and case["name"] not in only:
            continue
        img = add_noise(render_case(case), case.get("noise", 0), case_rng(case["name"]))
        p = out_dir / f"{case['name']}.jpg"
        cv2.imwrite(str(p), img)
        out.append(p)
    return out


def make_videos(out_dir=SAMPLES, only=None):
    w, h = VIDEO_SIZE
    out = []
    for case in VIDEO_CASES:
        if only and case["name"] not in only:
            continue
        p = out_dir / f"{case['name']}.mp4"
        vw = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), VIDEO_FPS, (w, h))
        if not vw.isOpened():
            raise RuntimeError(f"tidak bisa membuka penulis video: {p}")
        rng = case_rng(case["name"])
        for i in range(case["frames"]):
            img = add_noise(render_frame(case, i), case.get("noise", 0), rng)
            if case.get("wobble"):  # kamera goyang
                dx = int(12 * np.sin(i * 0.35))
                dy = int(6 * np.sin(i * 0.21))
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                img = cv2.warpAffine(img, M, (w, h))
            vw.write(img)
        vw.release()
        out.append(p)
    return out


def run_all(image_paths, video_paths, out_dir=RESULTS, progress_cb=None):
    """Proses semua contoh dengan detektor jalur; hasil di out_dir.

    Tiap gambar menghasilkan test_<nama>.jpg dan test_<nama>_mask.jpg
    (masker marka), tiap video menghasilkan test_<nama>.mp4.
    progress_cb(done, total, nama_berkas) dipanggil sebelum tiap berkas.
    """
    from lane_detect import process_image, process_video

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = []
    total = len(image_paths) + len(video_paths)
    done = 0

    for p in image_paths:
        if progress_cb:
            progress_cb(done, total, p.name)
        dst = out_dir / f"test_{p.stem}.jpg"
        process_image(str(p), str(dst), mask_path=str(out_dir / f"test_{p.stem}_mask.jpg"))
        report.append(f"{p.stem}: gambar -> {dst.name}")
        done += 1

    for p in video_paths:
        if progress_cb:
            progress_cb(done, total, p.name)
        dst = out_dir / f"test_{p.stem}.mp4"
        process_video(str(p), str(dst))
        report.append(f"{p.stem}: video -> {dst.name}")
        done += 1

    if progress_cb:
        progress_cb(total, total, "")
    print("\n".join(report))
    (out_dir / "test_report.txt").write_text("\n".join(report), encoding="utf-8")
    return report


def main():
    ap = argparse.ArgumentParser(description="Buat contoh uji sintetis untuk deteksi jalur.")
    ap.add_argument("--out", type=Path, default=SAMPLES, help="direktori keluaran (default: samples/)")
    ap.add_argument("--only", nargs="*", metavar="NAMA", help="hanya kasus dengan nama ini")
    ap.add_argument("--run", action="store_true", help="langsung proses dengan lane_v2")
    args = ap.parse_args()

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    only = set(args.only) if args.only else None
    if only:
        known = {c["name"] for c in CASES} | {c["name"] for c in VIDEO_CASES}
        unknown = only - known
        if unknown:
            ap.error(f"kasus tidak dikenal: {', '.join(sorted(unknown))}")

    imgs = make_images(out_dir, only)
    vids = make_videos(out_dir, only)
    print(f"Contoh dibuat: {len(imgs)} gambar, {len(vids)} video di {out_dir}")
    if args.run:
        RESULTS.mkdir(exist_ok=True)
        run_all(imgs, vids)


if __name__ == "__main__":
    main()
