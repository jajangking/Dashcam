"""Uji regresi: detektor jalur (lane_v2), CLI (lane_detect), generator contoh
(make_tests), dan kedua aplikasi web (web_app, live_app).

Geometri acuan diambil dari model di make_tests.py:

    t = (y - 0.42*H) / (0.58*H)
    x(y, sisi) = W/2 + geser + tikungan*t^2 + sisi*0.38*W*t

Semua fixture dirender di memori, jadi uji tidak bergantung pada isi samples/.
Satu uji terpisah memeriksa bahwa samples/ memang sesuai dengan generator.
"""

import io
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import make_tests as mt  # noqa: E402
from lane_detect import encoded_size, process_image, process_video, read_image, write_image  # noqa: E402
from lane_v2 import DEFAULT_PROC_WIDTH, LaneDetector  # noqa: E402

SAMPLES = ROOT / "samples"


# ---------------------------------------------------------------------------
# helper
# ---------------------------------------------------------------------------
def _case(name):
    return next(c for c in mt.CASES if c["name"] == name)


def _video_case(name):
    return next(c for c in mt.VIDEO_CASES if c["name"] == name)


def _render(name, jpeg=False):
    """Frame gambar untuk satu entri CASES. jpeg=True meniru pipeline fixture
    (JPG kualitas 95) untuk kasus ber-noise."""
    case = _case(name)
    img = mt.add_noise(mt.render_case(case), case.get("noise", 0), mt.case_rng(name))
    if jpeg and case.get("noise", 0):
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        assert ok
        img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def _side_rms(det, img, curve=0.0, shift=0.0, dx=0, dy=0):
    """RMS galat kurva yang digambar terhadap geometri acuan, per sisi.

    dx/dy = geseran frame (video wobble): baris y di frame berasal dari baris
    y-dy dan bergeser dx ke samping.
    """
    h, w = img.shape[:2]
    horizon = int(h * mt.HORIZON)
    ys = np.arange(max(0, horizon + dy), min(h, h + dy))
    out = {}
    for name, sgn in (("L", -1), ("R", 1)):
        coeff = det.left_draw if name == "L" else det.right_draw
        if coeff is None:
            out[name] = None
            continue
        gt = np.array([mt.lane_x(w, h, float(y - dy), sgn, curve, shift) for y in ys]) + dx
        ok = (gt >= 0) & (gt < w)
        if ok.sum() < 3:
            out[name] = None
            continue
        d = np.polyval(coeff, ys[ok] / float(h)) - gt[ok]
        out[name] = float(np.sqrt(np.mean(d * d)))
    return out


def _video_frames(case):
    """(i, frame, dx, dy) untuk setiap frame satu entri VIDEO_CASES."""
    rng = mt.case_rng(case["name"])
    w, h = mt.VIDEO_SIZE
    for i in range(case["frames"]):
        img = mt.add_noise(mt.render_frame(case, i), case.get("noise", 0), rng)
        dx = dy = 0
        if case.get("wobble"):  # kamera goyang
            dx = int(12 * np.sin(i * 0.35))
            dy = int(6 * np.sin(i * 0.21))
            m = np.float32([[1, 0, dx], [0, 1, dy]])
            img = cv2.warpAffine(img, m, (w, h))
        yield i, img, dx, dy


def _write_video(path, frames, fps=mt.VIDEO_FPS):
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert vw.isOpened()
    for f in frames:
        vw.write(f)
    vw.release()
    return Path(path)


def _jpg_bytes(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


# ---------------------------------------------------------------------------
# gambar: galat terhadap geometri
# ---------------------------------------------------------------------------
# toleransi RMS (px) untuk (proc_width=None, proc_width=960)
IMAGE_TOL = {
    "case_clear": (1.0, 1.0),
    "case_faded": (3.0, 3.0),          # marka 140 vs ambang 145: kontras tipis
    "case_night": (1.0, 1.0),
    "case_curve_left": (1.0, 1.0),
    "case_curve_right": (1.0, 1.0),
    "case_dashed": (1.0, 1.0),
    "case_portrait": (0.5, 0.5),
    "case_belok_0": (1.0, 1.0),
    "case_belok_120": (1.0, 1.0),
    "case_belok_240": (1.0, 1.0),
    "case_belok_360": (1.0, 1.0),
    "case_belok_480": (1.0, 1.0),
    "case_dash_40_40": (1.0, 1.0),
    "case_dash_40_80": (1.0, 1.0),
    "case_dash_40_120": (1.0, 1.0),
    "case_dash_40_200": (1.0, 1.0),
    "case_dash_30_240": (2.5, 1.5),
    "case_dash_20_300": (1.0, 7.0),    # diketahui: potongan 20 baris di 960 px
    "case_dash_big_gap": (1.5, 1.5),
    "case_dash_40_120_c240": (1.0, 1.0),
    "case_dash_40_120_c360": (1.0, 3.0),
    "case_dash_40_200_c240": (1.5, 2.0),
}
ONE_SIDED = ("case_only_left", "case_only_right", "case_dash_one_side_right")
NO_LANES = ("case_nomark",)


def test_image_table_is_complete():
    """Semua kasus dua-sisi punya toleransi; kasus lain diuji terpisah."""
    two_sided = {c["name"] for c in mt.CASES} - set(ONE_SIDED) - set(NO_LANES)
    assert set(IMAGE_TOL) == two_sided


@pytest.mark.parametrize("name", sorted(IMAGE_TOL))
@pytest.mark.parametrize("pw", [None, 960])
def test_image_accuracy(name, pw):
    case = _case(name)
    img = _render(name, jpeg=True)
    det = LaneDetector(proc_width=pw)
    out, info = det.process(img)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert info["left"] and info["right"]
    assert not info["left_estimated"] and not info["right_estimated"]
    errs = _side_rms(det, img, curve=case.get("curve", 0.0))
    tol = IMAGE_TOL[name][0 if pw is None else 1]
    for side in "LR":
        assert errs[side] is not None, f"{name} pw={pw}: sisi {side} tidak terukur"
        assert errs[side] < tol, f"{name} pw={pw} {side}: {errs[side]:.2f} px > {tol}"


@pytest.mark.parametrize("name", ["case_clear", "case_night", "case_curve_left", "case_curve_right", "case_dashed"])
def test_raw_noise_default_width(name):
    """Frame ber-noise tanpa kompresi JPG tetap akurat pada lebar kerja default."""
    det = LaneDetector()
    det.process(_render(name))
    errs = _side_rms(det, _render(name), curve=_case(name).get("curve", 0.0))
    for side in "LR":
        assert errs[side] < 1.0


@pytest.mark.xfail(strict=True, reason="kontras tipis + noise mentah pada resolusi penuh")
def test_faded_raw_full_resolution():
    """Batasan yang diketahui: case_faded (marka 140, ambang 145) dengan noise
    mentah pada proc_width=None. Di lebar kerja default (960) hasilnya benar."""
    det = LaneDetector(proc_width=None)
    det.process(_render("case_faded"))
    errs = _side_rms(det, _render("case_faded"))
    assert errs["L"] < 3.0 and errs["R"] < 3.0


@pytest.mark.parametrize("name", ["case_belok_0", "case_belok_240", "case_dash_40_80", "case_portrait"])
def test_proc_width(name):
    """Lebar kerja 960/640 memberi kurva yang hampir sama dengan resolusi penuh,
    dan koefisien tetap dalam piksel resolusi asli."""
    img = _render(name, jpeg=True)
    h, _ = img.shape[:2]
    ref = LaneDetector(proc_width=None)
    ref.process(img)
    ys = np.arange(int(h * 0.60), h) / float(h)
    for pw, tol in ((960, 1.0), (640, 2.5)):
        det = LaneDetector(proc_width=pw)
        det.process(img)
        for a, b in ((ref.left_draw, det.left_draw), (ref.right_draw, det.right_draw)):
            d = np.abs(np.polyval(a, ys) - np.polyval(b, ys)).max()
            assert d < tol, f"{name} pw={pw}: selisih {d:.2f} px"


def test_default_proc_width():
    assert DEFAULT_PROC_WIDTH == 960
    assert LaneDetector().proc_width == 960
    assert LaneDetector(proc_width=None).proc_width is None


@pytest.mark.parametrize("name,missing", [
    ("case_only_left", "right"),
    ("case_only_right", "left"),
    ("case_dash_one_side_right", "left"),
])
@pytest.mark.parametrize("pw", [None, 960])
def test_missing_side_is_estimated(name, missing, pw):
    img = _render(name)
    det = LaneDetector(proc_width=pw)
    _, info = det.process(img)
    seen = "left" if missing == "right" else "right"
    assert info[seen] and not info[f"{seen}_estimated"]
    assert info[missing] and info[f"{missing}_estimated"]
    assert info[f"{missing}_note"] == "estimasi"
    errs = _side_rms(det, img)
    assert errs[seen[0].upper()] < 1.5
    assert errs[missing[0].upper()] < 3.0


def test_estimate_missing_disabled():
    det = LaneDetector(estimate_missing=False)
    _, info = det.process(_render("case_only_left"))
    assert info["left"] and not info["right"]


@pytest.mark.parametrize("pw", [None, 960])
def test_no_marking(pw):
    det = LaneDetector(proc_width=pw)
    _, info = det.process(_render("case_nomark", jpeg=True))
    assert not info["left"] and not info["right"]
    assert info["offset_pct"] is None and info["turn"] is None


@pytest.mark.parametrize("name,sign", [
    ("case_belok_0", 0),
    ("case_belok_120", 1),
    ("case_curve_left", -1),
    ("case_curve_right", 1),
])
def test_offset_and_turn(name, sign):
    det = LaneDetector()
    _, info = det.process(_render(name))
    assert info["turn"] in {"lurus", "landai", "sedang", "tajam"}
    if sign == 0:
        assert abs(info["offset_pct"]) < 0.5 and info["turn"] == "lurus"
    else:
        assert sign * info["offset_pct"] > 1.0


def test_roi_top_and_shape():
    roi = LaneDetector.roi_vertices(720, 1280)
    assert roi.shape == (1, 4, 2)
    assert roi[0][1][1] == int(720 * 0.58) and roi[0][2][1] == int(720 * 0.58)
    assert LaneDetector.roi_vertices_wide(720, 1280)[0][1][1] == int(720 * 0.52)
    assert LaneDetector.roi_vertices(1280, 720)[0][1][1] == int(1280 * 0.52)  # portrait


# ---------------------------------------------------------------------------
# perilaku detektor
# ---------------------------------------------------------------------------
def test_info_keys():
    det = LaneDetector()
    _, info = det.process(_render("case_belok_0"))
    expected = {
        "left", "right", "left_stale", "right_stale", "left_estimated", "right_estimated",
        "left_extrapolated", "right_extrapolated", "left_thin", "right_thin",
        "left_note", "right_note", "left_points", "right_points",
        "left_quality", "right_quality", "left_span_pct", "right_span_pct",
        "left_rows", "right_rows", "mask_grown", "offset_pct", "turn",
    }
    assert expected <= set(info)
    assert 0.0 <= info["left_quality"] <= 1.0 and 0.0 <= info["right_quality"] <= 1.0


def test_deterministic():
    img = _render("case_dash_40_120_c240")
    a, b = LaneDetector(), LaneDetector()
    oa, ia = a.process(img)
    ob, ib = b.process(img)
    assert np.array_equal(oa, ob) and ia == ib
    assert np.array_equal(a.left_draw, b.left_draw)
    assert np.array_equal(a.right_draw, b.right_draw)


def test_debug_mask_changes_output():
    img = _render("case_belok_0")
    plain, _ = LaneDetector().process(img)
    tinted, _ = LaneDetector().process(img, debug_mask=True)
    assert plain.shape == tinted.shape
    assert not np.array_equal(plain, tinted)


def test_debug_overlay_same_size():
    img = _render("case_belok_0")
    det = LaneDetector()
    det.process(img)
    assert det.debug_overlay(img).shape == img.shape


def test_reset_matches_fresh_detector():
    frames = [mt.render_frame(_video_case("case_video_toll"), i) for i in range(4)]
    a, b = LaneDetector(), LaneDetector()
    for f in frames:
        a.process(f)
    a.reset()
    _, ia = a.process(frames[0])
    _, ib = b.process(frames[0])
    assert ia == ib
    assert np.array_equal(a.left_draw, b.left_draw)
    assert np.array_equal(a.right_draw, b.right_draw)


def test_frame_size_change_rescales_state():
    small = _render("case_belok_240")
    big = cv2.resize(small, (1920, 1080), interpolation=cv2.INTER_LINEAR)
    det = LaneDetector()
    det.process(small)
    out, info = det.process(big)
    assert out.shape == big.shape
    assert info["left"] and info["right"]
    errs = _side_rms(det, big, curve=240.0 * 1.5)   # geometri ikut berskala 1.5
    for side in "LR":
        assert errs[side] < 2.0


def test_accepts_grayscale_and_bgra():
    img = _render("case_belok_0")
    out, info = LaneDetector().process(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
    assert out.shape == img.shape and out.ndim == 3 and info["left"] and info["right"]
    out, info = LaneDetector().process(cv2.cvtColor(img, cv2.COLOR_BGR2BGRA))
    assert out.shape == img.shape and info["left"] and info["right"]


def test_rejects_bad_input():
    det = LaneDetector()
    with pytest.raises(ValueError):
        det.process(None)
    with pytest.raises(ValueError):
        det.process(np.zeros((10, 10, 5), np.uint8))


def test_tiny_and_blank_frames():
    det = LaneDetector()
    out, info = det.process(np.zeros((8, 8, 3), np.uint8))
    assert out.shape == (8, 8, 3) and not info["left"] and not info["right"]
    out, info = det.process(np.zeros((360, 640, 3), np.uint8))
    assert out.shape == (360, 640, 3)
    assert not info["left"] and not info["right"]
    assert info["offset_pct"] is None and info["turn"] is None


def test_input_not_modified():
    img = _render("case_belok_120")
    before = img.copy()
    LaneDetector().process(img)
    assert np.array_equal(img, before)


# ---------------------------------------------------------------------------
# video: pelacakan antar-frame
# ---------------------------------------------------------------------------
# (median, maksimum) RMS px per sisi di sepanjang video
VIDEO_TOL = {
    "case_video_clear": (0.6, 1.0),
    "case_video_wobble": (4.5, 9.0),   # kamera goyang: filter temporal sedikit tertinggal
    "case_video_belok": (0.6, 3.5),
    "case_video_dashgap": (3.5, 6.0),
    "case_video_toll": (3.0, 5.0),
    "case_video_toll2": (3.0, 5.0),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(VIDEO_TOL))
def test_video_tracking(name):
    case = _video_case(name)
    det = LaneDetector()
    errs = {"L": [], "R": []}
    for i, img, dx, dy in _video_frames(case):
        _, info = det.process(img)
        assert info["left"] and info["right"], f"{name} frame {i}: sisi hilang"
        assert not info["left_estimated"] and not info["right_estimated"], f"{name} frame {i}: estimasi"
        e = _side_rms(
            det, img,
            curve=case["curve"](i) if "curve" in case else 0.0,
            shift=case["shift"](i) if "shift" in case else 0.0,
            dx=dx, dy=dy,
        )
        errs["L"].append(e["L"])
        errs["R"].append(e["R"])
    med, mx = VIDEO_TOL[name]
    for side in "LR":
        assert None not in errs[side]
        assert np.median(errs[side]) < med, f"{name} {side}: median {np.median(errs[side]):.2f}"
        assert max(errs[side]) < mx, f"{name} {side}: max {max(errs[side]):.2f}"


@pytest.mark.slow
def test_video_missing_side_then_recovery():
    """Sisi yang hilang beberapa frame tidak pernah menjadi 'estimasi diam-diam'
    dan pulih lagi ketika markanya kembali."""
    case = _video_case("case_video_clear")
    det = LaneDetector()
    frames = [img for _, img, _, _ in _video_frames(case)][:12]
    for i, f in enumerate(frames):
        if 4 <= i < 8:   # marka kanan dihapus
            f = f.copy()
            f[:, 480:] = 80
        _, info = det.process(f)
        if 4 <= i < 8:
            assert info["left"]
        else:
            assert info["left"] and info["right"], f"frame {i}"
            assert not info["left_estimated"] and not info["right_estimated"]


# ---------------------------------------------------------------------------
# lane_detect
# ---------------------------------------------------------------------------
def test_read_write_image_unicode(tmp_path):
    src = tmp_path / "jalan ками.png"      # PNG: bulat-balik tanpa kehilangan
    img = _render("case_belok_0")
    assert write_image(src, img)
    back = read_image(src)
    assert back is not None and np.array_equal(back, img)
    assert read_image(tmp_path / "tidak-ada.png") is None
    assert not write_image(tmp_path / "tidak-ada" / "x.png", img)


def _jpeg_bomb(width=60000, height=50000):
    """Header JPEG dengan dimensi raksasa tanpa data gambar (tidak bisa di-decode)."""
    return (
        b"\xff\xd8"
        + b"\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"
        + b"\xff\xc0\x00\x11\x08" + height.to_bytes(2, "big") + width.to_bytes(2, "big")
        + b"\x03\x01\x11\x00\x02\x11\x01\x03\x11\x01\xff\xd9"
    )


def test_encoded_size_reads_headers():
    img = _render("case_belok_0")
    assert encoded_size(cv2.imencode(".jpg", img)[1].tobytes()) == (1280, 720)
    assert encoded_size(cv2.imencode(".png", img)[1].tobytes()) == (1280, 720)
    assert encoded_size(b"GIF89a") is None
    assert encoded_size(b"") is None
    assert encoded_size(_jpeg_bomb()) == (60000, 50000)
    assert encoded_size(b"\xff\xd8" + b"\xff\xe1\x00\x08EXIF\x00\x00" + _jpeg_bomb()[2:]) == (60000, 50000)


def test_oversized_image_is_rejected_before_decoding(tmp_path):
    p = tmp_path / "bomb.jpg"
    p.write_bytes(_jpeg_bomb())
    with pytest.raises(ValueError):
        read_image(p)
    with pytest.raises(RuntimeError):
        process_image(str(p), str(tmp_path / "o.jpg"))
    assert not (tmp_path / "o.jpg").exists()


def test_process_image_writes_outputs(tmp_path):
    src = tmp_path / "jalan ками.jpg"
    write_image(src, _render("case_belok_240"))
    out, mask = tmp_path / "hasil ками.jpg", tmp_path / "mask.jpg"
    process_image(str(src), str(out), mask_path=str(mask))
    a, b = read_image(out), read_image(mask)
    assert a is not None and a.shape == (720, 1280, 3)
    assert b is not None and b.shape == a.shape


def test_process_image_rejects_missing(tmp_path):
    with pytest.raises(RuntimeError):
        process_image(str(tmp_path / "nope.jpg"), str(tmp_path / "o.jpg"))


def test_process_video(tmp_path):
    case = _video_case("case_video_clear")
    src = _write_video(tmp_path / "v.mp4", [mt.render_frame(case, i) for i in range(12)])
    stats = {}
    out = tmp_path / "o.mp4"
    assert process_video(str(src), str(out), stats_out=stats) == 12
    assert out.exists() and stats.get("frames") == 12
    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 12
    cap.release()

    out_b = tmp_path / "b.mp4"
    assert process_video(str(src), str(out_b), baseline=True) == 12
    assert out_b.exists()


def test_process_video_rejects_bad_input(tmp_path):
    case = _video_case("case_video_clear")
    src = _write_video(tmp_path / "v.mp4", [mt.render_frame(case, i) for i in range(3)])
    with pytest.raises(RuntimeError):
        process_video(str(tmp_path / "tidak-ada.mp4"), str(tmp_path / "o.mp4"))
    with pytest.raises(RuntimeError):
        process_video(str(src), str(tmp_path / "o.bukan-video"))


# ---------------------------------------------------------------------------
# make_tests
# ---------------------------------------------------------------------------
def test_lane_x_geometry():
    w, h = 1280, 720
    horizon = int(h * mt.HORIZON)
    assert horizon == 302
    assert mt.lane_x(w, h, horizon, -1) == pytest.approx(w / 2)
    t = (h - 1 - horizon) / (h - horizon)
    assert mt.lane_x(w, h, h - 1, +1, curve=100.0) == pytest.approx(w / 2 + 100.0 * t ** 2 + 0.38 * w * t)
    assert mt.lane_x(w, h, h - 1, -1, shift=7.0) == pytest.approx(w / 2 + 7.0 - 0.38 * w * t)
    t = (500 - horizon) / (h - horizon)
    assert mt.lane_x(w, h, 500, -1) - mt.lane_x(w, h, 500, +1) == pytest.approx(-2 * 0.38 * w * t)


def test_render_is_deterministic():
    for name in ("case_clear", "case_dash_40_120", "case_portrait", "case_nomark"):
        assert np.array_equal(_render(name), _render(name))


def test_case_tables():
    assert len(mt.CASES) == 26
    assert len(mt.VIDEO_CASES) == 6
    assert len({c["name"] for c in mt.CASES}) == len(mt.CASES)
    assert mt.VIDEO_SIZE == (960, 540) and mt.VIDEO_FPS == 30


def test_make_images_is_reproducible(tmp_path):
    imgs = mt.make_images(tmp_path)
    assert len(imgs) == len(mt.CASES)
    again = mt.make_images(tmp_path)
    assert [p.name for p in imgs] == [p.name for p in again]
    assert all(a.read_bytes() == b.read_bytes() for a, b in zip(imgs, again))
    only = mt.make_images(tmp_path, only={"case_belok_0"})
    assert [p.name for p in only] == ["case_belok_0.jpg"]


def test_make_videos(tmp_path):
    vids = mt.make_videos(tmp_path, only={"case_video_clear"})
    assert [p.name for p in vids] == ["case_video_clear.mp4"]
    cap = cv2.VideoCapture(str(vids[0]))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 120
    ok, frame = cap.read()
    cap.release()
    assert ok and frame.shape == (540, 960, 3)


def test_run_all(tmp_path):
    img = tmp_path / "case_belok_0.jpg"
    write_image(img, _render("case_belok_0"))
    case = _video_case("case_video_clear")
    vid = _write_video(tmp_path / "case_video_clear.mp4", [mt.render_frame(case, i) for i in range(6)])
    out = tmp_path / "out"
    calls = []
    report = mt.run_all([img], [vid], out_dir=out, progress_cb=lambda d, t, n: calls.append((d, t, n)))
    assert (out / "test_case_belok_0.jpg").is_file()
    assert (out / "test_case_belok_0_mask.jpg").is_file()
    assert (out / "test_case_video_clear.mp4").is_file()
    assert (out / "test_report.txt").is_file()
    assert len(report) == 2
    assert calls[0] == (0, 2, "case_belok_0.jpg") and calls[-1] == (2, 2, "")


# ---------------------------------------------------------------------------
# samples/ harus sesuai dengan generator
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not SAMPLES.is_dir(), reason="samples/ tidak ada")
def test_samples_images_match_generator():
    for case in mt.CASES:
        p = SAMPLES / f"{case['name']}.jpg"
        assert p.is_file(), f"{p.name} hilang — jalankan python make_tests.py"
        ref = mt.add_noise(mt.render_case(case), case.get("noise", 0), mt.case_rng(case["name"]))
        got = cv2.imread(str(p))
        assert got is not None and got.shape == ref.shape
        # struktur harus sama; noise dikecilkan dulu supaya tidak ikut terukur
        a = cv2.GaussianBlur(got, (0, 0), 3).astype(np.float32)
        b = cv2.GaussianBlur(ref, (0, 0), 3).astype(np.float32)
        assert np.abs(a - b).max() < 8.0, p.name
        if case.get("noise", 0) == 0:
            d = np.abs(got.astype(np.int16) - ref.astype(np.int16))
            assert d.mean() < 0.5 and d.max() < 16, p.name    # hanya artefak JPG


@pytest.mark.skipif(not SAMPLES.is_dir(), reason="samples/ tidak ada")
def test_samples_videos_match_generator():
    for case in mt.VIDEO_CASES:
        p = SAMPLES / f"{case['name']}.mp4"
        assert p.is_file(), f"{p.name} hilang — jalankan python make_tests.py"
        cap = cv2.VideoCapture(str(p))
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == case["frames"]
        frames = _video_frames(case)
        for i, ref, _, _ in frames:
            ok, got = cap.read()
            assert ok, f"{p.name} frame {i}"
            if i % 15 and i != case["frames"] - 1:
                continue
            # toleransi longgar karena kompresi mp4v menggeser tingkat abu-abu beberapa
            # satuan; marka yang bergeser 1 px saja sudah menghasilkan selisih > 20
            a = cv2.GaussianBlur(cv2.cvtColor(got, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
            b = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (0, 0), 2).astype(np.float32)
            d = np.abs(a - b)
            assert d.max() < 16.0 and d.mean() < 4.0, f"{p.name} frame {i}: {d.max():.1f} / {d.mean():.2f}"
        cap.release()


# ---------------------------------------------------------------------------
# web_app
# ---------------------------------------------------------------------------
def _wait(fn, timeout=60.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        value = fn()
        if value:
            return value
        time.sleep(0.05)
    raise AssertionError("timeout")


@pytest.fixture()
def web_client(tmp_path, monkeypatch):
    import web_app

    up, res = tmp_path / "uploads", tmp_path / "results"
    up.mkdir()
    res.mkdir()
    monkeypatch.setattr(web_app, "UPLOAD_DIR", up)
    monkeypatch.setattr(web_app, "RESULT_DIR", res)
    with web_app.JOBS_LOCK:
        web_app.JOBS.clear()
    return web_app, web_app.app.test_client(), up, res


def test_web_index_and_errors(web_client):
    _, c, _, _ = web_client
    assert c.get("/").status_code == 200
    r = c.get("/tidak-ada")
    assert r.status_code == 302 and "tidak+ditemukan" in r.headers["Location"]
    r = c.post("/process", data={}, content_type="multipart/form-data")
    assert r.status_code == 302 and "File+tidak+dipilih" in r.headers["Location"]
    r = c.post("/process", data={"file": (io.BytesIO(b"x"), "a.txt")}, content_type="multipart/form-data")
    assert r.status_code == 302 and "Format+tidak+didukung" in r.headers["Location"]


def test_web_image_job_survives_restart(web_client):
    web_app, c, up, res = web_client
    data = _jpg_bytes(_render("case_clear", jpeg=True))
    r = c.post("/process", data={"file": (io.BytesIO(data), "jalan ками.jpg")},
               content_type="multipart/form-data")
    assert r.status_code == 302
    job_id = r.headers["Location"].rsplit("/", 1)[-1]
    assert len(list(up.iterdir())) == 1

    def done():
        s = c.get(f"/status/{job_id}").get_json()
        return s if s["status"] in ("done", "error") else None

    status = _wait(done)
    assert status["status"] == "done", status
    assert "logs" not in status and "input_path" not in status
    assert status["filename"] == "jalan ками.jpg"
    assert c.get(status["result_url"]).status_code == 200
    page = c.get(f"/job/{job_id}")
    assert page.status_code == 200 and b"Hasil selesai" in page.data and b"Masker deteksi" in page.data

    with web_app.JOBS_LOCK:      # simulasi restart server
        web_app.JOBS.clear()
    again = c.get(f"/status/{job_id}").get_json()
    assert again["status"] == "done" and again["result_url"] == status["result_url"]
    assert c.get(f"/job/{job_id}").status_code == 200
    assert c.get("/status/deadbeef").status_code == 404


def test_web_prunes_old_jobs_and_files(web_client):
    web_app, _, up, res = web_client
    now = time.time()
    n_done = web_app.KEEP_RESULTS + 5
    with web_app.JOBS_LOCK:
        for i in range(n_done):
            jid = f"{i:012x}"
            web_app.JOBS[jid] = {
                "id": jid, "status": "done", "created_at": now + i,
                "result": f"{jid}_result.mp4", "result_mask": f"{jid}_mask.jpg",
            }
        web_app.JOBS["abcabcabcabc"] = {"id": "abcabcabcabc", "status": "running", "created_at": 0.0}
    for i in range(n_done):
        jid = f"{i:012x}"
        for name in (f"{jid}_result.mp4", f"{jid}_mask.jpg", f"{jid}_job.json"):
            (res / name).write_bytes(b"x")
            os.utime(res / name, (now + i, now + i))
    for i in range(web_app.KEEP_UPLOADS + 3):
        (up / f"u{i:02d}.jpg").write_bytes(b"x")
        os.utime(up / f"u{i:02d}.jpg", (now + i, now + i))
    (res / "test_case_belok_0.jpg").write_bytes(b"x")
    (res / "0123456789ab_result.mp4").write_bytes(b"x")     # yatim: tanpa job json

    web_app._prune_old_files()
    with web_app.JOBS_LOCK:
        ids = set(web_app.JOBS)
    assert len(ids) == web_app.KEEP_RESULTS + 1       # 40 job selesai + 1 yang sedang berjalan
    assert "abcabcabcabc" in ids                     # job berjalan tidak pernah dibuang
    assert f"{0:012x}" not in ids and f"{n_done - 1:012x}" in ids
    assert len(list(res.glob("*_job.json"))) == web_app.KEEP_RESULTS
    assert len(list(res.glob("*_result.mp4"))) == web_app.KEEP_RESULTS
    assert not list(res.glob("*_mask.jpg")) or all(p.name[:12] in ids for p in res.glob("*_mask.jpg"))
    assert not (res / "0123456789ab_result.mp4").exists()
    assert (res / "test_case_belok_0.jpg").exists()  # hasil galeri uji tidak pernah dipangkas
    assert len(list(up.iterdir())) == web_app.KEEP_UPLOADS


def test_web_prune_keeps_running_and_fresh_job(web_client):
    web_app, _, up, res = web_client
    now = time.time()
    with web_app.JOBS_LOCK:
        for i in range(web_app.KEEP_RESULTS + 2):
            jid = f"{i:012x}"
            web_app.JOBS[jid] = {"id": jid, "status": "done", "created_at": now + i,
                                 "result": f"{jid}_result.mp4"}
        web_app.JOBS["aaaaaaaaaaaa"] = {"id": "aaaaaaaaaaaa", "status": "running", "created_at": 0.0,
                                        "_in": "aaaaaaaaaaaa_clip.mp4"}
    (up / "aaaaaaaaaaaa_clip.mp4").write_bytes(b"x")
    os.utime(up / "aaaaaaaaaaaa_clip.mp4", (0, 0))            # unggahan tertua
    for i in range(web_app.KEEP_UPLOADS):
        (up / f"u{i:02d}.jpg").write_bytes(b"x")
    for i in range(web_app.KEEP_RESULTS + 2):
        (res / f"{i:012x}_result.mp4").write_bytes(b"x")
        os.utime(res / f"{i:012x}_result.mp4", (now + i, now + i))

    web_app._prune_old_files(keep="000000000001")            # job yang baru saja selesai
    with web_app.JOBS_LOCK:
        ids = set(web_app.JOBS)
    assert "aaaaaaaaaaaa" in ids and "000000000001" in ids
    assert (up / "aaaaaaaaaaaa_clip.mp4").exists()            # unggahan job berjalan terlindung
    assert (res / "000000000001_result.mp4").exists()


def test_web_video_job(web_client, tmp_path):
    _, c, _, _ = web_client
    case = _video_case("case_video_clear")
    src = _write_video(tmp_path / "src.mp4", [mt.render_frame(case, i) for i in range(10)])
    r = c.post("/process", data={"file": (io.BytesIO(src.read_bytes()), "clip.mp4")},
               content_type="multipart/form-data")
    job_id = r.headers["Location"].rsplit("/", 1)[-1]

    def done():
        s = c.get(f"/status/{job_id}").get_json()
        return s if s["status"] in ("done", "error") else None

    status = _wait(done)
    assert status["status"] == "done", status
    assert status["processed_frames"] == 10
    assert c.get(status["result_url"]).status_code == 200


def test_web_tests_page_runs_samples(web_client, tmp_path, monkeypatch):
    web_app, c, _, res = web_client
    samples = tmp_path / "samples"
    samples.mkdir()
    write_image(samples / "case_belok_0.jpg", _render("case_belok_0"))
    case = _video_case("case_video_clear")
    _write_video(samples / "case_video_clear.mp4", [mt.render_frame(case, i) for i in range(6)])
    monkeypatch.setattr(web_app, "SAMPLES_DIR", samples)

    page = c.get("/tests")
    assert page.status_code == 200 and b"belum diproses" in page.data
    assert c.post("/tests/run").status_code == 302

    def finished():
        s = c.get("/tests/status").get_json()
        return s if s["status"] in ("done", "error") else None

    state = _wait(finished)
    assert state["status"] == "done" and state["total"] == 2
    page = c.get("/tests")
    assert b"test_case_belok_0.jpg" in page.data and b"test_case_belok_0_mask.jpg" in page.data
    assert b"test_case_video_clear.mp4" in page.data
    assert (res / "test_case_belok_0.jpg").is_file()


# ---------------------------------------------------------------------------
# live_app
# ---------------------------------------------------------------------------
@pytest.fixture()
def live_client(tmp_path, monkeypatch):
    import live_app

    up, res = tmp_path / "uploads", tmp_path / "results"
    up.mkdir()
    res.mkdir()
    monkeypatch.setattr(live_app, "UPLOAD_DIR", up)
    monkeypatch.setattr(live_app, "RESULT_DIR", res)
    with live_app.SESSIONS_LOCK:
        live_app.SESSIONS.clear()
    with live_app.JOBS_LOCK:
        live_app.JOBS.clear()
    return live_app, live_app.app.test_client(), up, res


def test_live_index(live_client):
    _, c, _, _ = live_client
    page = c.get("/")
    assert page.status_code == 200 and b"data-target-width" in page.data
    assert c.get("/tidak-ada").status_code == 404


def test_live_frame_session(live_client):
    _, c, _, _ = live_client
    frame = cv2.resize(_render("case_clear", jpeg=True), (640, 360))
    data = _jpg_bytes(frame)
    r = c.post("/live/frame", data={"frame": (io.BytesIO(data), "f.jpg")}, content_type="multipart/form-data")
    assert r.status_code == 200
    p = r.get_json()
    assert p["w"] == 640 and p["h"] == 360
    assert p["sid"] and p["left"] and p["right"]
    assert not p["left_estimated"] and not p["right_estimated"]
    assert p["title"] and isinstance(p["server_ms"], float)

    r2 = c.post("/live/frame", data={"frame": (io.BytesIO(data), "f.jpg"), "sid": p["sid"]},
                content_type="multipart/form-data")
    assert r2.get_json()["sid"] == p["sid"]

    r3 = c.post("/live/frame", data={"frame": (io.BytesIO(data), "f.jpg"), "sid": "bukan sid!"},
                content_type="multipart/form-data")
    assert r3.status_code == 200 and r3.get_json()["sid"] != "bukan sid!"

    assert c.post("/live/frame", data={}, content_type="multipart/form-data").status_code == 400
    assert c.post("/live/frame", data={"frame": (io.BytesIO(b""), "f.jpg")},
                  content_type="multipart/form-data").status_code == 400
    assert c.post("/live/frame", data={"frame": (io.BytesIO(b"bukan gambar"), "f.jpg")},
                  content_type="multipart/form-data").status_code == 400
    r = c.post("/live/frame", data={"frame": (io.BytesIO(_jpeg_bomb()), "f.jpg")},
               content_type="multipart/form-data")
    assert r.status_code == 413 and "terlalu besar" in r.get_json()["error"]


def test_live_prunes_old_jobs(live_client):
    live_app, _, up, res = live_client
    now = time.time()
    n_done = live_app.KEEP_JOBS + 3
    with live_app.JOBS_LOCK:
        for i in range(n_done):
            jid = f"{i:012x}"
            in_p, out_p = up / f"{jid}_clip.mp4", res / f"{jid}_result.mp4"
            in_p.write_bytes(b"x")
            out_p.write_bytes(b"x")
            os.utime(in_p, (now + i, now + i))
            live_app.JOBS[jid] = {"id": jid, "status": "done", "created_at": now + i,
                                  "in_path": str(in_p), "out_path": str(out_p)}
        live_app.JOBS["abcabcabcabc"] = {"id": "abcabcabcabc", "status": "running", "created_at": 0.0,
                                         "in_path": str(up / "abcabcabcabc_clip.mp4")}
    (up / "abcabcabcabc_clip.mp4").write_bytes(b"x")
    os.utime(up / "abcabcabcabc_clip.mp4", (0, 0))           # unggahan tertua

    live_app._prune_jobs()
    with live_app.JOBS_LOCK:
        ids = set(live_app.JOBS)
    assert len(ids) == live_app.KEEP_JOBS + 1
    assert "abcabcabcabc" in ids                             # job berjalan tidak pernah dibuang
    assert f"{0:012x}" not in ids and f"{n_done - 1:012x}" in ids
    assert not (up / f"{0:012x}_clip.mp4").exists()
    assert not (res / f"{0:012x}_result.mp4").exists()
    assert (res / f"{n_done - 1:012x}_result.mp4").exists()
    assert (up / "abcabcabcabc_clip.mp4").exists()            # unggahan job berjalan terlindung
    assert len(list(up.iterdir())) == live_app.KEEP_UPLOADS + 1


def test_live_file_image_and_video(live_client, tmp_path):
    _, c, up, _ = live_client
    r = c.post("/live/file", data={"file": (io.BytesIO(_jpg_bytes(_render("case_belok_360"))), "jalan ками.jpg")},
               content_type="multipart/form-data")
    assert r.status_code == 200
    p = r.get_json()
    assert p["kind"] == "image" and p["w"] == 1280 and p["h"] == 720
    assert p["left"] and p["right"]
    assert not list(up.iterdir())          # gambar tidak disimpan di server

    assert c.post("/live/file", data={"file": (io.BytesIO(b"x"), "a.txt")},
                  content_type="multipart/form-data").status_code == 400
    assert c.post("/live/file", data={"file": (io.BytesIO(b"bukan gambar"), "a.jpg")},
                  content_type="multipart/form-data").status_code == 400
    assert not list(up.iterdir())

    case = _video_case("case_video_clear")
    src = _write_video(tmp_path / "src.mp4", [mt.render_frame(case, i) for i in range(10)])
    r = c.post("/live/file", data={"file": (io.BytesIO(src.read_bytes()), "clip.mp4")},
               content_type="multipart/form-data")
    job = r.get_json()["job"]

    def done():
        d = c.get(f"/live/job/{job}").get_json()
        return d if d["status"] in ("done", "error") else None

    d = _wait(done)
    assert d["status"] == "done", d
    assert d["frames"] == 10 and "in_path" not in d and "out_path" not in d
    assert d["result_url"].startswith("/results/")
    assert c.get(d["result_url"]).status_code == 200
    assert c.get("/live/job/tidak-ada").status_code == 404
