#!/usr/bin/env python3
"""
Deteksi jalur v3 — akurasi tikungan, kestabilan antar-frame, laporan jujur.

Mesin ini tidak memakai model AI: masker warna -> window search -> fit polinomial
derajat <= 2 yang distabilkan antar-frame. Bisa jalan di perangkat kecil.

Perubahan penting dibanding v2.1:
- marka yang terpotong tepi miring ROI **ditumbuhkan** ke luar ROI, jadi tikungan
  tajam yang markanya keluar ke samping tetap terukur (sebelumnya galat 19-37 px);
- fit dilakukan pada **pusat marka per baris**, bukan pada ribuan piksel yang
  saling berkorelasi: lebih stabil secara numerik dan tidak mudah "mengecil";
- derajat polinomial dipilih lewat **seleksi model** (sisa galat + deviasi), bukan
  ambang span biner;
- **gerbang struktur**: sebaran piksel di sekitar kurva harus sempit (garis
  memanjang). Frame noise / gumpalan acak ditolak, bukan dilaporkan "kuat";
- sisi yang tidak terlihat, kurva yang diekstrapolasi, dan data tipis
  **dilaporkan** apa adanya di overlay dan di `info`;
- deteksi berjalan pada frame yang di-resize (`proc_width`), lalu koefisien
  dikembalikan ke resolusi asli.

Catatan: ini deteksi *garis marka*, bukan pemahaman jalan penuh.
"""

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

__all__ = ["LaneDetector", "DEFAULT_PROC_WIDTH"]

# Lebar kerja default. Frame lebih lebar di-resize dulu supaya cepat; koefisien
# dikembalikan ke resolusi asli. 960 dipilih karena selisih kurvanya terhadap
# resolusi penuh < 1 px pada seluruh fixture (diuji di tests/test_lane.py::test_proc_width).
DEFAULT_PROC_WIDTH = 960

# Lebar acuan untuk parameter piksel (margin, minpix, ambang jumlah piksel).
_REF_WIDTH = 1280.0


class LaneDetector:
    # ---------- ambang bukti ----------
    MIN_ROWS = 4            # baris minimum untuk fit (potongan pendek -> 4 baris PCA)
    MIN_SPAN_PCT = 4.0      # rentang vertikal minimum (% tinggi)
    QUAD_MIN_ROWS = 8       # syarat minimum mencoba derajat 2 (2 potongan x 4 baris)
    QUAD_MIN_SPAN_PCT = 8.0
    QUAD_GAIN = 0.75        # sisa galat kuadratik harus turun >= 25%
    QUAD_MIN_DEV_PCT = 0.2  # deviasi kuadratik vs garis lurus minimum (% lebar)
    IRLS_ITERS = 4
    REFIT_ITERS = 3         # pengulangan "ambil ulang piksel di sekitar kurva"
    CURV_SIGMA_PCT = 2.0    # simpangan baku prior kelengkungan (% lebar frame)
    # filter temporal: bobot nilai baru di u = 0.62 / 0.80 / 1.0 (titik atas
    # paling dihaluskan: marka di jauh lebih tipis dan lebih berisik)
    SMOOTH_ALPHAS = (0.40, 0.55, 0.65)
    U_TOP = 0.62            # baris acuan atas untuk lebar jalur & dukungan marka
    VP_U = 0.42             # baris titik hilang yang diasumsikan saat menebak sisi hilang
    TREND_GAIN = 0.25      # 0 = tanpa suku tren; 1 = peredam kritis (tanpa lag)
    MIN_SUPPORT = 0.08      # bagian kurva yang harus benar-benar di atas marka
    REACQUIRE_AFTER = 3     # lompatan besar yang konsisten -> diterima lagi
    EXTRAP_MIN_PCT = 10.0   # bagian kurva di luar rentang pengamatan -> "ekstapolasi"
    THIN_SPAN_PCT = 15.0    # span di bawah ini -> "data tipis"
    THIN_ROWS = 12

    def __init__(
        self,
        n_windows: int = 9,
        margin: int = 100,
        minpix: int = 40,
        smooth_alpha: float = 0.45,
        max_missing: int = 8,
        estimate_missing: bool = True,
        max_jump_pct: float = 4.0,
        color_min_v: int = 145,
        color_max_s: int = 70,
        proc_width: Optional[int] = DEFAULT_PROC_WIDTH,
        grow_roi: bool = True,
    ):
        """
        margin / minpix / smooth_alpha / max_jump_pct / color_* tetap seperti v2.1.
        proc_width: lebar kerja deteksi (None = resolusi asli).
        grow_roi: tumbuhkan marka yang terpotong tepi miring ROI.
        """
        self.n_windows = n_windows
        self.margin = margin
        self.minpix = minpix
        self.smooth_alpha = smooth_alpha
        self.max_missing = max_missing
        self.estimate_missing = estimate_missing
        self.max_jump_pct = max_jump_pct
        self.color_min_v = color_min_v
        self.color_max_s = color_max_s
        self.proc_width = proc_width
        self.grow_roi = grow_roi

        # koefisien selalu derajat 2 dalam koordinat ternormalisasi u = y / h:
        #   x(u) = c[0]*u^2 + c[1]*u + c[2]      (c[0] = 0 untuk garis lurus)
        # dengan x dalam piksel pada resolusi ASLI frame.
        self.h = 1
        self.w = 1
        self._frame_size: Optional[Tuple[int, int]] = None
        self.reset()

    # ---------- state ----------
    def reset(self) -> None:
        """Lupakan semua ingatan antar-frame (dipakai saat resolusi berubah)."""
        self.left_coeff: Optional[np.ndarray] = None
        self.right_coeff: Optional[np.ndarray] = None
        self.left_missing = 0
        self.right_missing = 0
        self.left_quality = 0.0
        self.right_quality = 0.0
        self.left_span_pct = 0.0
        self.right_span_pct = 0.0
        self.lane_w_bottom: Optional[float] = None
        self.lane_w_top: Optional[float] = None
        self.lane_w_samples = 0
        self.lane_w_mirror = False
        self.left_estimated = False
        self.right_estimated = False
        self.left_stale = False
        self.right_stale = False
        self.left_draw: Optional[np.ndarray] = None
        self.right_draw: Optional[np.ndarray] = None
        self.left_meta: Dict = {}
        self.right_meta: Dict = {}
        self._reject = {"L": 0, "R": 0}
        self._points = {"L": 0, "R": 0}
        self._side_rows: Dict[str, Optional[np.ndarray]] = {"L": None, "R": None}
        self._curv_src = {"L": "", "R": ""}
        self._trend = {"L": np.zeros(3), "R": np.zeros(3)}
        self._mask_grown = False
        self._roi = self.roi_vertices(1, 1)

    def _setup(self, h: int, w: int) -> None:
        """Parameter yang bergantung resolusi, dihitung ulang per frame."""
        self.h, self.w = h, w
        k = w / _REF_WIDTH
        self._margin_px = max(24, int(round(self.margin * k)))
        self._minpix_px = max(12, int(round(self.minpix * k)))
        self._min_pixels = max(60, int(round(150 * k)))
        self._max_sigma = max(8.0, 0.02 * w)
        self._irls_scale = max(4.0, 0.008 * h)
        self._blob_min_area = max(25, int(0.00006 * w * h))
        self._support_tol = max(10.0, 0.015 * w)
        self._curv_sigma = max(1.0, self.CURV_SIGMA_PCT / 100.0 * w)

    def _rescale(self, k: float) -> None:
        """Skala semua koefisien (x dalam piksel) dengan faktor k."""
        for name in ("left_coeff", "right_coeff", "left_draw", "right_draw"):
            c = getattr(self, name)
            if c is not None:
                setattr(self, name, np.asarray(c, dtype=np.float64) * k)
        if self.lane_w_bottom is not None:
            self.lane_w_bottom *= k
        if self.lane_w_top is not None:
            self.lane_w_top *= k
        for side in ("L", "R"):
            self._trend[side] = self._trend[side] * k

    # ---------- ROI ----------
    @staticmethod
    def roi_vertices(h: int, w: int) -> np.ndarray:
        if h > w:  # portrait
            return np.array([[
                (int(w * 0.02), h),
                (int(w * 0.20), int(h * 0.52)),
                (int(w * 0.80), int(h * 0.52)),
                (int(w * 0.98), h),
            ]], dtype=np.int32)
        return np.array([[
            (int(w * 0.02), h),
            (int(w * 0.30), int(h * 0.58)),
            (int(w * 0.70), int(h * 0.58)),
            (int(w * 0.98), h),
        ]], dtype=np.int32)

    @staticmethod
    def roi_vertices_wide(h: int, w: int) -> np.ndarray:
        """ROI yang diperlebar ke samping. Hanya dipakai untuk menumbuhkan marka
        yang sudah terlihat di ROI dasar tetapi terpotong tepi miringnya — supaya
        tikungan tajam tidak kehilangan bagian marka yang masih ada di layar."""
        top = 0.52
        return np.array([[
            (0, h),
            (int(w * 0.03), int(h * top)),
            (int(w * 0.97), int(h * top)),
            (w, h),
        ]], dtype=np.int32)

    def _outside_roi(self, coeff: Optional[np.ndarray], roi: np.ndarray) -> bool:
        """Apakah kurva yang dilacak sudah keluar dari ROI dasar?"""
        if coeff is None:
            return False
        poly = roi[0]
        for u in np.linspace(self.U_TOP, 1.0, 13):
            x = float(np.polyval(coeff, u))
            y = float(u * self.h)
            if cv2.pointPolygonTest(poly, (x, y), False) < 0:
                return True
        return False

    # ---------- bantu ----------
    def _x(self, coeff: Optional[np.ndarray], y: float) -> float:
        """Evaluasi garis pada posisi y (piksel) memakai koefisien ternormalisasi."""
        if coeff is None:
            return float("nan")
        return float(np.polyval(coeff, float(y) / float(self.h)))

    def _slope(self, coeff: Optional[np.ndarray], y: float) -> float:
        """dx/dy (piksel per piksel) di posisi y."""
        if coeff is None:
            return float("nan")
        c = np.asarray(coeff, dtype=np.float64)
        d = np.polyder(c)  # turunan terhadap u
        return float(np.polyval(d, float(y) / float(self.h)) / float(self.h))

    # ---------- masker warna ----------
    def _color(self, frame: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        h_ch, s_ch, v_ch = cv2.split(hsv)
        white = ((s_ch < self.color_max_s) & (v_ch > self.color_min_v)).astype(np.uint8) * 255
        yellow = ((h_ch > 12) & (h_ch < 40) & (s_ch > 80) & (v_ch > 90)).astype(np.uint8) * 255
        return cv2.bitwise_or(white, yellow)

    @staticmethod
    def _clean(mask: np.ndarray) -> np.ndarray:
        k = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        return cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)

    @staticmethod
    def _poly_mask(shape: Tuple[int, int], poly: np.ndarray) -> np.ndarray:
        m = np.zeros(shape, np.uint8)
        cv2.fillPoly(m, poly, 255)
        return m

    def color_mask(self, frame: np.ndarray, roi: np.ndarray) -> np.ndarray:
        """Masker marka (putih/kuning terang) di dalam ROI."""
        h, w = frame.shape[:2]
        return cv2.bitwise_and(self._clean(self._color(frame)), self._poly_mask((h, w), roi))

    def _grow_mask(self, full: np.ndarray, base: np.ndarray, roi: np.ndarray) -> np.ndarray:
        """Tambahkan piksel marka di luar ROI yang menyambung dengan marka yang
        terpotong tepi miring ROI. Tepi atas (horizon) tidak pernah dilewati."""
        h, w = base.shape[:2]
        wide = self._poly_mask((h, w), self.roi_vertices_wide(h, w))
        ext = cv2.bitwise_and(full, wide)
        if not ext.any():
            return base
        v = roi[0]
        edge = np.zeros((h, w), np.uint8)
        thick = max(3, int(round(w * 0.006)))
        cv2.line(edge, (int(v[0][0]), int(v[0][1])), (int(v[1][0]), int(v[1][1])), 255, thick)
        cv2.line(edge, (int(v[3][0]), int(v[3][1])), (int(v[2][0]), int(v[2][1])), 255, thick)
        n, labels = cv2.connectedComponents(ext, connectivity=8)
        if n <= 1:
            return base
        touch = np.unique(labels[(base > 0) & (edge > 0)])
        touch = touch[touch > 0]
        # Marka yang sudah dilacak tetapi sekarang berada di luar ROI dasar (tikungan
        # tajam membuat marka pendek pindah ke tepi layar): sertakan potongan yang
        # memotong pita di sekitar kurva terakhir. Tanpa ini, begitu potongan itu
        # lepas seluruhnya dari ROI dasar ia tidak pernah ditemukan lagi.
        top_y = float(self.roi_vertices_wide(h, w)[0][1][1])
        for side, coeff in (("L", self.left_coeff), ("R", self.right_coeff)):
            est = self.left_estimated if side == "L" else self.right_estimated
            stale = self.left_stale if side == "L" else self.right_stale
            if coeff is None or est or stale or not self._outside_roi(coeff, roi):
                continue
            us = np.linspace(top_y / float(h), 1.0, 24)
            pts = np.stack([np.polyval(coeff, us), us * float(h)], axis=1)
            band = np.zeros((h, w), np.uint8)
            cv2.polylines(
                band, [np.round(pts).astype(np.int32)], False, 255, 2 * self._margin_px
            )
            near = np.unique(labels[(band > 0) & (ext > 0)])
            touch = np.union1d(touch, near[near > 0])
        if len(touch) == 0:
            return base
        keep = np.zeros(n, bool)
        keep[touch] = True
        out = base.copy()
        out[keep[labels]] = 255
        return out

    # ---------- pencarian jendela ----------
    def _histogram_bases(self, mask: np.ndarray) -> Tuple[int, int]:
        h, w = mask.shape[:2]
        hist = np.sum(mask[int(h * 0.65):, :], axis=0)
        mid = w // 2
        left = int(np.argmax(hist[:mid])) if hist[:mid].any() else int(w * 0.25)
        right = mid + int(np.argmax(hist[mid:])) if hist[mid:].any() else int(w * 0.75)
        return left, right

    def _windows(self, mask: np.ndarray, lx: int, rx: int) -> Tuple[np.ndarray, np.ndarray]:
        h, w = mask.shape[:2]
        win_h = max(1, int((h * 0.45) / self.n_windows))
        margin = self._margin_px
        minpix = self._minpix_px
        left_pts: List[Tuple[int, int]] = []
        right_pts: List[Tuple[int, int]] = []

        nz_y, nz_x = mask.nonzero()
        for i in range(self.n_windows):
            y_high = h - i * win_h
            y_low = max(0, y_high - win_h)
            band = (nz_y >= y_low) & (nz_y < y_high)
            for side, cx, store in (("L", lx, left_pts), ("R", rx, right_pts)):
                x_lo = max(0, cx - margin)
                x_hi = min(w, cx + margin)
                sel = band & (nz_x >= x_lo) & (nz_x < x_hi)
                xs = nz_x[sel]
                ys = nz_y[sel]
                if len(xs) > minpix:
                    cx = int(np.mean(xs))
                    if side == "L":
                        lx = cx
                    else:
                        rx = cx
                    store.extend(zip(xs.tolist(), ys.tolist()))
        return (
            np.array(left_pts, dtype=np.float64).reshape(-1, 2),
            np.array(right_pts, dtype=np.float64).reshape(-1, 2),
        )

    def _window_search(self, mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        lb, rb = self._histogram_bases(mask)
        lp, rp = self._windows(mask, lb, rb)

        # pencarian berbasis prediksi hanya dipakai kalau cara biasa gagal
        # (mencegah garis "ikut bergeser" mengikuti jendela sendiri)
        if len(lp) + len(rp) < 0.25 * self.w and (self.left_coeff is not None or self.right_coeff is not None):
            pl = lb
            pr = rb
            if self.left_coeff is not None and not self.left_estimated:
                pl = int(np.clip(self._x(self.left_coeff, self.h - 2), -self.w, 2 * self.w))
            if self.right_coeff is not None and not self.right_estimated:
                pr = int(np.clip(self._x(self.right_coeff, self.h - 2), -self.w, 2 * self.w))
            lp2, rp2 = self._windows(mask, pl, pr)
            if len(lp2) + len(rp2) > len(lp) + len(rp):
                lp, rp = lp2, rp2
        return lp, rp

    # ---------- pusat marka per baris ----------
    @staticmethod
    def _rows_from_points(pts: np.ndarray) -> Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Ringkas cloud piksel (x, y) menjadi (pusat_x, y, lebar_run) per baris.

        Mengembalikan (baris, piksel) dengan piksel sudah urut per (y, x).
        """
        if pts is None or len(pts) == 0:
            return np.empty((0, 3), dtype=np.float64), (np.empty(0), np.empty(0))
        order = np.lexsort((pts[:, 0], pts[:, 1]))
        xs = pts[order, 0].astype(np.float64)
        ys = pts[order, 1].astype(np.float64)
        yi = ys.astype(np.int64)
        first = np.flatnonzero(np.r_[True, yi[1:] != yi[:-1]])
        xmin = np.minimum.reduceat(xs, first)
        xmax = np.maximum.reduceat(xs, first)
        # pusat geometris run piksel [xmin..xmax]: (xmin + xmax + 1) / 2
        rows = np.stack([(xmin + xmax + 1.0) / 2.0, ys[first], xmax - xmin + 1.0], axis=1)
        return rows, (xs, ys)

    @staticmethod
    def _trim_caps(widths: np.ndarray, plateau: float) -> Tuple[int, int]:
        """Rentang [awal, akhir) baris setelah membuang ujung bulat marka.

        Ujung marka putus-putus dipotong tegak lurus sumbunya, jadi lebar run per
        baris di dekat ujung itu menyempit cepat dan pusatnya bergeser ke arah
        badan marka — cukup untuk menarik kemiringan garis pada marka pendek.
        Baris yang menyempit cepat (di bawah 0.95 x lebar plateau dan tumbuh
        >= 1 px dalam 3 baris) dibuang. Marka yang terpotong tepi ROI, atau yang
        menyempit pelan karena perspektif, tidak ikut terbuang.
        """
        n = len(widths)
        limit = 0.95 * plateau
        top = 0
        while top + 3 < n and widths[top] < limit and (widths[top + 3] - widths[top]) >= 1:
            top += 1
        bot = n
        while bot - 3 > top and widths[bot - 1] < limit and (widths[bot - 4] - widths[bot - 1]) >= 1:
            bot -= 1
        return top, bot

    @staticmethod
    def _clean_groups(rows: np.ndarray, pix: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
        """Rapikan baris per potongan marka (grup baris berurutan).

        - potongan panjang: pakai pusat per baris setelah ujung bulat dibuang;
        - potongan pendek: pakai arah sumbu utama (PCA) pikselnya, yang tidak bias
          oleh ujung bulat, sebagai 4 baris sintetis di sepanjang sumbu itu.
        """
        n = len(rows)
        if n < 6:
            return rows
        px, py = pix
        y = rows[:, 1]
        breaks = np.flatnonzero(np.diff(y) > 1)
        starts = np.r_[0, breaks + 1]
        ends = np.r_[breaks + 1, n]
        r0 = np.searchsorted(py, y)
        r1 = np.searchsorted(py, y, side="right")
        out = []
        for s, e in zip(starts, ends):
            m = e - s
            seg = rows[s:e]
            if m < 6:
                out.append(seg)
                continue
            a, b = int(r0[s]), int(r1[e - 1])
            gx, gy = px[a:b], py[a:b]
            # lebar penuh marka: persentil 90 (potongan yang terpotong tepi ROI
            # bisa jadi tidak pernah mencapai lebar penuhnya)
            plateau = float(np.percentile(seg[:, 2], 90))
            t0, t1 = LaneDetector._trim_caps(seg[:, 2], plateau)
            body = seg[t0:t1]
            if len(body) >= 60:
                out.append(body)
                continue
            if len(gx) < 20:
                if len(body) >= 4:
                    out.append(body)
                continue
            cx, cy = float(gx.mean()), float(gy.mean())
            cov = np.cov(np.stack([gx - cx, gy - cy]))
            vals, vecs = np.linalg.eigh(cov)
            vx, vy = vecs[:, int(np.argmax(vals))]
            if abs(float(vy)) < 0.2:      # nyaris datar: bukan marka memanjang
                if len(body) >= 8:
                    out.append(body)
                continue
            sl = float(vx) / float(vy)
            if len(body) >= 4:
                # posisi dari badan marka (pusat baris tak bias), kemiringan dari PCA
                cx, cy = float(body[:, 0].mean()), float(body[:, 1].mean())
                y_lo, y_hi = float(body[0, 1]), float(body[-1, 1])
            else:
                y_lo, y_hi = float(seg[0, 1]), float(seg[-1, 1])
            yy = cy + np.array([-0.3, -0.1, 0.1, 0.3]) * (y_hi - y_lo)
            out.append(np.stack([cx + sl * (yy - cy), yy, np.full(4, plateau)], axis=1))
        if not out:
            return np.empty((0, rows.shape[1]), dtype=np.float64)
        return np.vstack(out)

    def _band_rows(
        self, nz: Tuple[np.ndarray, np.ndarray], coeff: np.ndarray, band: float
    ) -> Optional[Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray], float, float, int]]:
        """Pusat marka per baris di sekitar kurva.

        Untuk setiap baris dipakai potongan (run) piksel yang **paling dekat** dengan
        prediksi kurva, bukan rata-rata semua piksel — jadi mobil putih atau bayangan
        di samping marka tidak ikut menggeser pusatnya.

        Mengembalikan (baris, piksel, y_min, y_max, jumlah_baris_terlihat); y_min/y_max
        dan jumlah baris dihitung dari seluruh run terpilih (sebelum dirapikan).
        """
        ys_all, xs_all = nz
        if len(ys_all) == 0:
            return None
        pred_all = np.polyval(coeff, ys_all / float(self.h))
        keep = np.abs(xs_all - pred_all) <= band
        xs, ys, pred = xs_all[keep], ys_all[keep], pred_all[keep]
        if len(xs) < self._min_pixels:
            return None
        # nz dari np.nonzero sudah urut per (y, x), jadi run = selisih x > 1
        new_run = np.r_[True, (ys[1:] != ys[:-1]) | (xs[1:] - xs[:-1] > 1)]
        idx = np.flatnonzero(new_run)
        ends = np.r_[idx[1:], len(xs)] - 1
        rlen = (xs[ends] - xs[idx] + 1).astype(np.float64)
        rc = xs[idx] + rlen / 2.0               # pusat geometris run
        ry = ys[idx]
        d = np.abs(rc - pred[idx])
        order = np.lexsort((d, ry))
        ry_s = ry[order]
        first = np.r_[True, ry_s[1:] != ry_s[:-1]]
        sel = order[first]
        rows = np.stack([rc[sel], ry[sel].astype(np.float64), rlen[sel]], axis=1)
        run_of_pix = np.repeat(np.arange(len(idx)), ends - idx + 1)
        in_sel = np.zeros(len(idx), bool)
        in_sel[sel] = True
        pm = in_sel[run_of_pix]
        y_min = float(rows[:, 1].min())
        y_max = float(rows[:, 1].max())
        n_seen = int(len(rows))
        rows = self._clean_groups(rows, (xs[pm].astype(np.float64), ys[pm].astype(np.float64)))
        return rows, (xs[pm], ys[pm]), y_min, y_max, n_seen

    # ---------- fitting robust + regularisasi temporal ----------
    def _solve(
        self,
        u: np.ndarray,
        x: np.ndarray,
        base_w: np.ndarray,
        deg: int,
        prior: Optional[np.ndarray],
    ) -> Optional[np.ndarray]:
        """IRLS berbobot Cauchy dengan prior Gaussian yang lemah pada kelengkungan.

        Prior (bentuk frame sebelumnya) hanya dipasang pada koefisien kelengkungan
        dan diberi *presisi absolut* 1/sigma^2: ia ikut bicara kalau data memang
        tidak cukup untuk menentukan kelengkungan (span pendek / sedikit baris),
        dan nyaris tidak berpengaruh pada marka panjang. Kemiringan dan posisi
        selalu mengikuti data — kalau kemiringan ikut di-regularisasi, marka pendek
        (satu potongan putus-putus) akan "menempel" pada kemiringan lama dan
        deteksi tertinggal puluhan frame.
        """
        A = np.stack([u ** k for k in range(deg, -1, -1)], axis=1)

        p = None
        lam = np.zeros(deg + 1)
        if prior is not None and deg == 2:
            p = np.asarray(prior, dtype=np.float64)
            if len(p) > 3:
                p = p[-3:]
            elif len(p) < 3:
                # naikkan derajat: kelengkungan awal 0
                p = np.concatenate([np.zeros(3 - len(p)), p])
            # bobot dinormalisasi (rata-rata 1) supaya sigma bermakna konsisten
            lam[0] = 1.0 / (self._curv_sigma ** 2)

        w = base_w.copy()
        c = None
        for _ in range(self.IRLS_ITERS):
            Aw = A * w[:, None]
            M = Aw.T @ A
            b = Aw.T @ x
            if p is not None:
                M = M + np.diag(lam)
                b = b + lam * p
            M = M + 1e-9 * np.eye(deg + 1)
            try:
                c = np.linalg.solve(M, b)
            except np.linalg.LinAlgError:
                return None
            r = np.abs(A @ c - x)
            w = base_w / (1.0 + (r / self._irls_scale) ** 2)

        if c is None or not np.all(np.isfinite(c)):
            return None
        c = np.asarray(c, dtype=np.float64)
        # batasi kelengkungan yang tidak masuk akal (deg2 tidak bisa membentuk S)
        if deg == 2:
            limit = 6.0 * self.w
            c[0] = float(np.clip(c[0], -limit, limit))
        return c

    def _quadratic_wins(
        self, u: np.ndarray, x: np.ndarray, c1: np.ndarray, c2: np.ndarray
    ) -> bool:
        """Seleksi model: derajat 2 diterima hanya kalau sisa galatnya turun jelas
        DAN kurvanya benar-benar berbeda dari garis lurus di rentang pengamatan."""
        r1 = x - np.polyval(c1, u)
        r2 = x - np.polyval(c2, u)
        rms1 = float(np.sqrt(np.mean(r1 * r1)))
        rms2 = float(np.sqrt(np.mean(r2 * r2)))
        if not (rms2 < self.QUAD_GAIN * rms1):
            return False
        uu = np.linspace(float(u.min()), float(u.max()), 24)
        dev = float(np.max(np.abs(np.polyval(c2, uu) - np.polyval(c1, uu))))
        return dev >= max(2.0, self.QUAD_MIN_DEV_PCT / 100.0 * self.w)

    def _fit(
        self,
        rows: Optional[np.ndarray],
        prior: Optional[np.ndarray] = None,
        min_span_pct: float = MIN_SPAN_PCT,
        span_hint: Optional[float] = None,
    ) -> Optional[np.ndarray]:
        """Fit polinomial pada pusat marka per baris. Hasil selalu 3 koefisien.

        prior = bentuk kurva frame sebelumnya (regularisasi temporal), boleh None.
        span_hint = rentang vertikal marka yang terlihat (sebelum baris ujung
        dibuang), dipakai untuk syarat minimum span.
        """
        if rows is None or len(rows) < self.MIN_ROWS:
            return None
        x = rows[:, 0].astype(np.float64)
        y = rows[:, 1].astype(np.float64)
        span = float(y.max() - y.min())
        seen = max(span, float(span_hint)) if span_hint is not None else span
        if seen < self.h * min_span_pct / 100.0:
            return None

        u = y / float(self.h)
        if rows.shape[1] > 2:
            base_w = np.sqrt(np.maximum(rows[:, 2].astype(np.float64), 1.0))
        else:
            base_w = np.ones(len(x))
        base_w = base_w / float(np.mean(base_w))

        c1 = self._solve(u, x, base_w, 1, prior)
        if c1 is None:
            return None
        c = c1
        if len(rows) >= self.QUAD_MIN_ROWS and span >= self.h * self.QUAD_MIN_SPAN_PCT / 100.0:
            c2 = self._solve(u, x, base_w, 2, prior)
            if c2 is not None and self._quadratic_wins(u, x, c1, c2):
                c = c2
        if len(c) == 2:
            c = np.array([0.0, c[0], c[1]], dtype=np.float64)
        return c

    def _plausible(self, coeff: np.ndarray, side: str) -> bool:
        """Saringan kasar supaya garis tidak jatuh ke objek yang jelas bukan jalur."""
        w = self.w
        x_top = float(np.polyval(coeff, 0.62))
        x_mid = float(np.polyval(coeff, 0.80))
        x_bot = float(np.polyval(coeff, 1.00))
        if not np.all(np.isfinite([x_top, x_mid, x_bot])):
            return False
        # jalur boleh keluar layar (tikungan tajam), tapi tidak boleh melayang jauh
        if not (-0.6 * w <= x_mid <= 1.6 * w):
            return False
        if not (-0.6 * w <= x_bot <= 1.6 * w):
            return False
        if not (-0.3 * w <= x_top <= 1.3 * w):
            return False
        if side == "L" and x_bot > 0.90 * w:
            return False
        if side == "R" and x_bot < 0.10 * w:
            return False
        # kemiringan di bagian bawah: > 4.5 px/px berarti hampir datar (bukan marka).
        # Catatan: kurva boleh punya titik balik di dalam gambar — marka kiri pada
        # tikungan kanan memang melengkung balik ke arah tengah jalan.
        s2 = self._slope(coeff, self.h - 1)
        if not np.isfinite(s2) or abs(s2) > 4.5:
            return False
        return True

    # ---------- gerbang struktur ----------
    def _perp_sigma(
        self, pix: Optional[Tuple[np.ndarray, np.ndarray]], coeff: np.ndarray
    ) -> float:
        """Sebaran piksel di sekitar kurva (arah tegak lurus), sebagai MAD robust.

        Marka lurus: ~0.3 x tebal marka (4-9 px). Noise/gumpalan acak: puluhan px.
        """
        if pix is None or len(pix[0]) < 10:
            return float("inf")
        xs, ys = pix
        u = ys.astype(np.float64) / float(self.h)
        pred = np.polyval(coeff, u)
        slope = np.polyval(np.polyder(coeff), u) / float(self.h)
        d = np.abs(xs - pred) / np.sqrt(1.0 + slope * slope)
        return float(1.4826 * np.median(d))

    def _quality(self, span: float, n_rows: int, sigma: float) -> float:
        """Kualitas 0..1: rentang + cakupan baris + kerapatan piksel di kurva."""
        span_term = min(1.0, span / (0.30 * self.h))
        cover = min(1.0, (n_rows / max(1.0, span)) / 0.5)  # >= 50% baris terisi = penuh
        tight = float(np.clip(1.0 - sigma / self._max_sigma, 0.0, 1.0))
        return float(0.45 * span_term + 0.30 * cover + 0.25 * tight)

    # ---------- blob / garis putus-putus ----------
    def _blob_candidates(self, mask: np.ndarray, side: str) -> Tuple[List[dict], np.ndarray]:
        h, w = mask.shape[:2]
        n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if area < self._blob_min_area or bh < 4:
                continue
            if bw > w * 0.6:
                continue
            cx, cy = float(cents[i][0]), float(cents[i][1])
            if side == "L" and cx >= w * 0.55:
                continue
            if side == "R" and cx <= w * 0.45:
                continue
            out.append({"cx": cx, "cy": cy, "area": area, "bh": bh, "bw": bw, "label": i})
        return out, labels

    def _blob_seed(
        self,
        mask: np.ndarray,
        side: str,
        prior: Optional[np.ndarray],
    ) -> Tuple[Optional[np.ndarray], float]:
        """Tebakan awal dari potongan marka (dipakai kalau window search gagal)."""
        blobs, labels = self._blob_candidates(mask, side)
        if not blobs:
            return None, 0.0

        if len(blobs) >= 2:
            pts = np.array([[b["cx"], b["cy"]] for b in blobs], dtype=np.float64)
            wts = np.sqrt(np.array([b["area"] for b in blobs], dtype=np.float64))
            rows = np.column_stack([pts, wts])
            c = self._fit(rows, prior, min_span_pct=4.0)
            if c is None:
                return None, 0.0
            # potongan marka harus segaris; sebaran acak (noise) ditolak
            span = float(pts[:, 1].max() - pts[:, 1].min())
            resid = pts[:, 0] - np.polyval(c, pts[:, 1] / float(self.h))
            rms = float(np.sqrt(np.mean(resid * resid)))
            if rms > max(8.0, 0.05 * span):
                return None, 0.0
            q = 0.55 * min(1.0, span / (0.30 * self.h)) + 0.45 * min(1.0, len(blobs) / 6.0)
            return c, float(min(0.95, q))

        # hanya satu potongan
        b = blobs[0]
        if b["cy"] < self.h * 0.70:
            return None, 0.0

        # potongan memanjang (arahnya bisa dipercaya) -> pakai arah potongan itu
        if b["bh"] >= 1.5 * b["bw"] and b["bh"] >= 0.02 * self.h:
            ys, xs = np.nonzero(labels == b["label"])
            if len(xs) < 15:
                return None, 0.0

            sample = np.stack([xs, ys], axis=1).astype(np.float32)
            vx, vy, x0, y0 = cv2.fitLine(sample, cv2.DIST_L2, 0, 0.01, 0.01).ravel()
            if abs(float(vy)) < 1e-3:
                return None, 0.0
            slope = float(vx) / float(vy)  # dx/dy
            if not (0.05 <= abs(slope) <= 6.0):
                return None, 0.0
            if side == "L" and slope > -0.05:
                return None, 0.0
            if side == "R" and slope < 0.05:
                return None, 0.0

            # konversi ke koefisien ternormalisasi (derajat 1)
            a1 = slope * self.h
            a0 = float(x0) - slope * float(y0)
            coeff = np.array([0.0, a1, a0], dtype=np.float64)
            # gabungkan dengan bentuk frame sebelumnya supaya tidak liar
            if prior is not None:
                coeff = 0.5 * np.asarray(prior, dtype=np.float64) + 0.5 * coeff
            return coeff, 0.22

        # potongan pipih/lebar (marka sangat dekat kamera): arahnya tidak bisa
        # dipakai karena garis jadi hampir datar lalu melejit saat diperpanjang.
        # Pakai bentuk frame sebelumnya, atau arahkan ke titik hilang.
        if prior is not None:
            coeff = np.array(prior, dtype=np.float64)
            shift = b["cx"] - self._x(coeff, b["cy"])
            coeff[-1] += shift
            return coeff, 0.25

        vp_y = 0.58 * self.h
        if b["cy"] - vp_y < 0.05 * self.h:
            return None, 0.0
        slope = (b["cx"] - 0.5 * self.w) / (b["cy"] - vp_y)
        if not (0.05 <= abs(slope) <= 6.0):
            return None, 0.0
        if side == "L" and slope > -0.05:
            return None, 0.0
        if side == "R" and slope < 0.05:
            return None, 0.0
        a1 = slope * self.h
        a0 = b["cx"] - slope * b["cy"]
        return np.array([0.0, a1, a0], dtype=np.float64), 0.22

    # ---------- dukungan piksel ----------
    def _support(self, dmap: np.ndarray, coeff: np.ndarray) -> float:
        """Fraksi titik kurva yang dekat dengan piksel marka (putih/kuning)."""
        h, w = dmap.shape[:2]
        tol = self._support_tol
        us = np.linspace(0.62, 1.0, 24)
        xs = np.polyval(coeff, us)
        ys = us * h
        ok = 0
        for x, y in zip(xs, ys):
            xi, yi = int(round(float(x))), int(round(float(y)))
            if 0 <= xi < w and 0 <= yi < h and dmap[yi, xi] <= tol:
                ok += 1
        return ok / float(len(us))

    # ---------- deteksi satu sisi ----------
    def _detect_side(
        self,
        mask: np.ndarray,
        nz: Tuple[np.ndarray, np.ndarray],
        side: str,
        pts: np.ndarray,
        prior: Optional[np.ndarray],
        dmap: np.ndarray,
    ) -> Tuple[Optional[np.ndarray], float, float, Dict, Optional[np.ndarray]]:
        h, w = mask.shape[:2]
        cand = None
        quality = 0.0
        span_pct = 0.0
        self._side_rows[side] = None
        rows: Optional[np.ndarray] = None
        pix: Optional[Tuple[np.ndarray, np.ndarray]] = None
        source = ""
        y_min = 0.0
        y_max = 0.0
        n_seen = 0

        # 1) tebakan awal dari window search
        if pts is not None and len(pts) >= self._min_pixels:
            rows0, pix0 = self._rows_from_points(pts)
            y_min = float(rows0[:, 1].min())
            y_max = float(rows0[:, 1].max())
            n_seen = len(rows0)
            rows0 = self._clean_groups(rows0, pix0)
            c = self._fit(rows0, prior, span_hint=y_max - y_min)
            if c is not None and self._plausible(c, side):
                cand, rows, source = c, rows0, "window"
                pix = (pts[:, 0], pts[:, 1])

        # 2) tebakan awal dari potongan marka (putus-putus / satu potongan)
        if cand is None:
            c, _q = self._blob_seed(mask, side, prior)
            if c is not None and self._plausible(c, side):
                cand, source = c, "blob"

        # 2b) garis yang dilacak sudah keluar dari ROI dasar: cari marka di pita
        #     sekitar bentuk terakhir (pikselnya ikut dimasukkan oleh _grow_mask)
        if cand is None and prior is not None and self._outside_roi(prior, self._roi):
            got = self._band_rows(nz, prior, float(max(40, self._margin_px)))
            if got is not None:
                rows2, pix2, y0, y1, n2 = got
                c = self._fit(rows2, prior, span_hint=y1 - y0)
                if c is not None and self._plausible(c, side):
                    cand, rows, pix, source = c, rows2, pix2, "prior"
                    y_min, y_max, n_seen = y0, y1, n2

        if cand is None:
            return None, 0.0, span_pct, {}, None

        # 3) haluskan: ambil ulang piksel di sekitar kurva, beberapa kali sampai diam
        band = float(max(40, self._margin_px))
        for _ in range(self.REFIT_ITERS):
            got = self._band_rows(nz, cand, band)
            if got is None:
                break
            rows2, pix2, y0, y1, n2 = got
            c2 = self._fit(rows2, prior, span_hint=y1 - y0)
            if c2 is None or not self._plausible(c2, side):
                break
            ref = np.array([0.62, 0.80, 1.0])
            moved = float(np.max(np.abs(np.polyval(c2, ref) - np.polyval(cand, ref))))
            cand, rows, pix = c2, rows2, pix2
            y_min, y_max, n_seen = y0, y1, n2
            band = max(40.0, 0.05 * w)  # setelah iterasi pertama, persempit
            if moved < 0.5:
                break

        if rows is None or len(rows) < self.MIN_ROWS:
            return None, 0.0, span_pct, {}, None

        # 4) gerbang struktur: piksel harus memanjang di sepanjang kurva
        sigma = self._perp_sigma(pix, cand)
        if sigma > self._max_sigma:
            return None, 0.0, span_pct, {}, None

        # 5) garis harus benar-benar berada di atas marka, bukan di area kosong
        sup = self._support(dmap, cand)
        if sup < self.MIN_SUPPORT:
            return None, 0.0, span_pct, {}, None

        span = y_max - y_min
        span_pct = span / h * 100.0
        quality = self._quality(span, n_seen, sigma)

        meta = {
            "rows": int(len(rows)),
            "rows_seen": int(n_seen),
            "sigma": round(sigma, 2),
            "support": round(sup, 2),
            "source": source,
            "u_min": y_min / h,
            "u_max": y_max / h,
        }
        self._side_rows[side] = rows
        return cand, float(min(1.0, quality)), span_pct, meta, rows

    # ---------- kelengkungan bersama antar sisi ----------
    def _is_weak(self, rows: Optional[np.ndarray]) -> bool:
        """Data sisi ini terlalu pendek untuk menentukan kelengkungannya sendiri."""
        if rows is None or len(rows) < self.QUAD_MIN_ROWS:
            return True
        span = float(rows[:, 1].max() - rows[:, 1].min())
        return span < self.h * self.QUAD_MIN_SPAN_PCT / 100.0

    def _refit_fixed(
        self, rows: Optional[np.ndarray], c0: float, side: str
    ) -> Optional[np.ndarray]:
        """Fit ulang dengan koefisien kuadratik tetap (kelengkungan pinjaman)."""
        if rows is None or len(rows) < self.MIN_ROWS:
            return None
        x = rows[:, 0].astype(np.float64)
        y = rows[:, 1].astype(np.float64)
        u = y / float(self.h)
        if rows.shape[1] > 2:
            base_w = np.sqrt(np.maximum(rows[:, 2].astype(np.float64), 1.0))
        else:
            base_w = np.ones(len(x))
        base_w = base_w / float(np.mean(base_w))
        c1 = self._solve(u, x - c0 * u * u, base_w, 1, None)
        if c1 is None:
            return None
        c = np.array([c0, c1[0], c1[1]], dtype=np.float64)
        return c if self._plausible(c, side) else None

    def _vanishing_curvature(
        self,
        cl: np.ndarray,
        cr: np.ndarray,
        rl: np.ndarray,
        rr: np.ndarray,
    ) -> Optional[float]:
        """Kelengkungan bersama dari titik hilang (persimpangan garis singgung).

        Kedua sisi hanya punya satu potongan pendek, jadi yang terukur adalah
        kemiringan garis singgung di potongan itu. Pada model jalan yang kedua
        markanya sejajar (x = cx + curve*t^2 + sgn*spread*t), kedua garis singgung
        berpotongan di satu titik; dari kemiringan keduanya + baris titik hilang,
        kelengkungan mengikuti. Tanpa ini, marka putus-putus yang jarang selalu
        dianggap lurus although jalan sedang menikung.
        """
        h, w = self.h, self.w
        pts = []
        for c, rows, sgn in ((cl, rl, -1.0), (cr, rr, 1.0)):
            if c is None or rows is None or len(rows) < self.MIN_ROWS:
                return None
            y = float(np.mean(rows[:, 1]))
            pts.append((float(np.polyval(c, y / h)), y, float(c[1]) / h, sgn))
        (xl, yl, sl, _), (xr, yr, sr, _) = pts
        ds = sl - sr
        if abs(ds) < 0.05:
            return None
        # baris persimpangan kedua garis singgung (potongan boleh di baris berbeda)
        y_meas = (xr - xl + sl * yl - sr * yr) / ds
        if not (0.05 * h <= y_meas <= min(yl, yr) - 0.05 * h):
            return None

        def solve(yv: float) -> Optional[Tuple[float, float, float, float]]:
            d = h - yv
            tl = (yl - yv) / d
            tr = (yr - yv) / d
            if tl <= 0.05 or tr <= 0.05:
                return None
            # dua persamaan kemiringan (tak bias oleh ujung bulat marka):
            #   2*curve*t + sgn*spread = kemiringan * (h - yv)
            curve = (sl + sr) * d / (2.0 * (tl + tr))
            spread = (sr - sl) * d / 2.0 + curve * (tl - tr)
            return curve, spread, tl, tr

        # Kalau potongan kiri dan kanan tidak di baris yang sama, persimpangan
        # garis singgung bukan titik hilang itu sendiri; perbaiki dengan iterasi
        # titik-tetap: model meramalkan persimpangan di t_int relatif terhadap yv.
        yv = y_meas
        for _ in range(4):
            got = solve(yv)
            if got is None:
                return None
            curve, spread, tl, tr = got
            den = 2.0 * (spread + curve * (tl - tr))
            if abs(den) < 0.05 * w:
                return None
            yv = y_meas - curve * (tr * tr - tl * tl) / den * (h - yv)
        if not (0.05 * h <= yv <= min(yl, yr) - 0.05 * h) or abs(yv - y_meas) > 0.15 * h:
            return None
        got = solve(yv)
        if got is None:
            return None
        curve, spread, tl, tr = got
        if not (0.08 * w <= spread <= 0.7 * w):
            return None
        # posisi kedua potongan harus cocok dengan model
        gap = (xr - xl) - (curve * (tr * tr - tl * tl) + spread * (tr + tl))
        if abs(gap) > 0.02 * w:
            return None
        c0 = curve * (h / (h - yv)) ** 2
        if abs(c0) > 6.0 * w:
            return None
        return c0

    def _share_curvature(
        self, cl: Optional[np.ndarray], cr: Optional[np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Beri kelengkungan pada sisi yang datanya terlalu pendek.

        Sisi "lemah" hanya bisa menghasilkan garis lurus. Urutan sumber
        kelengkungan: (1) sisi lain yang kuat, (2) titik hilang bila kedua sisi
        lemah, (3) bentuk frame sebelumnya untuk sisi itu sendiri.
        """
        rl = self._side_rows.get("L")
        rr = self._side_rows.get("R")
        weak_l = cl is not None and self._is_weak(rl)
        weak_r = cr is not None and self._is_weak(rr)
        if not (weak_l or weak_r):
            return cl, cr

        if weak_l and weak_r:
            c0 = self._vanishing_curvature(cl, cr, rl, rr)
            if c0 is None:
                return cl, cr
            nl = self._refit_fixed(rl, c0, "L")
            nr = self._refit_fixed(rr, c0, "R")
            if nl is not None:
                self._curv_src["L"] = "titik-hilang"
                cl = nl
            if nr is not None:
                self._curv_src["R"] = "titik-hilang"
                cr = nr
            return cl, cr

        side = "L" if weak_l else "R"
        rows = rl if weak_l else rr
        other = cr if weak_l else cl
        c0 = None
        src = ""
        if other is not None and not self._is_weak(rr if weak_l else rl):
            c0, src = float(other[0]), "pinjam"
        else:
            prev = self.left_coeff if weak_l else self.right_coeff
            if prev is not None and abs(float(prev[0])) > 1e-6:
                c0, src = float(prev[0]), "sebelumnya"
        if c0 is None or abs(c0) <= 1e-6:
            return cl, cr
        new = self._refit_fixed(rows, c0, side)
        if new is None:
            return cl, cr
        self._curv_src[side] = src
        return (new, cr) if weak_l else (cl, new)

    # ---------- smoothing ----------
    def _smooth(
        self,
        prev: Optional[np.ndarray],
        new: Optional[np.ndarray],
        quality: float = 1.0,
        side: str = "L",
    ) -> Optional[np.ndarray]:
        """Filter temporal alpha-beta pada NILAI kurva di tiga titik.

        Yang dihaluskan adalah nilai kurva di u = 0.62 / 0.80 / 1.0 (bukan
        koefisien satu-satu), lalu di-fit ulang menjadi kuadratik — supaya bentuk
        kurva tidak berubah aneh saat koefisiennya besar. Suku tren (beta) yang
        kecil membuat kurva yang berubah cepat (memasuki tikungan, kamera
        bergeser) tidak tertinggal beberapa frame di belakang.
        """
        tr = self._trend[side]
        if new is None:
            # tanpa deteksi: koefisien terakhir dipakai lagi, tren diredam
            self._trend[side] = tr * 0.5
            return prev
        new = np.asarray(new, dtype=np.float64)
        if prev is None or len(prev) != len(new):
            self._trend[side] = np.zeros(3)
            return new
        prev = np.asarray(prev, dtype=np.float64)
        us = np.array([0.62, 0.80, 1.0])
        a = np.array(self.SMOOTH_ALPHAS, dtype=np.float64) * float(self.smooth_alpha) / 0.45
        a = np.clip(a, 0.02, 0.95) * float(np.clip(0.35 + 0.65 * quality, 0.35, 1.0))
        b = self.TREND_GAIN * a * a / (2.0 - a)
        v_prev = np.polyval(prev, us)
        v_new = np.polyval(new, us)
        pred = v_prev + tr
        r = v_new - pred
        v = pred + a * r
        self._trend[side] = tr + b * r
        try:
            return np.polyfit(us, v, 2)
        except Exception:
            return new

    # ---------- proses 1 frame ----------
    @staticmethod
    def _as_bgr(frame: np.ndarray) -> np.ndarray:
        if frame is None:
            raise ValueError("frame kosong")
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.ndim == 3 and frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"bentuk frame tidak didukung: {frame.shape}")
        return frame

    def _detect(self, frame: np.ndarray) -> np.ndarray:
        """Deteksi pada frame kerja (sudah di-resize). Mengembalikan masker."""
        h, w = frame.shape[:2]
        self._setup(h, w)
        roi = self.roi_vertices(h, w)
        self._roi = roi
        full = self._clean(self._color(frame))
        base = cv2.bitwise_and(full, self._poly_mask((h, w), roi))
        mask = self._grow_mask(full, base, roi) if self.grow_roi else base
        self._mask_grown = mask is not base

        left_pts, right_pts = self._window_search(mask)
        self._points = {"L": int(len(left_pts)), "R": int(len(right_pts))}
        nz = mask.nonzero()
        dmap = cv2.distanceTransform((255 - mask).astype(np.uint8), cv2.DIST_L2, 3)

        new_left, q_left, span_left, meta_left, _ = self._detect_side(
            mask, nz, "L", left_pts, self.left_coeff, dmap
        )
        new_right, q_right, span_right, meta_right, _ = self._detect_side(
            mask, nz, "R", right_pts, self.right_coeff, dmap
        )

        # sisi yang datanya pendek diberi kelengkungan (dari sisi lain / titik hilang)
        self._curv_src = {"L": "", "R": ""}
        new_left, new_right = self._share_curvature(new_left, new_right)

        for side, new, q, span, meta in (
            ("L", new_left, q_left, span_left, meta_left),
            ("R", new_right, q_right, span_right, meta_right),
        ):
            if new is not None:
                # gerbang kestabilan: lompatan posisi mendadak hampir selalu salah deteksi
                prior = self.left_coeff if side == "L" else self.right_coeff
                if prior is not None:
                    pred = self._x(prior, h - 1)
                    got_x = self._x(new, h - 1)
                    tol = (1.5 if q >= 0.6 else 1.0) * self.max_jump_pct / 100.0 * w
                    if abs(got_x - pred) > tol:
                        self._reject[side] += 1
                        # lompatan besar yang konsisten = pindah jalur / kamera bergeser
                        if not (q >= 0.6 and self._reject[side] >= self.REACQUIRE_AFTER):
                            new = None
                if new is not None:
                    self._reject[side] = 0
                    meta["curv"] = self._curv_src.get(side, "") or "sendiri"
            if side == "L":
                self.left_coeff = self._smooth(self.left_coeff, new, q, "L")
                self.left_missing = 0
                self.left_stale = False
                self.left_quality = 0.6 * self.left_quality + 0.4 * q if self.left_quality else q
                self.left_span_pct = span
                self.left_meta = meta
            else:
                self.right_coeff = self._smooth(self.right_coeff, new, q, "R")
                self.right_missing = 0
                self.right_stale = False
                self.right_quality = 0.6 * self.right_quality + 0.4 * q if self.right_quality else q
                self.right_span_pct = span
                self.right_meta = meta
            if new is None:
                if side == "L":
                    self.left_missing += 1
                    self.left_quality *= 0.9
                    if self.left_missing > self.max_missing:
                        # bentuk terakhir tidak lagi bisa dipercaya: lupakan, supaya
                        # deteksi berikutnya mulai dari nol (bukan terus ditolak)
                        self.left_stale = True
                        self.left_quality = 0.0
                        self.left_coeff = None
                        self.left_meta = {}
                else:
                    self.right_missing += 1
                    self.right_quality *= 0.9
                    if self.right_missing > self.max_missing:
                        self.right_stale = True
                        self.right_quality = 0.0
                        self.right_coeff = None
                        self.right_meta = {}

        self._reconstruct_missing_side(h, w)
        return mask

    def process(self, frame: np.ndarray, debug_mask: bool = False) -> Tuple[np.ndarray, Dict]:
        frame = self._as_bgr(frame)
        h0, w0 = frame.shape[:2]
        if (h0, w0) != self._frame_size:
            self.reset()
            self._frame_size = (h0, w0)
        if h0 < 16 or w0 < 16:
            self._setup(h0, w0)
            self.reset()
            self._frame_size = (h0, w0)
            return frame.copy(), self._info(0, 0)

        scale = 1.0
        work = frame
        if self.proc_width and w0 > self.proc_width:
            scale = self.proc_width / float(w0)
            work = cv2.resize(
                frame,
                (self.proc_width, max(16, int(round(h0 * scale)))),
                interpolation=cv2.INTER_AREA,
            )
        if scale != 1.0:
            self._rescale(scale)            # state -> koordinat kerja
        mask = self._detect(work)
        if scale != 1.0:
            self._rescale(1.0 / scale)      # state -> resolusi asli
            mask = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_NEAREST)
        self._setup(h0, w0)

        out = self.draw(frame, mask if debug_mask else None)
        return out, self._info(self._points["L"], self._points["R"])

    def _info(self, left_points: int = 0, right_points: int = 0) -> Dict:
        w, h = self.w, self.h
        return {
            "left": self.left_draw is not None,
            "right": self.right_draw is not None,
            "left_stale": self.left_stale,
            "right_stale": self.right_stale,
            "left_estimated": self.left_estimated,
            "right_estimated": self.right_estimated,
            "left_extrapolated": self._extrapolated("L"),
            "right_extrapolated": self._extrapolated("R"),
            "left_thin": self._thin("L"),
            "right_thin": self._thin("R"),
            "left_note": self._side_note("L"),
            "right_note": self._side_note("R"),
            "left_points": left_points,
            "right_points": right_points,
            "left_quality": round(float(self.left_quality), 2),
            "right_quality": round(float(self.right_quality), 2),
            "left_span_pct": round(float(self.left_span_pct), 1),
            "right_span_pct": round(float(self.right_span_pct), 1),
            "left_rows": int(self.left_meta.get("rows", 0)),
            "right_rows": int(self.right_meta.get("rows", 0)),
            "mask_grown": bool(self._mask_grown),
            "offset_pct": self.center_offset(w, h),
            "turn": self.turn_label(w, h),
        }

    # ---------- rekonstruksi satu sisi ----------
    def _reconstruct_missing_side(self, h: int, w: int) -> None:
        """Tentukan kurva yang digambar; sisi yang hilang boleh diperkirakan.

        Koefisien hasil deteksi (left_coeff/right_coeff) tidak pernah ditimpa
        dengan perkiraan, supaya perkiraan tidak dianggap deteksi nyata.
        """
        ld_fresh = self.left_coeff is not None and not self.left_stale
        rd_fresh = self.right_coeff is not None and not self.right_stale
        self.left_estimated = False
        self.right_estimated = False
        self.left_draw = self.left_coeff if ld_fresh else None
        self.right_draw = self.right_coeff if rd_fresh else None
        if not self.estimate_missing:
            return

        if ld_fresh and rd_fresh:
            # lebar jalur di dua baris (bawah & U_TOP): cukup untuk model linear
            wb = self._x(self.right_coeff, h - 1) - self._x(self.left_coeff, h - 1)
            wt = (
                self._x(self.right_coeff, self.U_TOP * h)
                - self._x(self.left_coeff, self.U_TOP * h)
            )
            if (
                0.15 * w < wb < 0.95 * w
                and 0.0 < wt < wb
                and self.left_quality >= 0.55
                and self.right_quality >= 0.55
            ):
                if self.lane_w_bottom is None or self.lane_w_top is None:
                    self.lane_w_bottom = wb
                    self.lane_w_top = wt
                    self.lane_w_samples = 1
                    self.lane_w_mirror = False
                else:
                    a = 0.12  # lebar jalur sangat halus
                    self.lane_w_bottom += a * (wb - self.lane_w_bottom)
                    self.lane_w_top += a * (wt - self.lane_w_top)
                    self.lane_w_samples += 1
            return

        if self.lane_w_bottom is None:
            # belum pernah lihat dua sisi: asumsikan kamera di tengah jalur,
            # hanya kalau sisi yang terlihat cukup kuat
            if ld_fresh and self.left_quality >= 0.5:
                xl = self._x(self.left_coeff, h - 1)
                guess = 2.0 * (w / 2.0 - xl)
            elif rd_fresh and self.right_quality >= 0.5:
                xr = self._x(self.right_coeff, h - 1)
                guess = 2.0 * (xr - w / 2.0)
            else:
                return
            if not (0.2 * w <= guess <= 0.9 * w):
                return
            self.lane_w_bottom = guess
            # lebar jalur menyempit ke arah titik hilang (perspektif)
            self.lane_w_top = guess * (self.U_TOP - self.VP_U) / (1.0 - self.VP_U)
            self.lane_w_mirror = True
        elif self.lane_w_samples < 5 and not self.lane_w_mirror:
            return

        # lebar(u) = k*u + c  -> geser koefisien linier & konstanta sisi yang ada
        k = (self.lane_w_bottom - self.lane_w_top) / (1.0 - self.U_TOP)
        c = self.lane_w_top - k * self.U_TOP
        if ld_fresh and self.right_draw is None:
            est = np.array(self.left_coeff, dtype=np.float64)
            est[1] += k
            est[2] += c
            self.right_draw = est
            self.right_estimated = True
        elif rd_fresh and self.left_draw is None:
            est = np.array(self.right_coeff, dtype=np.float64)
            est[1] -= k
            est[2] -= c
            self.left_draw = est
            self.left_estimated = True

    def center_offset(self, w: int, h: Optional[int] = None) -> Optional[float]:
        if self.left_draw is None or self.right_draw is None:
            return None
        y = float(h - 1) if h else 1.0
        xl = self._x(self.left_draw, y)
        xr = self._x(self.right_draw, y)
        return float((((xl + xr) / 2.0) - w / 2.0) / w * 100.0)

    # ---------- overlay ----------
    def turn_label(self, w: int, h: int) -> Optional[str]:
        coeffs = [c for c in (self.left_draw, self.right_draw) if c is not None]
        if not coeffs:
            return None
        y1, y2, y3 = h * 0.70, h * 0.85, h - 1
        vals = []
        for c in coeffs:
            x1, x2, x3 = self._x(c, y1), self._x(c, y2), self._x(c, y3)
            pred = x1 + (x2 - x1) * (y3 - y1) / max(1e-6, (y2 - y1))
            vals.append(abs(x3 - pred) / w * 100.0)
        s = max(vals)
        if s < 0.5:
            return "lurus"
        if s < 2.0:
            return "landai"
        if s < 3.5:
            return "sedang"
        return "tajam"

    @staticmethod
    def _quality_word(q: float) -> str:
        if q >= 0.7:
            return "kuat"
        if q >= 0.45:
            return "sedang"
        return "lemah"

    def _extrapolated(self, side: str) -> bool:
        """Kurva digambar jauh di luar rentang marka yang benar-benar terlihat."""
        if side == "L":
            if self.left_draw is None or self.left_estimated or not self.left_meta:
                return False
            meta = self.left_meta
        else:
            if self.right_draw is None or self.right_estimated or not self.right_meta:
                return False
            meta = self.right_meta
        lim = self.EXTRAP_MIN_PCT / 100.0
        return bool(meta["u_min"] > 0.60 + lim or meta["u_max"] < 1.0 - lim)

    def _thin(self, side: str) -> bool:
        if side == "L":
            return bool(self.left_draw is not None and not self.left_estimated
                        and (self.left_span_pct < self.THIN_SPAN_PCT
                             or self.left_meta.get("rows", 0) < self.THIN_ROWS))
        return bool(self.right_draw is not None and not self.right_estimated
                    and (self.right_span_pct < self.THIN_SPAN_PCT
                         or self.right_meta.get("rows", 0) < self.THIN_ROWS))

    def _side_note(self, side: str) -> Optional[str]:
        """Keterangan jujur per sisi: estimasi / ekstapolasi / data tipis / kualitas."""
        if side == "L":
            if self.left_draw is None:
                return None
            if self.left_estimated:
                return "estimasi"
            word = self._quality_word(self.left_quality)
            if self._extrapolated("L"):
                return f"{word}, ekstapolasi"
            if self._thin("L"):
                return f"{word}, data tipis"
            return word
        if self.right_draw is None:
            return None
        if self.right_estimated:
            return "estimasi"
        word = self._quality_word(self.right_quality)
        if self._extrapolated("R"):
            return f"{word}, ekstapolasi"
        if self._thin("R"):
            return f"{word}, data tipis"
        return word

    def draw(self, frame: np.ndarray, dbg_mask: Optional[np.ndarray] = None) -> np.ndarray:
        out = frame.copy()
        h, w = out.shape[:2]
        s = max(0.6, min(1.6, w / 1280.0))

        if dbg_mask is not None:
            tint = np.zeros_like(out)
            tint[dbg_mask > 0] = (60, 220, 255)
            out = cv2.addWeighted(out, 1.0, tint, 0.35, 0)

        ys = np.linspace(h - 1, int(h * 0.60), 40)

        def curve(coeff):
            xs = np.array([self._x(coeff, y) for y in ys])
            pts = np.stack([xs, ys], axis=1).astype(np.int32)
            return pts[(pts[:, 0] >= -w) & (pts[:, 0] <= 2 * w)]

        lpts = curve(self.left_draw) if self.left_draw is not None else None
        rpts = curve(self.right_draw) if self.right_draw is not None else None

        if lpts is not None and rpts is not None and len(lpts) > 2 and len(rpts) > 2:
            poly = np.vstack([lpts, rpts[::-1]]).astype(np.int32)
            shade = out.copy()
            alpha = 0.10 if (self.left_estimated or self.right_estimated) else 0.20
            cv2.fillPoly(shade, [poly], (0, 190, 60))
            out = cv2.addWeighted(shade, alpha, out, 1 - alpha, 0)

        def draw_side(pts, estimated, meta):
            if pts is None or len(pts) < 2:
                return
            if estimated:
                color = (0, 150, 255)
                for i in range(0, len(pts) - 4, 8):
                    seg = pts[i:i + 5]
                    cv2.polylines(out, [seg.reshape(-1, 1, 2)], False, color,
                                  max(2, int(round(5 * s))), cv2.LINE_AA)
                return
            thick = max(2, int(round(8 * s)))
            if not meta:
                cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, (0, 220, 255), thick, cv2.LINE_AA)
                return
            # bagian di luar rentang pengamatan digambar putus-putus (ekstapolasi)
            us = pts[:, 1].astype(np.float64) / float(h)
            solid = (us >= meta["u_min"] - 0.01) & (us <= meta["u_max"] + 0.01)
            if solid.all() or not solid.any():
                cv2.polylines(out, [pts.reshape(-1, 1, 2)], False, (0, 220, 255), thick, cv2.LINE_AA)
                return
            for i in range(len(pts) - 1):
                if solid[i] and solid[i + 1]:
                    cv2.line(out, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1]),
                             (0, 220, 255), thick, cv2.LINE_AA)
                elif i % 2 == 0:
                    cv2.line(out, tuple(int(v) for v in pts[i]), tuple(int(v) for v in pts[i + 1]),
                             (0, 220, 255), max(2, thick // 2), cv2.LINE_AA)

        draw_side(lpts, self.left_estimated, self.left_meta)
        draw_side(rpts, self.right_estimated, self.right_meta)

        ld = self.left_draw is not None and not self.left_estimated
        rd = self.right_draw is not None and not self.right_estimated
        le = self.left_draw is not None and self.left_estimated
        re_ = self.right_draw is not None and self.right_estimated

        if ld and rd:
            text, color = "Jalur terdeteksi (kiri+kanan)", (0, 220, 0)
        elif (ld and re_) or (rd and le):
            side = "kanan" if re_ else "kiri"
            text, color = f"Jalur terdeteksi ({side} estimasi)", (0, 200, 255)
        elif ld or rd:
            side = "kiri" if ld else "kanan"
            text, color = f"Sebagian jalur (hanya {side})", (0, 170, 255)
        else:
            if self.left_stale or self.right_stale:
                text, color = "Marka tidak terlihat saat ini", (160, 160, 160)
            else:
                text, color = "Jalur tidak terdeteksi", (60, 60, 230)

        hh = int(round(52 * s))
        cv2.rectangle(out, (0, 0), (w, hh), (20, 24, 32), -1)
        cv2.putText(out, text, (int(14 * s), int(26 * s)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.62 * s, color, max(1, int(round(2 * s))), cv2.LINE_AA)

        off = self.center_offset(w, h)
        turn = self.turn_label(w, h)
        parts = []
        if off is not None:
            side = "kiri" if off < 0 else "kanan"
            parts.append(f"offset {abs(off):.1f}% ke {side} (kasar)")
        if turn:
            parts.append(f"tikungan: {turn} (kasar)")
        if ld:
            parts.append(f"kiri: {self._side_note('L')}")
        elif le:
            parts.append("kiri: estimasi")
        if rd:
            parts.append(f"kanan: {self._side_note('R')}")
        elif re_:
            parts.append("kanan: estimasi")
        if parts:
            cv2.putText(
                out,
                "  ·  ".join(parts),
                (int(14 * s), int(46 * s)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5 * s,
                (210, 210, 210),
                max(1, int(round(s))),
                cv2.LINE_AA,
            )
        return out

    def debug_overlay(self, frame: np.ndarray) -> np.ndarray:
        """Frame dengan area masker marka diwarnai (untuk halaman 'masker deteksi')."""
        frame = self._as_bgr(frame)
        h0, w0 = frame.shape[:2]
        work = frame
        if self.proc_width and w0 > self.proc_width:
            scale = self.proc_width / float(w0)
            work = cv2.resize(frame, (self.proc_width, max(16, int(round(h0 * scale)))),
                              interpolation=cv2.INTER_AREA)
        h, w = work.shape[:2]
        roi = self.roi_vertices(h, w)
        full = self._clean(self._color(work))
        base = cv2.bitwise_and(full, self._poly_mask((h, w), roi))
        mask = self._grow_mask(full, base, roi) if self.grow_roi else base
        if mask.shape != (h0, w0):
            mask = cv2.resize(mask, (w0, h0), interpolation=cv2.INTER_NEAREST)
        self.h, self.w = h0, w0
        return self.draw(frame, mask)
