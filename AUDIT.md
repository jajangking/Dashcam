# Audit Kodebase Dashcam

Tanggal: 2026-12-03 · Branch: `arena/9a905f21-dashcam` (base `d147ae0`)

Semua angka di bawah **hasil eksekusi nyata** di sandbox (Python 3.11.2, OpenCV 5.1.0.95,
numpy 2.4.6, Flask 3.1.3, pytest 9.2.0), bukan perkiraan dari membaca kode.

Dokumen ini menggantikan audit 2026-11-17 (branch `arena/b9715baf-dashcam`): bagian §2–§5
menjelaskan status setiap temuan lama, §6 mengoreksi satu diagnosis yang ternyata salah.

---

## 1. Ringkasan

Audit pertama menemukan 5 masalah kritis, 8 masalah penting, dan banyak catatan kebersihan
kode. Di branch ini **kelima masalah kritis sudah diperbaiki**, mesin deteksi ditulis ulang
(`lane_v2.py` v3), seluruh fixture bisa dibuat ulang, dan ada 112 uji otomatis + CI.

| # | Temuan (audit lama) | Status di branch ini |
|---|---|---|
| 2.1 | Tikungan kanan tajam meleset 24–52 px | **Selesai** — 0.08–0.25 px (resolusi penuh), 0.03–0.37 px (960 px) |
| 2.2 | Frame noise dilaporkan "jalur terdeteksi, kualitas: kuat" | **Selesai** — 0 dari 40 frame noise menghasilkan deteksi |
| 2.3 | Tanpa `ffmpeg` video `mp4v` tak bisa diputar; fallback Hough diam-diam | **Sebagian** — fallback dihapus (gagal keras), penulis video diperiksa, `ffmpeg` dicek dan UI memperingatkan. Tanpa `ffmpeg` hasil tetap `mp4v` |
| 2.4 | Nama file non-Latin ditolak, pesan galat kosong | **Selesai** |
| 2.5 | Job "hilang" setelah server restart padahal file hasil ada | **Selesai** — state job disimpan di `results/<id>_job.json` |
| 3.1 | 22 dari 30 fixture tidak bisa dibuat ulang | **Selesai** — 26 gambar + 6 video dari satu tabel |
| 3.2 | Tidak ada test, tidak ada CI | **Selesai** — 112 uji pytest (111 lulus, 1 xfail) + GitHub Actions |
| 3.3 | `/status/<id>` membocorkan path server dan log | **Selesai** — hanya field publik |
| 3.4 | `JOBS` tak terbatas; upload 300 MB | **Sebagian** — job/unggahan/hasil lama dipangkas, satu job diproses pada satu waktu; batas 300 MB tetap |
| 3.5 | Galat 404/413 tampil sebagai HTML telanjang | **Selesai** |
| 3.6 | 1080p terlalu lambat (12 fps) | **Selesai** — lebar kerja 960 px: 33 fps |
| 3.7 | Impor tak terpakai; dua mesin deteksi | **Selesai** — Hough hanya lewat `--baseline` |
| 3.8 | `turn`/`offset` tidak terkalibrasi | **Belum** — tetap "kasar"; sisi estimasi/ekstapolasi/data tipis kini ditandai |
| 4 | Kebersihan kode | **Sebagian** — dead code dihapus, konstanta diberi nama, callback pelapor disatukan; HTML/CSS `web_app.py` masih digabung |

---

## 2. Bukti untuk temuan kritis

### 2.1 Tikungan kanan tajam — selesai

| Kasus | Kiri (penuh / 960) | Kanan (penuh / 960) | Sebelumnya (kanan) |
|---|---|---|---|
| `case_belok_240` | 0.08 / 0.03 px | 0.20 / 0.20 px | 24.37 px |
| `case_belok_360` | 0.25 / 0.13 px | 0.14 / 0.35 px | 33.62 px |
| `case_belok_480` | 0.13 / 0.21 px | 0.09 / 0.37 px | 52.04 px |

### 2.2 Deteksi palsu — selesai

40 frame noise (20 uniform 0–255, 20 Gaussian σ=40 di sekitar abu-abu; 640×480) → tidak ada
satu pun yang melaporkan garis. Frame hitam, putih, dan abu-abu polos juga tidak menghasilkan
deteksi. `case_nomark` (jalan tanpa marka) → `left=False, right=False, turn=None`.

### 2.3 `ffmpeg` — sebagian

* `process_video()` tidak lagi jatuh diam-diam ke Hough: kalau `lane_v2` gagal dimuat, job
  gagal dengan pesan jelas. Baseline Hough hanya dipakai kalau diminta (`--baseline`).
* `writer.isOpened()` diperiksa sebelum loop; kegagalan transcode H.264 melempar galat.
* `live_app.py` dan `templates/live.html` menampilkan peringatan kalau `ffmpeg` tidak ada.
* Yang belum bisa diubah: tanpa `ffmpeg`, codec `mp4v` memang tidak bisa diputar di
  Chrome/Firefox. Di sandbox ini `ffmpeg` tidak terpasang, jadi jalur transcode belum
  pernah diuji.

### 2.4 Nama file non-Latin — selesai

Ekstensi diambil dari nama asli (`Path(filename).suffix.lower()`), hanya batang nama yang
di-slug; kalau hasil slug kosong dipakai `berkas`. Nama seperti `jalan ками.jpg` sekarang
diterima di `web_app` dan `live_app`, dan `read_image`/`write_image` memakai
`np.fromfile`/`cv2.imencode` supaya path non-ASCII aman di Windows.

### 2.5 Job setelah restart — selesai

State job yang sudah selesai/gagal disimpan sebagai `results/<id>_job.json`; halaman
`/job/<id>` dan `/status/<id>` membacanya kembali kalau job tidak ada di memori. Hasil lama
dipangkas (40 berkas terbaru) supaya disk tidak penuh.

---

## 3. Bukti untuk temuan penting

* **3.1 Fixture:** `make_tests.py` kini punya tabel `CASES` (26 gambar) dan `VIDEO_CASES`
  (6 video). Terhadap fixture lama: 19 gambar tanpa noise **identik byte**; 7 gambar ber-noise
  dan 6 video setara secara statistik (generator noise lama tidak bisa dipulihkan — pencarian
  80.000 seed tidak menemukan RNG-nya; geometri chevron gerbang tol dan noise `belok`
  dicocokkan sampai selisihnya tinggal noise). `test_samples_*_match_generator` menjaga samples/
  tetap sesuai generator.
* **3.2 Uji:** `tests/test_lane.py` — 112 uji: akurasi per fixture pada dua lebar kerja,
  pelacakan 6 video, sisi estimasi, frame noise/kosong, grayscale/BGRA, perubahan resolusi,
  `reset()`, `lane_detect`, `make_tests`, `web_app`, `live_app`. Satu uji sengaja `xfail`
  (lihat §7). CI: `.github/workflows/tests.yml`.
* **3.3 `/status`:** hanya mengembalikan `id, status, stage, kind, filename, percent,
  processed_frames, total_frames, fps, elapsed_sec, error` (+ `result_url` saat selesai).
* **3.4 Memori:** `JOBS` maksimum 40 entri (web) / 40 job (live); `uploads/` maksimum 20
  berkas; `results/` maksimum 40 berkas (selain `test_*`); satu job diproses pada satu waktu
  (`Semaphore(1)`), job berikutnya menunggu. Batas upload 300 MB tidak diubah.
* **3.5 Galat:** `web_app` mengarahkan 404/413 ke halaman utama dengan pesan; `live_app`
  mengembalikan JSON untuk 404/413/500.
* **3.6 Kecepatan** (sandbox, satu inti): 1920×1080 → 82 ms/frame pada resolusi penuh vs
  30 ms/frame pada lebar kerja 960 (12 → 33 fps). 960×540: ±20 ms/frame (±50 fps).
* **3.7:** `web_app.py` hanya mengimpor `process_image`/`process_video`; `detect_lanes` dan
  `draw_overlay` hanya dipakai oleh `--baseline`.

---

## 4. Ketidaksesuaian README

README lama menjanjikan hal yang tidak benar (akurasi "< 1 px" untuk semua kasus, galeri
`/tests` yang selalu terisi, `ffmpeg` tidak disebut). README baru ditulis ulang: daftar
batasan yang diketahui, tabel hasil ukur, dan cara menjalankan uji.

---

## 5. Kebersihan kode

* Dihapus: `make_line_points()`, `_smooth_line()` (0 pemanggil).
* Tiga blok `try/except: pass` untuk callback disatukan menjadi `_notify()`; `stats_out` tidak
  lagi disalin ulang tiap frame.
* Konstanta kelas bernama untuk ambang bukti (`MIN_ROWS`, `MIN_SPAN_PCT`, `QUAD_MIN_ROWS`,
  `QUAD_GAIN`, `CURV_SIGMA_PCT`, `SMOOTH_ALPHAS`, `TREND_GAIN`, `MIN_SUPPORT`,
  `REACQUIRE_AFTER`, `EXTRAP_MIN_PCT`, `THIN_SPAN_PCT`, …).
* Belum: `web_app.py` masih menyimpan tiga halaman HTML sebagai string dengan CSS yang
  diduplikasi; auto-refresh masih `<meta http-equiv="refresh">` (endpoint `/status` belum
  dipakai halaman); `requirements.txt` masih tanpa versi; `except Exception` masih ada di
  beberapa tempat (semuanya dengan tujuan spesifik).

---

## 6. Koreksi: akar masalah tikungan kanan (§2.1 audit lama)

Audit lama menyimpulkan bahwa garis diturunkan ke derajat 1 karena rentang vertikalnya
kurang dari 15 % tinggi gambar:

> "Ambang `0.15 * h` tepat berada di zona itu, sehingga marka kanan diturunkan ke derajat 1."

**Itu keliru.** Rentang vertikal marka kanan pada `case_belok_480` terukur 15.7–16.9 % —
di atas ambang — jadi pemilihan derajat bukan penyebabnya. Penyebab sebenarnya:

1. **Marka terpotong ROI dan jendela pencarian.** Pada tikungan tajam, marka kanan keluar
   dari trapesium ROI; piksel yang tersisa tidak cukup untuk fit. Ini terkonfirmasi ulang
   pada `case_video_toll`: sisi kanan hilang total di frame 130–149 karena marka pindah ke
   luar ROI, dan bukan karena fit-nya salah.
2. **Pita piksel terlalu lebar.** Semua piksel di sekitar prediksi ikut dirata-ratakan, jadi
   bagian tepi marka yang miring dan objek lain di sebelahnya menggeser pusatnya.
3. **IRLS Cauchy hanyut.** Dengan sedikit titik dan banyak pencilan, bobot Cauchy membuat
   koefisien bergeser jauh: `[388.4, 682.1, 263.9]` → `[298.3, 804.7, 222.7]`, sedangkan
   nilai sebenarnya `[712.1, 240.5, 413.9]`.
4. **Regularisasi refit ke garis lurus awal** menahan kurva di dekat seed linear.

Yang memperbaikinya di v3: ROI atas 0.52 untuk semua rasio + masker yang ditumbuhkan ke
samping (`_grow_mask`), pusat marka per baris dari potongan yang paling dekat dengan
prediksi, prior temporal hanya pada koefisien kelengkungan, gerbang lompatan yang bisa
menerima kembali, dan pembagian kelengkungan untuk sisi yang datanya pendek. Sisa galat
`belok` terakhir (≈1.3 px) ternyata hanya lag dari filter temporal; suku tren kecil
(`TREND_GAIN = 0.25`) menghilangkannya tanpa menggetarkan video lain.

---

## 7. Apa yang berubah di mesin deteksi (`lane_v2.py` v3)

* **Lebar kerja** `proc_width` (default 960): frame di-resize, state diskalakan masuk/keluar,
  koefisien dikembalikan dalam piksel resolusi asli.
* **ROI** atas 0.52 untuk semua rasio (sebelumnya 0.58; portrait 0.52), plus `_grow_mask`.
* **Pusat marka per baris**: potongan terdekat dengan prediksi; `_trim_caps` membuang ujung
  bulat potongan pendek, `_clean_groups` merapikan potongan yang terpotong ROI.
* **Seleksi derajat** berbasis sisa galat + deviasi kuadratik (`_quadratic_wins`), bukan
  ambang span.
* **Prior kelengkungan** berbatas presisi absolut (`CURV_SIGMA_PCT = 2.0`); kemiringan dan
  posisi selalu mengikuti data.
* **Smoothing alpha-beta** pada nilai kurva di u = 0.62/0.80/1.0 dengan suku tren.
* **Sisi hilang**: model lebar jalur linear (`U_TOP = 0.62`, `VP_U = 0.42`) — versi
  lebar-tetap meleset ±560 px; yang linear 1.1–2.7 px.
* **Kelengkungan bersama** (`_share_curvature`, `_vanishing_curvature`, `_refit_fixed`) untuk
  sisi yang datanya pendek.
* **Kejujuran overlay**: sisi "estimasi", "ekstapolasi", "data tipis" ditandai; bagian kurva
  di luar rentang pengamatan digambar putus-putus.

---

## 8. Hasil pengukuran sekarang

Galat RMS terhadap `make_tests.lane_x`, dihitung pada baris yang markanya terlihat di layar
(resolusi asli). Angka "penuh" = `proc_width=None`, "960" = `proc_width=960`.

### Gambar

| Kasus | Kiri penuh / 960 | Kanan penuh / 960 |
|---|---|---|
| `case_clear` | 0.07 / 0.12 | 0.07 / 0.15 |
| `case_faded` | 0.18 / 1.07 | 0.14 / 0.85 |
| `case_night` | 0.01 / 0.17 | 0.01 / 0.19 |
| `case_curve_left` | 0.06 / 0.12 | 0.21 / 0.28 |
| `case_curve_right` | 0.21 / 0.21 | 0.08 / 0.13 |
| `case_dashed` | 0.04 / 0.06 | 0.08 / 0.08 |
| `case_portrait` | 0.01 / 0.01 | 0.01 / 0.01 |
| `case_belok_0` | 0.09 / 0.14 | 0.08 / 0.12 |
| `case_belok_120` | 0.18 / 0.26 | 0.11 / 0.15 |
| `case_belok_240` | 0.08 / 0.03 | 0.20 / 0.20 |
| `case_belok_360` | 0.25 / 0.13 | 0.14 / 0.35 |
| `case_belok_480` | 0.13 / 0.21 | 0.09 / 0.37 |
| `case_dash_40_40` | 0.23 / 0.40 | 0.22 / 0.11 |
| `case_dash_40_80` | 0.05 / 0.11 | 0.06 / 0.12 |
| `case_dash_40_120` | 0.12 / 0.09 | 0.12 / 0.09 |
| `case_dash_40_200` | 0.15 / 0.51 | 0.05 / 0.37 |
| `case_dash_30_240` | 1.29 / 0.54 | 1.45 / 0.81 |
| `case_dash_20_300` | 0.07 / **5.30** | 0.22 / **5.73** |
| `case_dash_big_gap` | 0.90 / 0.06 | 0.88 / 0.72 |
| `case_dash_40_120_c240` | 0.15 / 0.20 | 0.25 / 0.29 |
| `case_dash_40_120_c360` | 0.20 / 1.18 | 0.45 / **2.09** |
| `case_dash_40_200_c240` | 0.37 / 1.34 | 0.57 / 1.20 |
| `case_only_left` (kanan estimasi) | 0.09 / 0.14 | 1.77 / 2.23 |
| `case_only_right` (kiri estimasi) | 1.77 / 2.09 | 0.08 / 0.12 |
| `case_dash_one_side_right` (kiri estimasi) | 1.08 / 1.54 | 0.88 / 0.72 |
| `case_nomark` | tidak ada garis | tidak ada garis |

### Video (960×540, 30 fps; `proc_width` default)

| Video | Frame | Kiri median / maks | Kanan median / maks | Cakupan | ms/frame |
|---|---|---|---|---|---|
| `case_video_clear` | 120 | 0.14 / 0.17 | 0.15 / 0.18 | 100 % | 21.0 |
| `case_video_wobble` | 120 | 3.42 / 7.52 | 3.50 / 7.44 | 100 % | 20.4 |
| `case_video_belok` | 120 | 0.14 / 2.20 | 0.16 / 2.90 | 100 % | 22.9 |
| `case_video_dashgap` | 90 | 2.63 / 4.82 | 2.88 / 4.92 | 100 % | 19.1 |
| `case_video_toll` | 150 | 2.16 / 3.95 | 2.23 / 4.04 | 100 % | 18.9 |
| `case_video_toll2` | 150 | 2.09 / 4.22 | 2.16 / 3.85 | 100 % | 19.0 |

"Cakupan" = kedua sisi terdeteksi (bukan estimasi) di setiap frame. `wobble`/`dashgap`/`toll`
memang lebih besar karena kamera bergeser dan marka putus-putus: filter temporal sengaja
memperlambat garis agar tidak bergetar.

---

## 9. Batasan yang diketahui

1. **`case_dash_20_300` pada 960 px: 5.3–5.7 px.** Potongan marka 20 baris menjadi ±15 baris
   setelah di-resize, terlalu pendek untuk fit. Resolusi penuh: 0.07–0.22 px.
2. **`case_dash_40_120_c360` pada 960 px: sisi kanan 2.09 px.**
3. **Marka pudar + noise mentah pada resolusi penuh.** `case_faded` (marka 140 vs ambang
   warna 145) dengan noise σ=8 tanpa kompresi JPG gagal total pada `proc_width=None`
   (galat 59–141 px); pada lebar kerja default hasilnya benar. Ambang warna masih tetap.
   Uji `test_faded_raw_full_resolution` sengaja `xfail` sampai ini diperbaiki.
4. **Sisi estimasi** (satu marka saja terlihat): 1.5–2.2 px, dan hanya untuk frame dengan
   sisi yang terlihat cukup kuat.
5. **`offset` dan `turn`** belum terkalibrasi; label di overlay tetap "(kasar)".
6. **Tanpa `ffmpeg`**, video hasil `mp4v` tidak bisa diputar di browser.
7. **UI live belum diuji di browser sungguhan** (sandbox tidak punya browser). Yang sudah
   diuji: endpoint lewat HTTP nyata, dan `static/live.js` di DOM tiruan (jsdom,
   `tests/live_ui_smoke.js`): 24 pemeriksaan lulus — loop kamera, sesi, HUD, overlay, berhenti,
   kamera terputus, galat server, pergantian kamera tanpa loop ganda, mode file gambar
   (gambar input dilukis) dan video.

---

## 10. Perbaikan aplikasi di branch ini

**`web_app.py`**
* Ekstensi dari nama asli; state job persisten; `/status` tanpa log/path; 404/413 ditangani;
  satu job pada satu waktu; pemangkasan job/unggahan/hasil; masker memakai
  `det.debug_overlay()` (sebelumnya memanggil `det.draw(frame, roi, det.color_mask(...))`
  dengan argumen yang tidak cocok dengan API v3 — halaman masker tidak akan pernah terisi);
* `/tests` punya tombol **Proses semua contoh** (26 gambar + 6 video) dengan progres.

**`live_app.py`**
* Validasi `sid`, batas piksel frame (dimensi raksasa ditolak sebelum di-decode lewat
  `encoded_size`), galat JSON untuk 404/413/500;
* mode file: gambar diproses lewat `read_image`, berkas sementara dihapus, error dikembalikan
  sebagai JSON, payload gambar lengkap (HUD bisa diperbarui);
* job video: satu pada satu waktu, job/unggahan lama dipangkas, `result_url` dikembalikan.

**`static/live.js`**
* Gambar input dilukis di kanvas pada mode file (sebelumnya hanya latar gelap).
* Sesi (`sid`) direset saat kamera dimatikan; nomor generasi loop mencegah dua loop berjalan
  bersamaan saat berganti kamera.
* Kanvas mengikuti rasio kamera; rasio sumber tidak lagi diregangkan ke 16:9.
* Tab tersembunyi tidak mengirim frame; kamera yang berhenti sendiri terdeteksi.
* HUD diperbarui dengan cara yang sama untuk kamera dan mode file; polling job lama dibatalkan
  saat berkas baru dipilih; `fileInput.value` direset supaya berkas yang sama bisa diulang.

**`lane_detect.py`**
* `read_image`/`write_image` untuk path non-ASCII; `encoded_size` + `MAX_IMAGE_PIXELS`
  (64 MP) menolak "JPEG bomb" sebelum OpenCV mengalokasikan memori;
  `process_image`/`process_video` gagal keras
  kalau `lane_v2` tidak bisa dimuat; penulis video diperiksa; `--baseline` untuk Hough;
  dead code dihapus; `mask_path` memakai `debug_overlay()`.

**`make_tests.py`**
* Semua fixture dari tabel; `run_all(image_paths, video_paths, out_dir, progress_cb)`
  menghasilkan gambar hasil + masker + video.

---

## 11. Catatan khusus Vercel

Vercel tidak cocok untuk aplikasi ini apa adanya, dan sebaiknya tidak langsung di-deploy:

* Batas body request Vercel Functions ± **4.5 MB**. Video dashcam 1 menit = 30–100 MB, jadi
  upload ditolak sebelum kode dijalankan.
* Batas durasi eksekusi 10–60 detik. Video 1080p 1 menit butuh ±55 detik hanya untuk deteksi
  (pada lebar kerja 960), belum transcode H.264.
* Tidak ada disk persisten: `uploads/`, `results/`, dan state job (`<id>_job.json`) hilang
  tiap invocation. Model thread + polling job tidak punya tempat tinggal.
* `opencv-python-headless` + `ffmpeg` mudah melewati batas ukuran bundel.

**Mode live lebih tidak cocok lagi**, karena `LaneDetector` menyimpan state antar-frame
(koefisien sebelumnya, kualitas, lebar jalur). Di serverless, tiap frame bisa mendarat di
instance berbeda, jadi state hilang dan garis bergetar jauh lebih parah — kelihatan "jalan"
tapi hasilnya salah. Flask juga harus dibungkus `api/index.py` + `vercel.json`.

**Yang realistis:** jalankan di VPS/Fly.io/Railway/Cloud Run (disk + proses panjang). Pakai
Vercel hanya untuk frontend statis jika UI-nya nanti dipisah.

---

## 12. Sisa pekerjaan

1. Ambang warna adaptif terhadap kecerahan jalan (memperbaiki §9.3).
2. Kalibrasi `offset`/`turn`, atau sembunyikan sampai terkalibrasi.
3. `web_app.py`: pindahkan HTML/CSS ke `templates/` + `static/`, ganti `<meta refresh>`
   dengan polling `fetch` ke `/status/<id>`.
4. Streaming upload ke disk (bukan buffer 300 MB) dan batas ukuran yang lebih kecil.
5. Versi dependensi di `requirements.txt`.
6. Uji UI live di browser sungguhan (Playwright dengan kamera palsu).
