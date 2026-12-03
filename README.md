# Prototipe Deteksi Marka Jalan (Lane Detection)

Prototipe untuk mendeteksi **marka/jalur jalan** dari video atau gambar dashcam.
Mesin deteksi: `lane_v2.py` (OpenCV klasik — ambang warna, window search,
fit polinomial yang distabilkan antar-frame). Tidak butuh model AI besar,
jadi bisa jalan di Termux/Android.

> Catatan: ini deteksi *garis marka*, bukan pemahaman jalan penuh
> (drivable area/segmentation). Akurasi dipengaruhi pencahayaan, cuaca,
> marka pudar, dan posisi kamera.

## Struktur
- `lane_v2.py` — mesin deteksi jalur (dipakai aplikasi web & CLI)
- `lane_detect.py` — CLI pemrosesan video/gambar + transcode H.264
- `live_app.py` — **mode LIVE**: kamera real-time + mode file (Flask)
- `templates/live.html`, `static/app.css`, `static/live.js` — UI mode live
- `web_app.py` — antarmuka web upload (progres, hasil, masker, halaman uji)
- `make_tests.py` — pembuat contoh uji sintetis (`samples/`)
- `tests/test_lane.py` — uji regresi (pytest) terhadap geometri sintetis
- `tests/live_ui_smoke.js` — uji asap UI mode live di DOM tiruan (opsional, butuh Node)
- `pytest.ini`, `requirements-dev.txt`, `.github/workflows/tests.yml` — konfigurasi uji
- `AUDIT.md` — hasil audit kodebase + status perbaikannya
- `requirements.txt` — dependensi Python

> **Syarat penting:** output video H.264 butuh `ffmpeg` terpasang
> (`apt install ffmpeg` / `pkg install ffmpeg` di Termux). Tanpa itu server tetap
> "selesai" tapi file memakai codec `mp4v` yang **tidak bisa diputar di
> Chrome/Firefox**. Mode live menampilkan peringatan bila `ffmpeg` tidak ada.

## Cara pakai

### Mode LIVE — kamera real-time (disarankan untuk mencoba)
```bash
PORT=5001 python -u live_app.py
```
Buka halamannya, tekan **Nyalakan kamera**. Browser mengambil frame dari kamera,
mengirim JPEG kecil (lebar 640 px, ±13 KB) ke `/live/frame`, lalu server
mengembalikan **koordinat kurva + angka** — gambar overlay digambar di browser,
jadi lebih hemat kuota daripada streaming video.

Tersedia juga **Mode file** untuk gambar/video lewat pipeline yang sama (berguna
kalau kamera diblokir), plus pengaturan fps kirim, kualitas JPEG, dan pilihan kamera.

**Kamera butuh HTTPS.** `getUserMedia` diblokir browser pada `http://` biasa.
Kalau Anda membuka `http://<ip-hp>:5001` dari HP lain, izin kamera **tidak akan
muncul** — pakai Mode file, atau taruh di belakang HTTPS (mis. reverse proxy/Caddy,
atau `ngrok`/`cloudflared`). Ini batasan browser, bukan batasan aplikasi.

Biaya kuota mode live pada 8 fps: ±100 KB/detik (±360 MB/jam). Turunkan fps/kualitas
di panel kontrol kalau memakai data seluler.

### Web (upload file)
```bash
PORT=5001 python -u web_app.py
```
Buka `http://127.0.0.1:5001` (atau `http://<ip-hp>:5001` dari perangkat lain
di jaringan yang sama). Halaman hasil menampilkan:
- video/gambar hasil overlay,
- **goyangan garis** (median geser posisi per frame — makin kecil makin stabil),
- **cakupan** tiap sisi (berapa persen frame terdeteksi, berapa yang estimasi),
- **kualitas** tiap sisi (kuat/sedang/lemah),
- untuk gambar: **masker deteksi** (area yang dianggap marka).

Job diproses satu per satu; halaman job tetap bisa dibuka setelah server restart
selama file hasil belum terpangkas (state job disimpan di `results/<id>_job.json`).

Halaman `/tests` menampilkan galeri contoh uji (`samples/`) beserta hasil
deteksinya. Pada clone baru hasilnya kosong — tekan **Proses semua contoh**
di halaman itu, atau jalankan `python make_tests.py --run`.

### CLI
```bash
python lane_detect.py --input input.mp4 --output output.mp4
python lane_detect.py --image frame.jpg --output out.jpg
python lane_detect.py --input input.mp4 --output out.mp4 --baseline   # pembanding: Canny + Hough
```

### Uji
```bash
pip install -r requirements-dev.txt
python -m pytest                 # ±70 detik
python -m pytest -k "not slow"   # lewati uji video
```

Uji opsional untuk UI mode live (`static/live.js`) di DOM tiruan, butuh Node:

```bash
npm i --no-save jsdom && node tests/live_ui_smoke.js
```

## Cara kerja (ringkas)
1. **Masker warna** putih/kuning terang, dibersihkan (closing + opening), lalu
   dipotong ROI trapesium. Marka yang terpotong tepi miring ROI ikut disertakan
   (`grow_roi`), supaya tikungan tajam tidak kehilangan marka yang masih ada di layar.
2. **Window search** (histogram bagian bawah → jendela ke atas), lalu **pusat
   marka per baris**: untuk tiap baris dipakai potongan piksel yang *paling dekat*
   dengan prediksi kurva, bukan rata-rata semua piksel — mobil putih atau bayangan
   di samping marka tidak ikut menggeser pusatnya.
3. **Fit polinomial derajat ≤ 2** pada koordinat ternormalisasi (`u = y/h`) dengan
   **IRLS berbobot Cauchy**. Derajat 2 hanya diterima kalau sisa galatnya turun
   jelas *dan* kurvanya benar-benar berbeda dari garis lurus. Bentuk frame
   sebelumnya hanya dipakai sebagai prior lemah pada koefisien kelengkungan.
4. **Gerbang**: bentuk kasar (tidak keluar layar / tidak terlalu miring), sebaran
   piksel di sekitar kurva, **dukungan piksel** (bagian kurva yang benar-benar di
   atas marka), dan lompatan posisi per frame (ditolak; diterima lagi setelah
   konsisten beberapa frame).
5. **Kelengkungan bersama**: sisi yang datanya pendek (potongan putus-putus kecil)
   meminjam kelengkungan dari sisi lain atau dari titik hilang.
6. **Smoothing antar-frame** pada *nilai kurva* di tiga titik (atas/tengah/bawah)
   dengan filter alpha-beta, bukan pada koefisien satu-satu — bentuk tidak berubah
   aneh dan tidak terjadi pergeseran bertahap.
7. **Sisi yang tidak terlihat** diperkirakan dari model lebar jalur yang dipelajari
   (atau cermin kalau kedua sisi belum pernah terlihat) dan ditandai "estimasi".
   Kalau marka hilang > `max_missing` frame, garis sisi itu tidak digambar (bukan
   dipertahankan di tempat acak).
8. **Lebar kerja** `proc_width` (default 960 px): frame yang lebih lebar di-resize
   dulu, lalu state dan koefisien diskalakan balik ke resolusi asli.

## Penyesuaian
Semua ada di `lane_v2.py` (`LaneDetector.__init__`):
- `proc_width` — lebar kerja deteksi (`None` = resolusi asli).
- `grow_roi` — sertakan marka yang terpotong tepi miring ROI.
- `max_jump_pct` — toleransi lompatan posisi per frame (persen lebar).
- `max_missing` — berapa frame marka boleh hilang sebelum garis disembunyikan.
- `estimate_missing` — boleh/tidak menebak sisi yang tidak terlihat.
- `color_min_v` / `color_max_s` — ambang warna putih.
- `roi_vertices()` — bentuk area jalan yang diproses.

## Hasil uji
Diukur terhadap geometri sintetis yang diketahui persis (`make_tests.lane_x`);
rinciannya di `AUDIT.md` §4. Semua angka dalam piksel pada resolusi asli.

**Gambar** (RMS galat; resolusi penuh → lebar kerja 960 px):

| Kelompok | Resolusi penuh | 960 px |
|---|---|---|
| Marka penuh: lurus, tikungan, malam, portrait | 0.01–0.25 | 0.01–0.37 |
| Marka putus-putus (40/40 … 40/200, big gap) | 0.05–0.90 | 0.06–0.72 |
| Putus-putus + tikungan (`_c240`, `_c360`) | 0.15–0.57 | 0.20–2.09 |
| `case_dash_30_240` | 1.29 / 1.45 | 0.54 / 0.81 |
| `case_dash_20_300` | 0.07 / 0.22 | **5.30 / 5.73** |
| Satu sisi: sisi terlihat / sisi estimasi | 0.04–0.88 / 1.08–1.77 | 0.12–0.72 / 1.54–2.23 |
| `case_nomark` | tidak ada garis | tidak ada garis |

**Video** 960×540 (median / maksimum RMS per frame; cakupan kedua sisi 100 %):

| Video | Kiri | Kanan |
|---|---|---|
| `case_video_clear` | 0.14 / 0.17 | 0.15 / 0.18 |
| `case_video_wobble` (kamera goyang) | 3.42 / 7.52 | 3.50 / 7.44 |
| `case_video_belok` | 0.14 / 2.20 | 0.16 / 2.90 |
| `case_video_dashgap` | 2.63 / 4.82 | 2.88 / 4.92 |
| `case_video_toll` | 2.16 / 3.95 | 2.23 / 4.04 |
| `case_video_toll2` | 2.09 / 4.22 | 2.16 / 3.85 |

**Kecepatan** (sandbox, satu inti): ±20 ms/frame pada 960×540 (±50 fps);
1080p 30 ms/frame (33 fps) pada lebar kerja 960, bandingkan 82 ms/frame (12 fps)
pada resolusi penuh.

## Batasan yang diketahui
- `case_dash_20_300` pada 960 px meleset 5–6 px: potongan marka 20 baris terlalu
  pendek setelah di-resize. Pada resolusi penuh hasilnya 0.07–0.22 px.
- `case_dash_40_120_c360` pada 960 px: sisi kanan 2.1 px.
- Marka pudar (`case_faded`: marka 140 vs ambang warna 145) dengan noise mentah
  pada resolusi penuh bisa gagal total; pada lebar kerja default hasilnya benar.
  Ambang warna masih tetap, belum adaptif terhadap kecerahan jalan.
- Video dengan kamera goyang atau marka putus-putus: 2–7 px, karena filter
  temporal sengaja memperlambat garis (trade-off dengan getaran).
- Sisi yang diestimasi (satu marka saja terlihat) meleset 1.5–2.2 px.
- Angka **offset** dan **tikungan** di overlay belum terkalibrasi (masih "kasar").
- Tanpa `ffmpeg`, video hasil memakai `mp4v` dan tidak bisa diputar di browser.

## Pengembangan lanjut
- Ambang warna adaptif terhadap kecerahan jalan (marka pudar / malam).
- Deteksi area jalan (drivable area) dengan model segmentasi ringan (ONNX).
- Kalibrasi kamera -> estimasi jarak/kecepatan.
- Deteksi kendaraan/plat.
