# Enhanced Sight v0.2.1 | 23 Desember 2026

- 74 tes lulus pada proyek aktif. Kesalahan koleksi karena salinan versi lama di subfolder diselesaikan dengan testpaths = tests di pytest.ini.
- Doctor sight dan pip check lulus dengan SAHI 0.16.0 serta CUDA 13.0. Jalur RTSP dan MP4 berjalan. Uji akhir MP4 dengan tile 416 memproses 5 frame dan 15 input gambar.
- Pengujian sintetis memeriksa offset crop, NMS per kelas, pemicu multi-skala, urutan sesi, kelas, duplikat, batas IoU dan degradasi gambar.
- Evaluator YOLO11n di CUDA menjalankan 18 kombinasi (3 strategi, 2 confidence, 3 varian gambar) pada 3 frame negatif sintetis per kombinasi. Tidak ada deteksi palsu pada input sederhana tersebut. Tanpa target positif, recall dan F1 belum dapat disimpulkan.
- Validasi tertunda mencakup objek kecil beranotasi, perbandingan model alternatif, cahaya malam, blur kamera nyata dan tinjauan GUI langsung mode sight. Tidak ada ZIP baru untuk patch ini.

---

# Verifikasi v0.2.0 | 23 Desember 2026

Windows, Python 3.14.6 x64, OpenCV 4.14.0.94, NumPy 2.5.1, PyTorch 2.13.0+cu130, TorchVision 0.28.0+cu130, lap 0.5.14 dan Ultralytics 8.4.254.

| Uji | Hasil yang diamati |
|---|---|
| Baseline v0.1.1 | 20 lulus sebelum perubahan |
| setup.cmd -Dev pada venv yang sudah tersedia | pip check bersih, FFmpeg tersedia, CUDA dan NMS lolos |
| Suite lengkap | 66 lulus, 0 gagal, 0 dilewati |
| RTSP EZVIZ raw / detect / track | 102 frame dalam 8,09 dtk / 115 dalam 10,17 dtk / 112 dalam 10,12 dtk |
| Pose dan behavior RTSP | CUDA, FP16, adaptif dan GUI berjalan. |
| Webcam indeks 0 | 156 frame raw dalam 6,50 dtk melalui MSMF |
| MP4 buatan tanpa manusia | 60/60 frame CUDA, uji CPU dibatasi 10 frame berhasil. JSONL dan jalur evaluator CLI berfungsi. Anotasi contoh fiktif hanya untuk memeriksa format |
| Asosiasi keypoint | Callback ByteTrack nyata dengan dua baris sintetis pada tiga frame, urutan deteksi dibalik. ID tetap sesuai titik |
| Skenario TC-001 hingga TC-015 | Geometri dan waktu sintetis, simulasi kegagalan capture, filter zona, FSM, log, review dan evaluasi. Lihat SCENARIO_TESTING.md |

## Masalah selama pengembangan

Tes integrasi awal gagal karena tensor tiruan tidak memiliki panjang. Fixture diperbaiki dan seluruh suite diulang. Percobaan webcam awal satu detik tanpa akses perangkat yang memadai tidak menghasilkan frame. Verifikasi lanjutan dengan backend Windows MSMF selama enam detik berhasil. Argumen half usang diganti dengan quantize=16 pada versi terpasang.

## Pending hardware validation

Belum ada pengukuran akurasi pada manusia beranotasi, pertukaran ID saat berpapasan, gerakan SOS nyata, low light, ROI terkalibrasi lokasi, putus sambung fisik, umur baterai atau soak test. Jendela GUI berjalan dan jalur render diuji otomatis, keterbacaan di lokasi memerlukan tinjauan operator. Instalasi venv baru dari nol dan GPU lain belum diverifikasi. Tidak ada dataset publik atau rekaman CCTV yang didistribusikan.

```powershell
.\.venv-ai\Scripts\python.exe -m pytest -q
.\run.cmd doctor --mode behavior
.\run.cmd run --mode behavior --headless --seconds 15
```
