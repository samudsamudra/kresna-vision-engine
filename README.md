# KRESNA Vision Engine v0.2.1 | Enhanced Sight

Prototipe riset PKM untuk membantu operator meninjau perubahan postur, indikasi jatuh, imobilitas pascajatuh, gestur dan aktivitas zona. Semua hasil adalah indikasi visual yang perlu ditinjau manusia. Skor belum terkalibrasi. Tidak ada diagnosis, pengenalan identitas, perekaman otomatis atau pengiriman ke layanan darurat.

## Enhanced Sight

Pilih mode sight untuk mendeteksi orang dan kendaraan dengan satu model YOLO. Perintah ini dapat dijalankan di PowerShell pada folder proyek setelah setup profil lengkap.

~~~powershell
.\run.cmd doctor --mode sight
.\run.cmd run --mode sight
.\run.cmd run --mode sight --strategy single --model yolo11n.pt --imgsz 1280 --conf 0.25
.\run.cmd run --mode sight --strategy sahi --tile 960 --tile-batch 4 --overlap 0.2
~~~

Gunakan [opsi detektor](INSTALLATION.md) untuk mengubah resolusi, model, kelas dan confidence. [Evaluasi deteksi](DETECTION_EVAL.md) memuat format anotasi dan uji kondisi cahaya serta blur. Mode behavior tetap memakai YOLO Pose secara terpisah.

## Mulai di Windows

Buka PowerShell pada folder proyek. Jika sudah memakai v0.1.1 di folder yang sama dengan dependensi lengkap, langsung jalankan doctor. Untuk direktori baru jalankan setup dan salin .env secara lokal dari versi sebelumnya. Jika belum ada, isi RTSP_URL pada salinan .env.example. Gunakan jaringan dan kamera berizin. Jaga .env tetap privat.

```powershell
.\setup.cmd -Dev
.\run.cmd doctor --mode behavior
.\run.cmd run --mode behavior
```

Tekan **Q** saat video aktif untuk keluar. Unduhan bobot resmi terjadi pada penggunaan pertama jika belum tersedia. Untuk mencoba tanpa RTSP, pakai `--webcam 0` atau `--video .\clip.mp4`. Jalankan `.\run.cmd run --help` untuk daftar opsi.

| Mode | Fungsi |
|---|---|
| raw | Decode dan tampilkan video |
| detect | Deteksi objek YOLO11n |
| track | Deteksi objek dengan ByteTrack |
| sight | Deteksi objek dengan resolusi tunggal, multi-skala adaptif atau SAHI |
| pose | YOLO11n Pose, skeleton COCO dan ID ByteTrack |
| behavior | Pose, postur, analisis temporal, zona dan event |

```powershell
.\run.cmd run --mode pose --no-boxes
.\run.cmd run --mode behavior --trajectory --zones zones.example.json
.\run.cmd run --mode behavior --video .\clip.mp4 --headless --benchmark perf.json
.\.venv-ai\Scripts\python.exe -m pytest -q
```

Hijau menunjukkan aktivitas normal atau pemulihan, kuning menandai kondisi yang perlu diperhatikan, merah menandai kandidat prioritas tinggi dan abu-abu menandai bukti yang kurang. ID hanya berlaku dalam sesi. Risiko salah klasifikasi mencakup olahraga, berbaring cepat, oklusi dan sudut kamera ekstrem. Jangan gunakan sebagai satu-satunya sistem pemantauan keselamatan.

## Panduan

- [Instalasi dan CLI](INSTALLATION.md), [migrasi](MIGRATION.md), [diagnosis](TROUBLESHOOTING.md) dan [rilis](CHANGELOG.md)
- [Arsitektur](ARCHITECTURE.md), [algoritma](BEHAVIORAL_ALGORITHM.md), [ROI dan verifikasi event](EVENTS.md)
- [Skenario sintetis](SCENARIO_TESTING.md), [metodologi penelitian](RESEARCH_METHODOLOGY.md) dan [hasil tes](TEST_REPORT.md)
- [Batasan dan rencana validasi](ROADMAP.md)

Log event dan ekspor frame metadata bersifat opt-in. Batasi akses berkas riset dan retensinya. Zona ignore hanya menyaring event. Jangan lakukan port forwarding RTSP. Periksa [lisensi Ultralytics](https://www.ultralytics.com/license) sebelum distribusi dan penggunaan lebih lanjut.
