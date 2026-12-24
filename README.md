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

## Lisensi dan izin penggunaan

Copyright (C) 2026 samudsamudra. Kode dan dokumentasi asli KRESNA Vision Engine dilisensikan dengan **GNU Affero General Public License versi 3 (AGPL-3.0-only)**. Teks lengkap tersedia di [LICENSE](LICENSE). Pilihan ini selaras dengan penggunaan [Ultralytics YOLO](https://www.ultralytics.com/license) pada proyek riset terbuka ini.

Anda boleh menggunakan, mempelajari, memodifikasi dan mendistribusikan proyek ini, termasuk untuk penggunaan komersial, selama memenuhi ketentuan AGPL-3.0. Saat mendistribusikan kode atau hasil modifikasi, pertahankan pemberitahuan hak cipta dan lisensi, sertakan lisensi, tandai perubahan, serta sediakan corresponding source sesuai ketentuannya. Jika versi yang Anda modifikasi melayani pengguna melalui jaringan, tawarkan akses ke corresponding source versi tersebut sesuai Pasal 13.

Perangkat lunak disediakan tanpa jaminan apa pun, termasuk jaminan kelayakan jual atau kesesuaian untuk tujuan tertentu, sejauh diizinkan hukum. Lihat ketentuan jaminan dan tanggung jawab pada LICENSE.

Dependensi, bobot model dan materi pihak ketiga tetap tunduk pada lisensi pemiliknya masing-masing. Bobot YOLO diunduh terpisah dan tidak disertakan dalam repositori. Lisensi proyek ini tidak memberikan hak atas rekaman, dataset, identitas atau akses kamera pihak lain. Pengguna wajib memperoleh izin yang diperlukan untuk kamera dan data yang digunakan. Untuk penggunaan Ultralytics dalam produk tertutup, periksa opsi Enterprise langsung kepada pemiliknya.
# Experimental fusion laboratory (ARETA)

The isolated `experiment/areta` branch includes an opt-in, CPU-only decision
fusion laboratory. It does not activate microphones or alter live camera modes.
Scores are experimental indications for human review, not proof of an emergency.

```powershell
.\.venv-ai\Scripts\python.exe -m kresna fusion simulate --output artifacts/my-input.json
.\.venv-ai\Scripts\python.exe -m kresna fusion compare --config configs/experiments/areta.json --output artifacts/my-comparison
.\.venv-ai\Scripts\python.exe -m kresna fusion benchmark --output artifacts/my-benchmark
.\.venv-ai\Scripts\python.exe -m kresna fusion evaluate --input artifacts/my-input.json --output artifacts/my-evaluation
.\.venv-ai\Scripts\python.exe -m kresna fusion ablation --output artifacts/my-ablation
```

Use new output paths: existing results are preserved. The example configuration
declares fusion disabled in the product; invoking the laboratory explicitly runs
the experiment. Mathematical fusion requires only the Python standard library.
Optional training and plots use `requirements-fusion.txt`.

See [ARETA specification](docs/research/ARETA_SPECIFICATION.md),
[experiment protocol](docs/research/EXPERIMENT_PROTOCOL.md), and
[merge readiness](docs/research/MERGE_READINESS.md). Synthetic experiments establish
software behavior only; real-world effectiveness and hardware integration remain
unverified. The experiment is not merged into `main`.

