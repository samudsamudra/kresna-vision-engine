# Changelog

## v0.2.1 | Enhanced Sight

- Menambahkan mode sight, dukungan inferensi multi-skala adaptif, SAHI dalam batch, penggabungan per kelas dan statistik deteksi.
- Menambahkan opsi model, resolusi, confidence, IoU dan kelas untuk detect, track dan sight.
- Menambahkan evaluator deteksi gambar lokal, recall objek kecil, reduksi cahaya sintetis dan simulasi motion blur. Lihat DETECTION_EVAL.md.
- Mempertahankan mode behavior serta konfigurasi kamera yang sudah tersedia.

## v0.2.0 | Behavioral Eye

- Menambahkan mode pose dan behavior dengan satu model YOLO11 Pose dan ByteTrack per sesi.
- Menambahkan postur, FSM jatuh, gestur, ROI, event, review offline dan tampilan OpenCV.
- Menambahkan webcam, penjadwalan MP4, opsi adaptif, warm-up, FP16, benchmark dan evaluator tiga baseline.
- Mempertahankan raw, detect, track, fallback CPU, .env dan skrip Windows. Menambah pencarian interpreter Python Manager.
- Menambahkan pengujian sintetis, parameter JSON dan protokol penelitian. Lihat [migrasi](MIGRATION.md) dan [keterbatasan](ROADMAP.md).


## v0.1.1 — First Eye

| Temuan pada v0.1.0 | Perubahan |
| --- | --- |
| `ModuleNotFoundError` tidak mengungkapkan nama modul yang hilang | Diagnosis melaporkan nama modul dan memakai log debug tersanitasi |
| Instalasi manual berisiko menggunakan interpreter berbeda | `setup.ps1` dan `run.ps1` menggunakan `.venv-ai` untuk instalasi serta eksekusi |
| Diagnostics kamera dan profil mode belum tersedia | Doctor memeriksa konfigurasi dan dependensi sesuai mode |
| Status retry sulit dibedakan dari error decode | Status koneksi, kegagalan, dan retry dicatat terpisah dengan opsi log JSON |
| Inferensi membatasi person tanpa opsi pengaturan kelas atau IoU | Filter kelas, IoU, dan batas FPS dapat diatur |
| Resolusi perangkat hanya memeriksa ketersediaan CUDA | Diagnostics menjalankan operasi CUDA dasar dan pipeline dapat memakai CPU saat CUDA tidak dapat dipakai |
| CLI hanya menerima kamera RTSP | Sumber video lokal tersedia melalui `--video` untuk pengujian reproduksibel |
| Metadata perangkat tidak muncul pada overlay | Overlay mencakup perangkat inferensi, laju frame hasil, dan waktu pemrosesan |
