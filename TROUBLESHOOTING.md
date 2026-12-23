# Diagnosis Behavioral Eye

- Skrip diblokir di PowerShell. Jalankan .\run.cmd atau .\setup.cmd dari folder proyek. Untuk file tepercaya yang ditandai sebagai unduhan, lihat INSTALLATION.md.
- Pose gagal dimuat. Periksa POSE_MODEL_PATH, akses bobot resmi dan tipe model pose. Uji dahulu dengan --mode pose --headless --seconds 15.
- Skeleton putus atau UNKNOWN. Periksa sudut, ukuran tubuh, keterlihatan pergelangan kaki, pencahayaan dan min_conf. Jangan menurunkan ambang tanpa mengevaluasi kesalahan.
- Tidak ada event. Pastikan mode behavior, ID stabil, zona monitor, cooldown dan --events-stdout atau --event-log. Jeda frame di atas gap_s menghapus bukti gerakan.
- Webcam kosong. Periksa izin kamera Windows, aplikasi lain dan nomor indeks. Coba --mode raw --webcam 0 --seconds 10.
- File keluaran ditolak. Gunakan nama lokal baru per run, JSON untuk benchmark, JSONL untuk event dan frames.


## Mode raw gagal sebelum kamera dibuka

Versi 0.1.0 menangkap exception dan hanya mencetak tipenya. Mode raw memuat `cv2`, `numpy`, lalu `dotenv`. Pesan lama `ModuleNotFoundError` sendirian belum mengidentifikasi modul mana yang hilang. Impor tersebut terjadi sebelum kamera dibuka. Pada salinan asli, interpreter Python 3.13.15 mereproduksi pesan itu karena modul cv2 belum terpasang. Venv lama tidak terlihat dari lingkungan kerja, jadi modul yang hilang di venv tersebut belum dikonfirmasi.

```powershell
$python = Join-Path $PWD '.venv-ai\Scripts\python.exe'
& $python -c "import sys; print(sys.executable); print(sys.version)"
& $python -m pip --version
& $python -m pip check
& $python -m pip show opencv-python numpy python-dotenv
& $python -c "import cv2, numpy, dotenv; print(cv2.__version__); print(numpy.__version__)"
```

Lokasi `pip` harus mengarah ke `.venv-ai`. Jika `python` dari terminal mengarah ke WindowsApps atau interpreter lain, gunakan skrip aplikasi atau path eksplisit di atas. PyTorch dan Ultralytics dibutuhkan untuk mode deteksi dan pelacakan. Periksa paket pada interpreter aktif sebelum menginstal ulang.

Untuk diagnosis stack trace gunakan `python -m kresna --debug run --mode raw` melalui interpreter proyek. Gunakan `--json-logs` sebelum subcommand untuk log terstruktur.

## Kamera gagal dibuka atau terus reconnect

- Periksa akses laptop ke jaringan kamera. `Test-NetConnection 192.168.1.2 -Port 554` memeriksa TCP. Validasi autentikasi dan decode dengan VLC atau KRESNA.
- Buka stream yang sama di VLC. Tutup VLC sebelum mencoba KRESNA jika kamera membatasi koneksi simultan.
- Cocokkan path RTSP dengan URL yang berhasil di VLC. Simpan autentikasi di `.env` dan lakukan URL percent encoding pada karakter khusus dalam username atau password.
- Jika koneksi sempat berhasil, kegagalan baca berikutnya bisa timbul dari putus jaringan, timeout, atau decoder yang gagal memperoleh frame.
- Periksa `OPEN_TIMEOUT_MS` dan `READ_TIMEOUT_MS`. Waktu pemulihan mencakup timeout native, backoff, dan waktu sampai frame pertama terbaca.

## CUDA tidak dapat digunakan

1. Jalankan `nvidia-smi` untuk memeriksa driver NVIDIA.
2. Jalankan diagnostics dari interpreter aplikasi. Periksa CUDA runtime wheel dan hasil operasi CUDA dasar.
3. Gunakan profil instalasi CUDA untuk Blackwell. `DEVICE=auto` memberi fallback ke CPU saat CUDA tidak dapat dipakai. Pilih `DEVICE=cpu` untuk mengisolasi masalah.
4. Jika kapasitas VRAM atau throughput menjadi kendala, coba `IMAGE_SIZE=416` dan turunkan target FPS. Gunakan substream jika kamera menyediakannya.

## Jendela gagal dibuka

Gunakan `opencv-python` dengan dukungan GUI. Periksa konflik dengan `opencv-python-headless` di venv. Gunakan `--headless` dan batas waktu untuk menguji decode tanpa jendela.

## Membagikan hasil diagnosis

Bagikan nama modul yang hilang, nomor versi, dan bagian status yang relevan. Simpan `.env`, URL RTSP aktual, dan tangkapan layar berisi autentikasi secara lokal. Periksa keluaran pihak ketiga sebelum membagikannya.
