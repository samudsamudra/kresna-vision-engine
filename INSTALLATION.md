# Instalasi Enhanced Sight v0.2.1 di Windows 11

Jalankan perintah dari folder proyek yang berisi `setup.ps1` dan `run.ps1`. Pilih profil sesuai kebutuhan. Skrip menggunakan interpreter di `.venv-ai` sehingga aktivasi manual dan alias Python WindowsApps tidak diperlukan.

| Profil | PowerShell | Kegunaan |
| --- | --- | --- |
| CUDA | `.\setup.cmd` | Deteksi dan tracking dengan wheel CUDA 13.0 untuk GPU Blackwell |
| CPU | `.\setup.cmd -Cpu` | Deteksi dan tracking dengan wheel CPU |
| Raw | `.\setup.cmd -RawOnly` | Membaca video tanpa memasang stack inferensi |
| Dev | `.\setup.cmd -Dev` | Tambahkan dependensi pengujian pada profil yang dipilih |

Gunakan CPython x64 versi 3.12 sampai 3.14 dengan build standar. Jika launcher memilih interpreter yang tidak sesuai, berikan path absolut, misalnya `.\setup.cmd -PythonExe 'C:\path\to\python.exe'`. Wheel GPU menyediakan CUDA runtime. Gunakan driver NVIDIA seri R580 atau yang lebih baru untuk profil CUDA 13.0. [Panduan PyTorch](https://pytorch.org/get-started/locally/) [Kompatibilitas driver NVIDIA](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html)

Gunakan `run.cmd` untuk menjalankan Python langsung. `setup.cmd` menjalankan `setup.ps1` dengan RemoteSigned hanya untuk proses instalasi. Jika PowerShell menolak file skrip yang diunduh, tinjau isinya lalu gunakan `Unblock-File .\setup.ps1` jika file itu tepercaya.

## Konfigurasi

```powershell
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Gunakan nilai `RTSP_URL` yang berhasil di VLC. Lakukan URL percent encoding pada karakter khusus dalam username dan password. Variabel proses mengambil prioritas dari `.env`. Untuk pengujian video lokal, gunakan `--video` dengan path file. Jangan menambahkan kredensial ke skrip, perintah, atau repository.

| Variabel | Nilai awal | Penggunaan |
| --- | --- | --- |
| `RTSP_URL` | Diisi lokal | URL RTSP yang diotorisasi |
| `CAMERA_ID` | `CAM-001` | Label di overlay dan status |
| `MODEL_PATH` | `yolo11n.pt` | Nama bobot Ultralytics atau path lokal |
| `DEVICE` | `auto` | Coba CUDA dan gunakan CPU jika CUDA tidak dapat dipakai. Pilih `cpu` untuk memaksa CPU |
| `IMAGE_SIZE` | `640` | Ukuran input inferensi dalam kelipatan 32 |
| `CONFIDENCE` | `0.25` | Ambang confidence YOLO |
| `IOU_THRESHOLD` | `0.7` | Ambang IoU YOLO |
| `CLASS_IDS` | `0` | Filter person pada model COCO. Masukkan daftar ID dipisah koma atau gunakan `all` |
| `TARGET_FPS` | `0` | Batas laju pemrosesan. Nol menonaktifkan pembatas |
| `OPEN_TIMEOUT_MS`, `READ_TIMEOUT_MS` | `5000` masing-masing | Timeout pembukaan dan pembacaan stream |
| `RECONNECT_MIN_S`, `RECONNECT_MAX_S` | `1`, `15` | Batas minimum dan maksimum backoff |
| `MAX_FRAME_AGE_S` | `2` | Batas umur frame sejak decode lokal |

## Deteksi Enhanced Sight

Profil lengkap memasang sahi 0.16.0. Untuk memperbarui venv v0.2 dengan profil CUDA, jalankan .\setup.cmd -Dev di folder yang sama. Pertahankan -Cpu bila menggunakan profil CPU. RawOnly tidak memasang detektor.

~~~powershell
.\run.cmd run --mode sight --strategy adaptive --imgsz 640 --high-size 1280 --scan-interval 10 --conf 0.20
.\run.cmd run --mode sight --strategy single --imgsz 1280 --model yolo11n.pt --classes 0,2,3,5,7
.\run.cmd run --mode sight --strategy sahi --tile 960 --overlap 0.20 --tile-batch 4 --merge-iou 0.5 --benchmark hasil01.json --seconds 30
.\run.cmd run --mode track --classes road --imgsz 960 --conf 0.25
~~~

- Mode detect, track dan sight menerima --model, --imgsz, --conf, --iou dan --classes. Opsi berlaku satu run di atas konfigurasi .env. Gunakan checkpoint deteksi YOLO tepercaya, misalnya yolo11n.pt atau path absolut bobot .pt lokal. Resolusi kelipatan 32. Semakin tinggi resolusi semakin besar kebutuhan komputasi dan memori.
- Default kelas khusus sight adalah road, yaitu COCO 0 orang, 1 sepeda, 2 mobil, 3 motor, 5 bus, 7 truk. Pilih all atau daftar ID sesuai model kustom. Detect dan track tetap memakai CLASS_IDS bila tidak ada argumen. Interpretasi jumlah person pada sight mengasumsikan ID 0.
- Default sight adalah adaptive. Resolusi kedua secara otomatis memakai nilai terbesar antara 1280 dan ukuran dasar + 320. Pilih --high-size lebih besar dari ukuran dasar. --scan-interval menghitung frame yang diproses. Opsi --adaptive terpisah untuk pengaturan laju loop.
- SAHI memakai tile 640, overlap 0,2 dan batch 4 secara default. Gunakan tile 960 sebagai awal pada kamera ini. Jika GPU kekurangan memori, turunkan --tile-batch ke 1. Rentang batch 1 sampai 16, tile 128 sampai 4096, overlap 0 sampai 0,6. Maksimal 128 potongan. Coba --fp16 pada CUDA dan bandingkan akurasi dengan FP32.
- --conf menyaring skor awal, --iou untuk NMS YOLO dan --merge-iou untuk penggabungan lintas skala atau potongan. Nilai ambang lebih rendah pada confidence dapat menambah deteksi lemah dan alarm palsu. Gunakan [evaluasi teranotasi](DETECTION_EVAL.md) untuk menentukan nilai.
- --benchmark menyimpan statistik agregat. by_class menghitung kotak lintas frame. Satu objek dapat dihitung berulang kali. Tidak ada tracking atau analisis perilaku di mode sight.

## Mode baru dan opsi

Untuk pose atau behavior, gunakan profil lengkap CUDA atau CPU. Ultralytics mengunduh yolo11n-pose.pt saat dibutuhkan. Untuk penggunaan offline siapkan bobot tepercaya lebih dahulu dan isi POSE_MODEL_PATH pada .env lokal. Model kustom harus menghasilkan 17 titik COCO dengan confidence. IMAGE_SIZE mengatur resolusi inferensi. Webcam dan video lokal tidak memerlukan RTSP_URL.

~~~powershell
.\run.cmd doctor --mode behavior
.\run.cmd run --mode pose --webcam 0
.\run.cmd run --mode behavior --thresholds thresholds.example.json --zones zones.example.json --trajectory
.\run.cmd run --mode behavior --video .\clip.mp4 --headless --frames frames01.jsonl --benchmark perf01.json
.\run.cmd run --mode behavior --no-boxes --no-skeleton --no-roi --event-log events01.jsonl
~~~

| Opsi | Dampak |
|---|---|
| --webcam N atau --video FILE | Pilih satu sumber lokal. Jika kosong gunakan RTSP |
| --boxes, --skeleton, --roi, --trajectory | Overlay pose atau behavior. Awalan --no- mematikan. Trajectory awalnya mati dan memerlukan riwayat behavior, ROI memerlukan --zones |
| --thresholds FILE | JSON parameter [algoritma](BEHAVIORAL_ALGORITHM.md). Pose memakai min_conf |
| --zones FILE | Polygon JSON behavior. Tanpa file, seluruh frame dipantau |
| --cooldown S | Jeda pengulangan kandidat sejenis, default 10 detik |
| --events-stdout, --event-log FILE | Event JSON ke terminal atau JSONL lokal. Keduanya mati secara default |
| --frames FILE | Metadata untuk evaluasi behavior. Tidak memuat citra, mencakup semua track termasuk zona ignore |
| --benchmark FILE | Statistik JSON saat loop selesai. psutil dan nvidia-ml-py opsional untuk telemetri |
| --adaptive | Sesuaikan interval pemrosesan dengan biaya frame, tetap patuhi TARGET_FPS |
| --fp16 | Coba FP16 untuk pose dan behavior di CUDA. CPU tetap FP32 |
| --no-warmup | Lewati pemanasan pose sehingga startup model masuk waktu loop |

Pakai nama file baru dengan ekstensi .jsonl untuk event dan metadata atau .json untuk metrik. Direktori keluaran harus sudah ada. Jangan menyimpan log di folder tersinkronisasi tanpa persetujuan. Untuk log aplikasi gunakan --json-logs sebelum run. Lihat [panduan event](EVENTS.md) untuk review offline.

## Referensi PowerShell

| Tujuan | Perintah |
| --- | --- |
| Periksa dependensi raw dan konfigurasi | `.\run.cmd doctor --mode raw` |
| Periksa dependensi tracking dan CUDA | `.\run.cmd doctor --mode track` |
| Uji baseline CCTV | `.\run.cmd run --mode raw` |
| Uji deteksi video lokal | `.\run.cmd run --mode detect --video .\sample.mp4` |
| Ukur pipeline RTSP selama 30 detik | `.\run.cmd run --mode track --headless --seconds 30` |
| Ambil log terstruktur | `.\run.cmd --json-logs run --mode raw --headless --seconds 30` |
| Periksa stack trace tersanitasi | `.\run.cmd --debug run --mode raw` |
| Jalankan suite setelah instalasi Dev | `.\.venv-ai\Scripts\python.exe -m pytest -q` |
| Periksa konsistensi paket | `.\.venv-ai\Scripts\python.exe -m pip check` |

`--seconds` adalah batas durasi loop aplikasi. Startup model dan penghentian decoder dapat menambah durasi aktual. `--max-frames` menghentikan run setelah jumlah frame hasil yang diminta. Kode keluar `0` menunjukkan run menghasilkan frame, `1` menunjukkan error aplikasi, `2` menunjukkan run selesai tanpa frame, dan `130` menunjukkan interupsi.

## Verifikasi kamera di laptop

1. Jalankan `.\run.cmd doctor --mode raw` lalu `.\run.cmd run --mode raw --headless --seconds 30`. Pastikan status mencapai online dan jumlah frame yang diproses lebih dari nol.
2. Jalankan `.\run.cmd run --mode track`. Periksa overlay perangkat, kotak deteksi, dan ID saat orang yang sama bergerak dalam satu sesi.
3. Untuk kamera uji yang boleh diputus sementara, hentikan akses jaringan lalu pulihkan. Periksa catatan retry, transisi online, sesi baru, serta waktu dari pemulihan jaringan sampai frame baru muncul.
4. Untuk perbandingan CPU dan GPU, gunakan video lokal, satu nilai ukuran input, dan durasi yang sama setiap run. Rekam jumlah frame, throughput, dan mean inference dari ringkasan. Throughput mencakup pacing sumber, startup serta waktu tunggu, sehingga run dengan video lokal tetap dibatasi laju sumber. Catat juga versi wheel dan driver.

## Tinjauan dependensi

Rentang Ultralytics lama mencakup versi dalam advisory rantai pasok PYSEC-2024-154. Profil instalasi menggunakan versi di luar rentang itu. [Advisory PyPA](https://github.com/pypa/advisory-database/blob/main/vulns/ultralytics/PYSEC-2024-154.yaml)

Profil inferensi memasang PyTorch 2.13.0 dengan TorchVision 0.28.0. Versi PyTorch ini memuat perbaikan GHSA-rrmf-rvhw-rf47. [Advisory PyTorch](https://github.com/advisories/GHSA-rrmf-rvhw-rf47) | [Matriks wheel Windows](https://pytorch.org/get-started/previous-versions/)

Gunakan bobot dari sumber yang dipercaya karena pemuatan checkpoint bergantung pada format dan perilaku library. Jika melakukan verifikasi dependensi di laptop yang memiliki akses jaringan, jalankan pip-audit dari lingkungan audit terpisah terhadap direktori `.venv-ai\Lib\site-packages`. `pip check` memeriksa konflik metadata dependensi.
