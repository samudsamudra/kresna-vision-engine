# Arsitektur Behavioral Eye

```mermaid
flowchart TD
  A[RTSP TCP / webcam / MP4] --> B[CameraWorker]
  B --> C[Buffer satu frame terbaru]
  C --> D{Mode}
  D -->|sight| S[YOLO full frame]
  S --> T[Single / adaptive / SAHI]
  T --> N[Penggabungan per kelas] --> V
  D -->|raw| V[OpenCV]
  D -->|detect atau track| O[YOLO objek] --> V
  D -->|pose atau behavior| P[YOLO11n Pose + ByteTrack]
  P --> F{Frame segar dan sesi sesuai}
  F -->|ya| K[Pose per baris Results]
  K --> V
  K -->|behavior| H[Geometri dan riwayat per ID]
  H --> M[FSM dan gestur]
  M --> Z[ROI + deduplikasi event]
  Z --> V
  Z --> J[JSONL opsional dan review manusia]
  M --> E[Metadata evaluasi opsional]
  E --> R[Evaluasi offline dengan anotasi]
```

## Enhanced Sight v0.2.1

Sight menggunakan satu instance model deteksi. Single memproses satu gambar utuh. Adaptive menjalankan skala kedua pada frame pertama, setiap N frame, jika kotak lebih kecil dari 0,25% luas gambar atau ada skor di bawah conf + 0,10. Pemicu ini bersifat heuristik. Sesi baru mereset jadwal. Resolusi lebih tinggi tidak memulihkan detail yang telah hilang pada sensor.

Strategi SAHI menambahkan potongan yang tumpang tindih dari get_slice_bboxes ke inferensi gambar utuh. Koordinat lokal digeser ke citra asal. Kedua strategi menyatukan kotak dengan batched_nms SAHI berbasis IoU per kelas. Satu pass pada laporan berarti satu input gambar atau crop meskipun beberapa crop diproses sekaligus. Objek di tepi crop dapat menghasilkan kotak parsial ganda. Lihat [makalah SAHI](https://arxiv.org/abs/2202.06934). Integrasi ini memakai API Python SAHI langsung.

## Audit dan keputusan desain

v0.1.1 memisahkan konfigurasi, log tersanitasi, capture, inferensi dan loop CLI. Thread capture tetap tunggal. Condition melindungi satu frame terbaru, sehingga inferensi lambat tidak menumpuk antrean. Status retry menghapus frame lama dan backoff dibatasi. MP4 memakai jadwal berbasis waktu monoton dan posisi frame dibagi FPS nominal. Gunakan CFR untuk evaluasi. Webcam Windows memakai MSMF. Pembacaan webcam bergantung pada driver dan bisa melewati timeout FFmpeg.

VisionEngine mempertahankan model objek untuk detect dan track. Pose dan behavior memanggil satu kali model.track per frame dengan persist dan bytetrack.yaml, kelas manusia. Satu warm-up gambar kosong mendahului capture. Kode tracker Ultralytics 8.4.254 di trackers/track.py memotong Results sesuai indeks deteksi milik tracker. Adapter membaca kotak, ID dan 17 titik dari baris yang sama, memeriksa dimensi dan jumlah baris. ID kosong boleh digambar tetapi tidak masuk riwayat. Perubahan sesi atau fallback CUDA membuat model baru dan menaikkan nomor sesi tracker. Lihat [pose COCO](https://docs.ultralytics.com/tasks/pose/) dan [tracking](https://docs.ultralytics.com/modes/track/).

Pipeline menerima hanya hasil segar setelah inferensi. Behavior tidak mengimpor model. Riwayat menggunakan waktu sejak awal loop untuk live dan waktu media untuk file. Events mengaitkan sesi, ID dan generasi dengan episode sementara. ID tracker dapat tertukar ketika orang berpapasan. Status UNKNOWN dan batas jeda mengurangi propagasi kesalahan, tanpa menjamin identitas.

## Biaya dan integrasi lanjutan

Decode di CPU, transfer hasil GPU, inferensi dan penggambaran skeleton berbagi durasi satu loop konsumen. Rendering hanya aktif jika ada jendela. TARGET_FPS membatasi laju, sedangkan --adaptive menempatkan jarak minimal berdasarkan rata-rata bergerak biaya frame (bobot baru 0,15, biaya dibatasi 0,5 detik dan dibagi 0,85). Ini menyisakan waktu pemrosesan ketika beban meningkat. Gunakan benchmark untuk memeriksa seberapa banyak frame terlewat.

Antarmuka event menyertakan camera_id, waktu lokal sesi, UTC, bukti dan sensor_availability. Integrasi audio mendatang perlu menyelaraskan jam, menangani ketidakpastian sinkronisasi dan menandai sensor yang tidak tersedia. Versi ini hanya memproses visual. Tidak ada pengenal biometrik atau pengiriman event eksternal.
