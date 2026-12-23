# Rancangan evaluasi Behavioral Eye v0.2

Pertanyaan penelitian adalah apakah riwayat pose dapat menurunkan alarm palsu saat duduk, berbaring sengaja dan berolahraga tanpa terlalu banyak melewatkan simulasi jatuh atau memperpanjang waktu tunggu operator. Belum ada kesimpulan akurasi dari data lapangan.

## Protokol anotasi

1. Gunakan video laju bingkai tetap (CFR) yang telah disetujui untuk riset. Simulasikan perubahan postur secara aman, misalnya dengan keypoint sintetis. Jangan meminta relawan benar-benar jatuh. Jangan masukkan wajah, nama, URL kamera atau rekaman ke laporan atau repositori.
2. Pisahkan sesi, relawan dan sudut kamera antara pengembangan dan pengujian. Tentukan ambang hanya dengan subset pengembangan. Catat kondisi cahaya, jarak, oklusi, konfigurasi, model, perangkat, FPS dan durasi setiap klip. Sertakan klip negatif panjang dan gerakan biasa yang menyerupai kejadian.
3. Dua penilai menandai waktu awal gerakan dan akhir interval respons yang masih diterima dalam detik sejak awal klip. Tetapkan aturan durasi jendela sebelum melihat prediksi. Selesaikan perbedaan anotasi dan laporkan besar selisih waktu antarpenilai. Gunakan `annotations.example.json` sebagai contoh struktur fiktif.
4. Hubungkan anotasi dengan ID anonim `sesi-generasi-track` dari run yang dinilai. Periksa pemetaan secara manual, terutama ketika beberapa orang tumpang tindih. Jika tidak ada track sama sekali, gunakan ID unik seperti `missed-01` agar kejadian tetap dihitung sebagai FN. Jangan menggandakan anotasi saat ID berganti. Laporkan fragmentasi dan kemungkinan salah asosiasi.

## Menjalankan pengukuran

Ganti nama berkas dengan input yang disetujui. Gunakan nama keluaran baru setiap kali. Hanya metadata per frame yang diperlukan evaluator. Simpan hasil secara lokal dengan akses terbatas dan hapus setelah masa retensi.

```powershell
.\run.cmd run --mode behavior --video .\clip.mp4 --headless --frames frames.jsonl --benchmark perf.json
.\.venv-ai\Scripts\python.exe -m kresna.evaluate frames.jsonl annotations.json --output scores.json
.\.venv-ai\Scripts\python.exe -m pytest tests/test_research.py -q
```

Setiap baris masukan JSONL berisi `time` yang meningkat ketat, `ready_time` dan daftar `people`. Setiap elemen memuat `id`, `aspect`, `posture`, `state` dan `signals`. Berkas ini memuat hasil analisis sebelum penyaringan zona dan cooldown. Gunakan hanya untuk mengevaluasi algoritme. Pengukuran kebijakan notifikasi kepada operator memerlukan log kejadian dan observasi penerimaan tersendiri.

Anotasi berisi `duration_s` untuk seluruh waktu pengamatan serta `events` berisi `id`, `type`, `start` (inklusif), `end` (eksklusif). Interval dengan tipe dan ID sama tidak boleh tumpang tindih. Anotasi FALL wajib mencakup semua kejadian, termasuk daftar kosong pada klip negatif. Kelas tambahan POSSIBLE_DISTRESS_GESTURE dan PROLONGED_IMMOBILITY dievaluasi bila memiliki anotasi atau tercantum dalam daftar `negative_types` untuk klip yang dipastikan negatif.

## Perbandingan berpasangan

Semua metode memakai frame dan track YOLO Pose yang sama agar perbedaan sampling dan detektor tidak mengacaukan perbandingan.

| Kunci | Kriteria positif |
| --- | --- |
| box_only | Lebar kotak dibagi tinggi minimal 1,2, diubah dengan `--aspect` |
| single_pose | Postur LYING_DOWN pada satu frame |
| temporal_pose | State ALERT_CANDIDATE |
| early_fall_signal | Sinyal POSSIBLE_FALL, untuk menilai pengaruh waktu tunggu konfirmasi |

Gabungkan frame positif berturut-turut per ID menjadi satu prediksi jika jarak antarsampel positif paling lama `--merge-s` (default 1 detik). Jeda lebih panjang dapat memecah prediksi pada FPS rendah. Laporkan `max_interframe_gap_s`, `first_frame_s`, `last_frame_s` dan cakupan video. Jangan memakai durasi klip penuh untuk run yang dihentikan lebih awal. Hindari video VFR karena waktu media dihitung dari indeks frame dan FPS nominal.

Prediksi pertama dengan onset dalam interval anotasi pada ID dan tipe yang sama mendapat satu TP. Prediksi terlalu dini, duplikat di luar batas penggabungan dan prediksi tanpa pasangan adalah FP. Setiap anotasi tanpa pasangan adalah FN. Episode yang telah aktif sebelum awal anotasi tidak memperoleh kredit otomatis ketika memasuki interval.

| Metrik per kejadian | Rumus |
| --- | --- |
| Precision | TP / (TP + FP) |
| Recall | TP / (TP + FN) |
| F1 | 2TP / (2TP + FP + FN) |
| False negative rate | FN / (TP + FN) |
| Alarm palsu per jam | 3600 × FP / duration_s |
| TTFA | ready_time prediksi pertama yang cocok dikurangi start |

Nilai tak terdefinisi menjadi `null`. TTFA hanya tersedia bagi TP. Laporkan juga jumlah kejadian terlewat. Untuk file, `ready_time` adalah waktu sejak loop dimulai hingga hasil tersedia, minimal waktu media. Nilainya bisa mencakup drift pemutaran, startup dan inferensi. Untuk live, titik awal frame adalah penerimaan lokal sehingga latensi sebelum decoder tidak terukur. Bila seluruh baris tidak memiliki `ready_time`, evaluator menggunakan `time` dan hanya mengukur selisih waktu sampel. Periksa `ttfa_clock`.

Matriks `frame_confusion_matrix` menghitung TP, FP, TN, FN per pasangan frame dan ID yang terlihat atau sedang dianotasi positif. Status UNKNOWN dianggap tidak memicu. Track positif yang hilang menghasilkan FN untuk frame itu. Orang yang tidak terdeteksi dan tidak dianotasi tidak dihitung sebagai TN. Jangan mencampur matriks ini dengan jumlah kejadian. Untuk agregasi lintas klip jumlahkan pembilang dan penyebut terlebih dahulu, gunakan bootstrap per sesi untuk interval ketidakpastian ketika jumlah sesi memadai.

## Pengukuran sistem

Bandingkan minimal tiga pengulangan per konfigurasi pada perangkat dan video yang sama. Pisahkan startup dingin, pengujian setelah pemanasan, GUI dan headless. Bandingkan presisi numerik, resolusi serta batas FPS satu per satu dan ulangi evaluasi pengenalan pada konfigurasi yang berubah.

- FPS capture dan pemrosesan memakai jumlah frame terdekode dan diproses dibagi waktu loop. `frame_drop_rate` adalah proporsi frame terdekode yang tidak diproses, termasuk pembatasan sengaja dan frame kedaluwarsa. Kehilangan paket sebelum decoding tidak terukur.
- Latensi rata-rata dan P95 dihitung dari sampel frame yang diproses. P95 memakai peringkat terdekat ke atas dengan batas atas bin 0,1 ms. Mode raw tidak melakukan inferensi.
- Utilisasi CPU sistem melalui psutil serta GPU dan VRAM seluruh perangkat NVIDIA indeks 0 melalui pynvml dicuplik paling sering sekali per detik saat ada frame. Rata-rata mencakup proses lain. Lihat `telemetry_samples`. Nilai `null` berarti tidak tersedia.
- `reconnection_s` memuat waktu pemulihan yang teramati. Daftar kosong berarti tidak ada pemulihan terukur. Uji gangguan hanya dengan sumber uji yang boleh diputus.

Uji unit memeriksa hitungan dengan observasi sintetis yang hasilnya diketahui. Validasi pengenalan pada relawan dan evaluasi TTFA dari kamera hingga operator masih memerlukan eksperimen tersendiri.
