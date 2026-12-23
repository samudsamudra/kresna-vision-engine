# Evaluasi deteksi luring

Evaluator membandingkan metode pada gambar lokal yang sama. Siapkan bobot deteksi `.pt` tepercaya dan gambar berizin dengan anotasi lengkap. Tidak ada dataset dalam paket. Evaluator tidak memakai kamera atau konfigurasi `.env`. Strategi adaptive dan sahi memerlukan SAHI.

Salin struktur fiktif `detection.example.json` ke `detection.json`. Setiap entri `images` berisi nama berkas relatif terhadap folder JSON dan daftar `boxes`. Setiap kotak berbentuk `[x1, y1, x2, y2, class_id]` dalam piksel gambar asli, kiri atas ke kanan bawah. Gunakan ID kelas model dan daftar kosong untuk gambar negatif. Lengkapi seluruh kelas yang dievaluasi agar objek tanpa anotasi tidak terhitung sebagai FP.

Satu `sequence` bernama menandai rangkaian gambar berurutan. Kelompokkan tanpa selingan dan masukkan `time` dalam detik yang meningkat ketat. Jika waktu kosong, interval bawaan 1/30 detik. Gambar tanpa nama rangkaian selalu memulai sesi baru. Dalam kondisi ini adaptive selalu melakukan sapuan pertama. Gunakan rangkaian kontinu untuk mengukur frekuensi pemurnian yang representatif.

```powershell
.\.venv-ai\Scripts\python.exe -m kresna.detection_eval detection.json --output scores.json --model yolo11n.pt --strategies single adaptive sahi --conf 0.15 0.25 0.5 --classes 0 2 --variants clean low_light motion_blur
.\.venv-ai\Scripts\python.exe -m pytest tests/test_detection_eval.py -q
```

Gunakan nama keluaran JSON baru. Tanpa `--classes`, semua kelas dinilai. Pilihan tambahan meliputi `--device cpu`, `--fp16`, `--imgsz 640`, `--tile 640 --tile-batch 4`, `--overlap 0.2`, `--high-size 1280`, `--scan-interval 10`. Ambang `--iou` berlaku pada NMS detektor, `--merge-iou` pada penggabungan lintas inferensi, dan `--match-iou` hanya pada evaluasi terhadap anotasi.

## Interpretasi

- Setiap kombinasi strategi, confidence dan kondisi diuji ulang. Varian clean memakai gambar asli. Low_light mengalikan intensitas kanal BGR dengan 0,35. Motion_blur memakai rata-rata horizontal 11 piksel. Keduanya diuji terpisah tanpa mengubah anotasi atau menulis citra baru. Simulasi ini belum mencakup derau sensor, kompresi dan arah gerakan nyata.
- Urutkan prediksi menurut confidence menurun. Cocokkan setiap prediksi dengan kotak anotasi bebas pada kelas yang sama dengan IoU tertinggi. IoU adalah rasio luas irisan terhadap gabungan. Kecocokan minimal 0,5 menghasilkan TP, duplikat dan prediksi tanpa pasangan menghasilkan FP, anotasi tersisa menghasilkan FN.
- `per_class` memuat precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2TP/(2TP+FP+FN), IoU rata-rata hanya pada TP dan recall objek kecil. Objek kecil memiliki luas anotasi asli kurang dari 1024 piksel persegi. `micro` menggabungkan hitungan seluruh kelas. Penyebut nol menghasilkan `null`. Hasil ini tidak mengukur mAP.
- `mean_ms` dan `p95_ms` mengukur waktu pemrosesan detektor per gambar termasuk penggabungan. Pembacaan gambar, transformasi, pemuatan bobot dan evaluasi dikecualikan. `--warmup 1` mengulang gambar pertama sekali tanpa memasukkan hasilnya ke pengukuran, kemudian mengatur ulang sesi. `mean_passes` adalah jumlah rata-rata inferensi per gambar. Laporkan perangkat akhir dan periksa log fallback.
- Pisahkan sesi pengembangan dan pengujian. Pilih ambang confidence pada sesi pengembangan, bekukan sebelum pengujian, sertakan gambar negatif dan laporkan jumlah objek kecil. Bandingkan ulang beberapa kali dengan perangkat sama. Hasil gambar sintetis kosong hanya memeriksa jalur perangkat lunak. Validasi deteksi dengan anotasi nyata masih diperlukan.
