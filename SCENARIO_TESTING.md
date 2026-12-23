# Protokol skenario Behavioral Eye

Jalankan dari folder proyek setelah instalasi profil Dev.

```powershell
.\.venv-ai\Scripts\python.exe -m pytest -q tests/test_behavior.py
.\.venv-ai\Scripts\python.exe -m pytest -q tests/test_engine.py -k "reconnect or disconnected"
.\.venv-ai\Scripts\python.exe -m pytest -q
```

`tests/test_behavior.py` menyediakan generator `person()` dengan skala, translasi, ID, posisi lengan, sendi tersembunyi dan confidence yang dapat diubah. Masukkan daftar pose pada setiap timestamp melalui `Behavior.update(t, session, poses)`. Untuk simulasi observasi kosong gunakan daftar kosong. Pengujian ini memeriksa aturan setelah tahap inferensi. Koordinat buatan tidak mengukur kinerja detektor pada manusia nyata.

| ID | Stimulus uji | Kriteria lulus |
|---|---|---|
| TC-001 | Pergeseran mendatar selama 30 observasi | NORMAL, ada durasi bergerak tanpa sinyal |
| TC-002 | Berdiri di tiga skala | STANDING |
| TC-003 | Pose duduk di tiga skala | SITTING |
| TC-004 | Torso miring, tungkai relatif lurus | BENDING |
| TC-005 | Berdiri lalu duduk 1,6 detik kemudian berbaring | Tidak ada sinyal jatuh |
| TC-006 | Transisi cepat ke horizontal lalu bangkit sebelum monitor_s | UNSTABLE → POSSIBLE_FALL → RECOVERED tanpa sinyal |
| TC-007 | Tetap horizontal setelah penurunan cepat | Pemantauan, kandidat prioritas tinggi dan sinyal imobilitas |
| TC-008 | Kedua lengan diangkat, satu lengan melambai singkat | Label gestur tanpa sinyal distress |
| TC-009 | Lima pembalikan arah dengan amplitudo besar | Sinyal distress, berhenti saat lengan turun |
| TC-010 | Pinggul tertutup atau hanya satu sisi tampak | UNKNOWN bila bukti kurang, tetap berdiri jika satu sisi lengkap |
| TC-011 | Dua ID dan satu pose tanpa ID | Analisis terpisah dan pose tanpa ID diabaikan |
| TC-012 | Kegagalan pembacaan dari sumber tiruan di test_engine.py | Frame lama dibersihkan, worker tersambung lagi |
| TC-013 | Confidence rendah sebagai proksi gelap | UNKNOWN dan tanpa sinyal, uji pencahayaan fisik masih perlu |
| TC-014 | Urutan jatuh yang sama pada 3, 8, 15, 30 FPS | Waktu keluaran mengikuti batas detik dengan toleransi sampling dan smoothing |
| TC-015 | ID kedaluwarsa, sesi berubah, perpindahan ekstrem dan jeda data | Riwayat lama tidak dipakai untuk lintasan baru |

Ada pengujian tambahan untuk jongkok di tiga skala dan penolakan konfigurasi tidak valid. Uji TC-012 tidak memutus kamera pengguna. TC-014 membandingkan laju tetap yang berbeda. Jitter dan beban jaringan nyata perlu diukur terpisah.

## Replikasi dengan rekaman berizin

1. Minta persetujuan relawan dan dokumentasikan batas penggunaan data. Gunakan gerak wajar, termasuk duduk dan berbaring perlahan. Jalankan simulasi jatuh dengan urutan titik sintetis. Jangan meminta relawan menjatuhkan diri.
2. Catat kode klip anonim, sudut kamera, pencahayaan, FPS, versi model, ukuran citra dan file ambang. Pisahkan relawan atau lokasi untuk pengembangan dan evaluasi.
3. Tandai waktu kejadian secara independen sebelum membaca prediksi. Ikuti format di `RESEARCH_METHODOLOGY.md`. Sertakan segmen tanpa kejadian untuk mengukur positif palsu.
4. Jalankan `.\run.cmd run --mode behavior --video .\sample.mp4 --thresholds thresholds.example.json` memakai berkas lokal yang berizin. Periksa apakah garis skeleton dan ID tetap terkait saat dua orang berpapasan. Catat waktu hilang, pemulihan ID, durasi UNKNOWN dan alasan setiap kesalahan.
5. Ulangi saat gelap dan ada oklusi. Uji putus sambung hanya pada kamera khusus uji yang diizinkan. Bandingkan sesi sebelum dan sesudah pemulihan serta pastikan tidak ada bukti jatuh yang terbawa dari sesi lama.
