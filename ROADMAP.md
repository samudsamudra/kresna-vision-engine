# Keterbatasan dan validasi berikutnya

| Prioritas | Risiko yang diketahui | Langkah verifikasi |
|---|---|---|
| 1 | Jatuh dari kursi atau ke arah kamera dapat terlewat. Berbaring cepat dan senam lantai dapat memicu kandidat | Anotasi video berizin dari beragam sudut. Gunakan simulasi aman tanpa meminta orang benar-benar jatuh |
| 1 | ID tertukar, hilang, atau tertutup dapat menghapus riwayat atau mengaitkannya ke orang lain | Hitung fragmentasi dan pertukaran ID per sesi saat dua orang berpapasan |
| 1 | Cahaya rendah, kaki terpotong dan tubuh kecil memicu UNKNOWN | Ukur cakupan keypoint dan tingkat UNKNOWN menurut jarak dan pencahayaan |
| 1 | Jaringan terputus dan pemulihan kamera fisik belum diuji secara terkontrol | Uji pada kamera uji dengan izin. Ukur dari gagal baca hingga frame pulih serta reset ID |
| 2 | Batas ROI bergetar dan titik bawah kotak berpindah saat berbaring | Kalibrasi polygon dan uji histeresis sebelum produksi |
| 2 | Lambaian biasa bisa menyerupai SOS | Bandingkan pola pada relawan, ukur ukuran tangan dan biaya tambahan sebelum mempertimbangkan [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) |
| 2 | Estimasi waktu video VFR dan jeda pemrosesan dapat menimbulkan bias TTFA | Gunakan CFR, catat jeda terbesar dan validasi timestamp sumber |
| 3 | Performa sesi panjang dan beban banyak orang belum diketahui | Uji soak, taraf resolusi, daya, suhu dan FP16 sebelum eksperimen ONNX/TensorRT |

Evaluasi deteksi visual dan audit privasi dilakukan sebelum eksperimen Audio AI serta fusi. Penanda ketersediaan audio tetap false. Dashboard web, lokalisasi akustik, multi-kamera dan pengiriman ke petugas di luar lingkup rilis ini.
