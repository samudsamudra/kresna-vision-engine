# Migrasi v0.1.1 ke v0.2.0

1. Simpan salinan versi lama. Ekstrak ZIP ke folder baru. Hindari menyalin .venv-ai antarpath.
2. Salin hanya .env secara lokal. MODEL_PATH, CLASS_IDS dan default mode track tetap berlaku untuk model objek. POSE_MODEL_PATH opsional dengan nilai awal yolo11n-pose.pt. Mode pose selalu memilih person.
3. Jalankan `.\setup.cmd -Dev` lalu `.\run.cmd doctor --mode behavior`. Pada checkout lama dengan profil lengkap dan paket yang cocok, gunakan kembali venv di tempat. File .cmd menghindari perubahan kebijakan PowerShell permanen.
4. Jalankan raw sebelum behavior. Gunakan sumber dan sudut kamera yang sama saat membandingkan konfigurasi. Jangan salin polygon contoh langsung ke penggunaan operasional.
5. Untuk kembali ke rilis lama buka folder cadangan dan jalankan versi tersebut dengan konfigurasi lokalnya. Hasil JSONL v0.2 terpisah dari konfigurasi. Tidak ada migrasi basis data.
