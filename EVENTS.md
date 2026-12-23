# Zona, kejadian, dan verifikasi operator

Mode `behavior` memproses kejadian di memori. Tanpa `--zones`, seluruh gambar dipantau. Tanpa `--event-log`, aplikasi tidak menulis berkas kejadian. Contoh berikut memakai polygon ilustratif yang perlu disesuaikan dengan sudut kamera.

```powershell
.\run.cmd run --mode behavior --zones .\zones.example.json --events-stdout
.\run.cmd run --mode behavior --zones .\zones.example.json --event-log .\sesi01.jsonl --cooldown 10
```

## Menyusun polygon

Salin [zones.example.json](zones.example.json) lalu ubah `zones`. Setiap zona mempunyai `name` unik (1–40 karakter huruf ASCII, angka, garis bawah atau tanda hubung), `kind`, dan `points`. Urutkan 3–128 titik sesuai keliling tanpa mengulang titik pertama atau membuat garis berpotongan. Setiap pasangan koordinat adalah `[x/lebar, y/tinggi]` dalam rentang 0–1 dari sudut kiri atas. Perubahan crop atau arah kamera memerlukan penyesuaian ulang.

| Jenis | Efek |
|---|---|
| `observe` | Hitung orang dan laporkan kunjungan. |
| `monitor` | Selain mencatat kunjungan, batasi penerbitan indikasi perilaku ke gabungan semua zona ini bila ada. |
| `ignore` | Prioritas tertinggi saat bertumpuk. Hanya jumlah agregat zona ini yang diperbarui. Tutup episode sebelumnya pada pengamatan terakhir di luar zona abaikan. |

Uji ray casting memakai titik tengah sisi bawah bounding box. Batas polygon termasuk bagian dalam. Orang berbaring, kaki terpotong, atau kotak yang bergetar dekat batas bisa menghasilkan asosiasi keliru. Satu ID dapat masuk beberapa zona sehingga jumlah antarzona tidak boleh langsung dijumlahkan. Kunjungan dimulai pada pengamatan pertama di dalam, termasuk saat aplikasi baru dinyalakan. `Events.dwell[id][nama]` menyatakan detik sejak awal kunjungan. `Events.counts` hanya menghitung ID yang terlihat pada frame terkini. Jeda pendek saat ID hilang masih termasuk waktu kunjungan apabila orang muncul kembali sebelum kedaluwarsa.

**Batas privasi** — ROI menyaring penerbitan kejadian. Pose, riwayat temporal, overlay, serta ekspor penelitian opsional `--frames` masih mencakup seluruh gambar. Indikasi di dalam zona bisa menggunakan riwayat sebelum masuk. Hindari memakai kamera yang mencakup area tanpa izin. Gunakan penyimpanan lokal non-sinkron, batasi akses, dan hapus metadata sesuai masa retensi penelitian. Nama kamera dan zona harus berupa label anonim.

## Kontrak JSON

Setiap baris JSONL mewakili satu perubahan. Berkas keluaran harus baru, berakhiran `.jsonl`, di direktori yang sudah tersedia. Satu kejadian dapat memiliki beberapa baris. Hitung awal kejadian memakai `status == "OPEN"`, atau hitung `event_id` unik.

| Kolom | Makna |
|---|---|
| `event_id` | UUID acak per episode atau kunjungan. |
| `camera_id`, `session`, `tracking_id`, `generation` | Label kamera, sesi tracker, ID anonim dan inkarnasi ID dalam proses ini. Jangan sambungkan ID antarproses. |
| `event_type` | `POSSIBLE_FALL`, `PROLONGED_IMMOBILITY`, `POSSIBLE_DISTRESS_GESTURE`, `ZONE_ENTRY` atau `ZONE_EXIT`. |
| `timestamp`, `time_s` | UTC saat baris diterbitkan dan waktu observasi dalam detik sejak awal run atau timeline video. Saat kehilangan ID, waktu observasi terakhir dapat lebih awal dari penerbitan. |
| `duration_s` | Waktu sejak episode dibuka, bernilai nol saat dibuka. Lama diam dan lama berbaring terukur tersedia terpisah dalam fitur. |
| `indication_score` | Bobot aturan tanpa kalibrasi probabilitas. Nilai 1 pada kunjungan menandai hasil tes geometri dan tidak menyatakan risiko. |
| `features` | Konteks zona atau fitur postur, gerak, reliabilitas, gestur, state, dan nama zona terkait. |
| `sensor_availability` | `vision` aktif, `audio` belum tersedia. Untuk integrasi mendatang, sinkronkan waktu sensor sebelum melakukan fusion. |
| `status`, `reason` | `OPEN`, `UPDATED` saat meningkat ke kandidat prioritas, `CLOSED` dengan alasan penutupan. |
| `human_review_status` | `PENDING` untuk indikasi perilaku, `NOT_REQUIRED` untuk kunjungan. |

Pada pengamatan keluar, `ZONE_EXIT` menutup UUID `ZONE_ENTRY` yang sama. Kehilangan ID, pergantian sesi, atau akhir video menutup kunjungan sebagai `ZONE_ENTRY` berstatus `CLOSED` tanpa mengarang pergerakan keluar. Bila stream berhenti mendadak, baris penutupan dapat hilang. Kedaluwarsa diperiksa saat frame berikut diterima. Satu sinyal aktif dipertahankan per jenis dan inkarnasi ID. Setelah sinyal berhenti, `--cooldown` menunda pembukaan ulang jenis yang sama. Kunjungan zona dan jenis sinyal lain tetap diproses. Ambang kedaluwarsa mengikuti `expiry_s` analisis perilaku.

## Verifikasi manusia

Operator dapat mengaitkan keputusan manual dengan UUID setelah memeriksa konteks secara independen. Perintah berikut meminta ID dari berkas kejadian dan menyimpan keputusan terpisah. Pilih `CONFIRMED`, `DISMISSED`, atau `INCONCLUSIVE` sesuai hasil verifikasi. Contoh memakai keputusan belum pasti.

```powershell
$id = Read-Host 'UUID kejadian yang ditinjau'
.\.venv-ai\Scripts\python.exe -m kresna.events .\sesi01.jsonl $id INCONCLUSIVE --output .\review01.jsonl
```

Gabungkan keputusan dengan catatan asli berdasarkan `event_id`. Gunakan `reviewed_at` UTC untuk mengurutkan revisi. CLI tidak mengubah log pengamatan, tidak melakukan diagnosis, dan tidak menghubungi layanan darurat.
