# KRESNA v0.2 | Metode analisis perilaku

Tujuan modul `kresna/behavior.py` adalah memilih potongan waktu yang perlu dilihat operator. Skor indikasi adalah bobot aturan yang belum dikalibrasi. Satu orang yang sudah berbaring sejak awal observasi tidak memicu sinyal jatuh.

## Geometri citra

Masukan per orang berupa ID ByteTrack, kotak piksel dan 17 triplet COCO (x, y, confidence) dari satu hasil pose. Sumbu y bertambah ke bawah. Titik dengan koordinat nonfinite atau confidence di luar [min_conf, 1] diabaikan. Gunakan sisi tubuh yang memiliki bahu dan pinggul berpasangan. Rata-ratakan bahu menjadi S dan pinggul menjadi H. Satu sisi cukup bila sisi lain tertutup.

- Panjang torso L = ‖S − H‖. Jika L < 4 piksel, orientasi tidak dipakai.
- Kemiringan θ = atan2(|Sx − Hx|, |Sy − Hy|) dalam derajat. Garis vertikal menghasilkan 0°, horizontal 90°.
- Rasio kotak r = lebar / tinggi. Untuk tiap kaki dengan pinggul Hᵢ, lutut K dan pergelangan A, hitung u = (Ky − Hᵢy)/L dan v = (Ay − Hᵢy)/L.
- Sudut lutut α = arccos((a² + b² − c²) / (2ab)), dengan a = ‖Hᵢ − K‖, b = ‖K − A‖, c = ‖Hᵢ − A‖. Abaikan kaki jika a atau b < 2 piksel. Gunakan rerata α, u, v pada kaki valid.
- Reliabilitas q = jumlah confidence valid bahu, pinggul, lutut dan pergelangan kaki dibagi delapan. Titik hilang menyumbang nol.

Aturan dievaluasi dari atas ke bawah. Dibutuhkan minimal satu kaki valid dari sisi tubuh yang memiliki bahu dan pinggul.

| Postur | Kondisi |
|---|---|
| LYING_DOWN | θ ≥ 65°, r ≥ 1,18 dan nilai absolut v < 0,85 |
| BENDING | θ ≥ 40°, v > 0,85 dan α ≥ 125° |
| STANDING | Tegak, α ≥ 150°, v ≥ 1,05 dan u > 0,32 |
| CROUCHING | Tegak, α < 100° dan 0 < v < 0,68 |
| SITTING | Tegak, 65° ≤ α < 145°, nilai absolut u < 0,43 dan v ≥ 0,68 |
| UNKNOWN | Bukti kurang atau kombinasi di luar aturan |

Tegak mensyaratkan bahu di atas pinggul, θ < 40° dan r < 1,15. Konstanta geometri di atas merupakan hipotesis awal yang perlu diuji lintas sudut kamera.

## Waktu dan gerakan

Riwayat tiap ID menyimpan waktu, pusat kotak, titik valid, postur serta fitur geometri dan gerak. Maksimum 1.024 sampel per ID. Perubahan sesi atau waktu yang tidak bertambah mereset semua lintasan. Hilangnya ID selama expiry_s atau loncatan pusat melebihi empat panjang torso sebelumnya menghasilkan generasi baru. Jeda lebih panjang dari gap_s menghapus riwayat gerak walaupun generasi masih sama. Frame kosong tidak menambah bukti.

Untuk menekan jitter, gunakan referensi sekitar 0,18 detik sebelumnya atau observasi valid paling awal dalam rentang pendek tersebut. Ambil perpindahan terbesar antara perpindahan pinggul dan rerata jarak titik yang sama di kedua sampel. Bagi dengan panjang torso referensi dan selisih waktu untuk memperoleh laju relatif R. Smoothing eksponensial menggunakan β = 1 − exp(−Δt/0,12), speed = speed_lama + β(R − speed_lama). Percepatan = perubahan speed / Δt. Δt adalah selisih dua sampel berurutan. Satuan laju adalah panjang torso citra per detik. Tidak ada kalibrasi jarak fisik.

## Mesin keadaan

```mermaid
flowchart TD
    A[Observasi ID] --> B{Postur valid?}
    B -->|Tidak| U[UNKNOWN dan batalkan pemantauan jatuh]
    B -->|Ya| C{Sedang memantau jatuh?}
    C -->|Tidak| D{Ada transisi cepat dan horizontal?}
    D -->|Ya| E[POSSIBLE_FALL]
    D -->|Sebagian| F[UNSTABLE]
    D -->|Tidak| G[NORMAL]
    C -->|Ya| H{Masih horizontal?}
    H -->|Tidak| I[RECOVERED]
    H -->|Ya| J{Sudah melewati monitor_s?}
    J -->|Tidak| E
    J -->|Ya| K{Diam selama alert_s?}
    K -->|Tidak| L[POST_FALL_MONITORING]
    K -->|Ya| M[ALERT_CANDIDATE]
```

```text
Untuk setiap ID dengan waktu t dan referensi STANDING dalam fall_s sejak UNKNOWN terakhir
    hitung d = (Hy sekarang − Hy referensi) / L referensi
    hitung rotasi = θ sekarang − θ referensi
    lewati pasangan jika salah satu q < 0,42
    jika d ≥ drop, rotasi ≥ tilt, r ≥ 1,4 × r referensi dan LYING_DOWN
        mulai pemantauan, nolkan durasi diam, tunggu sampel berikutnya
    jika d ≥ 0,6 × drop dan rotasi ≥ 0,55 × tilt
        tandai UNSTABLE tanpa mengirim sinyal
Selama pemantauan
    tambahkan Δt pada durasi diam bila speed ≤ still_speed, jika tidak nolkan
    setelah monitor_s keluarkan sinyal POSSIBLE_FALL selama tetap berbaring
    bila durasi diam mencapai still_s tambahkan PROLONGED_IMMOBILITY
```

RECOVERED menandai perubahan dari horizontal ke postur valid lain selama satu observasi. Istilah tersebut tidak menyatakan kondisi kesehatan. Indikasi UNSTABLE berbobot 0,30, POSSIBLE_FALL awal 0,55, pemantauan 0,70, ALERT_CANDIDATE 0,90 dan imobilitas 0,95. Indikasi tertinggi menjadi skor tampilan. Alarm berulang ditangani modul event.

## Gestur

Untuk setiap lengan, pergelangan harus lebih tinggi dari bahu minimal 0,2 L, lebih tinggi dari siku dan siku tidak lebih rendah dari bahu sebesar 0,15 L atau lebih. Hitung lintasan horizontal (x pergelangan − x bahu)/L selama lengan terus terangkat. Ekstrem diperbarui sampai perpindahan berlawanan mencapai wave_span. Gerak pertama menetapkan arah. Dua pembalikan menunjukkan WAVING. Sinyal POSSIBLE_DISTRESS_GESTURE berbobot 0,75 memerlukan sos_turns pembalikan pada lengan yang sama, durasi dari awal segmen sampai pembalikan terakhir minimal sos_s, dan pembalikan terakhir dalam gap_s. Gerak biasa, satu atau dua lengan terangkat saja tidak memicu sinyal. Pola SOS ini adalah definisi eksperimen gerak berulang, tanpa pengenalan jari atau makna isyarat formal.

## Konfigurasi

Salin dan ubah `thresholds.example.json`, kemudian gunakan `--thresholds` saat menjalankan mode behavior. Semua nilai positif. Nilai yang dihilangkan memakai bawaan.

| Kunci | Bawaan | Arti |
|---|---:|---|
| min_conf | 0.5 | Ambang confidence tiap titik, maksimum 1 |
| window_s | 6 | Riwayat dalam detik, minimal sepanjang fall_s dan wave_s |
| expiry_s | 2 | Kedaluwarsa ID |
| gap_s | 0.6 | Batas jeda antarsampel, maksimal expiry_s |
| fall_s | 1 | Rentang transisi dari berdiri |
| drop | 0.52 | Minimum penurunan pinggul dalam satuan L |
| tilt | 50 | Minimum perubahan orientasi dalam derajat |
| monitor_s | 0.45 | Durasi horizontal sebelum sinyal |
| alert_s | 2 | Durasi diam untuk kandidat prioritas tinggi |
| still_s | 5 | Durasi diam untuk sinyal imobilitas setelah jatuh |
| still_speed | 0.2 | Batas laju relatif untuk diam |
| wave_span | 0.42 | Amplitudo minimum dalam satuan L |
| wave_s | 3 | Jendela gestur |
| sos_turns | 5 | Pembalikan arah, bilangan bulat minimal 3 |
| sos_s | 1 | Durasi gestur minimum, maksimal wave_s |

## Batas interpretasi

Kamera dari atas, arah jatuh mendekati kamera, pemotongan kaki, postur frontal saat duduk, bayangan, pergantian ID dan jitter dapat menghilangkan atau mengubah bukti. Berbaring sengaja dengan cepat, olahraga lantai dan lambaian saat menyapa dapat memenuhi aturan. Orang yang jatuh dari kursi dapat terlewat karena referensi berdiri wajib. Jeda pendek di antara dua observasi valid dapat ikut dihitung sebagai diam. Uji di lokasi dan verifikasi manusia diperlukan. Pertimbangkan MediaPipe Hands hanya setelah mengukur resolusi tangan dan biaya latensi pada data berizin.
