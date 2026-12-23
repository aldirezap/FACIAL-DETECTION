# Facial Detection: Ukuran Wajah, Umur & Gender

Aplikasi desktop berbasis **Python + OpenCV** yang mendeteksi wajah pada foto atau webcam, lalu:

- mengukur **bagian wajah**: lebar dan tinggi wajah, mata, alis, hidung, mulut, serta jarak antar pupil (dalam piksel dan perkiraan milimeter),
- memperkirakan **umur** dan **gender**,
- memproses **banyak gambar dan banyak wajah sekaligus**, lalu mengekspor hasilnya ke **CSV**.

Tersedia dalam tiga bentuk: **aplikasi GUI** (Tkinter), **command line**, dan **file `.exe`** yang bisa dijalankan di Windows tanpa instalasi Python.

---

## Fitur

| Fitur | Keterangan |
|---|---|
| Deteksi wajah | Banyak wajah per gambar, tahan terhadap wajah miring |
| 68 titik landmark | Rahang, alis, mata, hidung, dan mulut digambar langsung di atas foto |
| 14 ukuran wajah | Lebar/tinggi wajah, lebar & tinggi tiap mata, panjang tiap alis, jarak antar alis, panjang & lebar hidung, lebar mulut, tebal bibir, jarak pupil |
| Estimasi umur & gender | Angka umur langsung (bukan rentang) |
| Mode kamera | Hasil dikunci setelah ±1 detik (median dari 15 frame) supaya angkanya stabil. Kamera tetap menyala; hasil di-reset otomatis saat orang berikutnya datang |
| Batch processing | Satu folder berisi banyak foto diproses sekaligus |
| Ekspor | Gambar beranotasi dan `hasil.csv` (siap dibuka di Excel) |
| Kalibrasi skala | Isi jarak pupil asli (mm) agar konversi piksel → mm lebih akurat |

## Teknologi

- **Python 3**, **OpenCV 4 (contrib)**, **NumPy**, **Tkinter**
- **YuNet** (OpenCV Zoo): deteksi wajah + 5 titik kunci
- **Facemark LBF** (OpenCV contrib): 68 titik landmark wajah
- **InsightFace `genderage`** (ONNX, dijalankan lewat OpenCV DNN): umur & gender
- **PyInstaller**: membungkus aplikasi menjadi satu file `.exe`

## Cara Kerja

```
Gambar / frame kamera
   │
   ├─► YuNet ──────────► kotak wajah + posisi mata
   │
   ├─► Luruskan wajah (rotasi berdasarkan posisi mata)
   │
   ├─► Facemark LBF ───► 68 titik landmark ─► 14 ukuran (px → mm)
   │
   └─► InsightFace ────► umur & gender
```

**Konversi piksel ke milimeter.** Satu kamera tidak bisa mengukur jarak sebenarnya, jadi skalanya diambil dari jarak antar pupil. Nilai bawaannya adalah rata-rata orang dewasa, ±63 mm, dan bisa diganti dengan jarak pupil asli supaya hasilnya lebih tepat.

**Wajah miring.** Model landmark LBF tidak tahan rotasi, sehingga setiap wajah diluruskan dulu memakai posisi kedua mata. Setelah titik landmark ditemukan, titiknya diputar kembali ke posisi aslinya.

## Instalasi & Menjalankan

```bash
git clone https://github.com/aldirezap/FACIAL-DETECTION.git
cd FACIAL-DETECTION
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install -r requirements.txt
```

Model AI (±56 MB) diunduh otomatis ke folder `models/` saat program pertama kali dijalankan.

### GUI

```bash
python gui.py
```

- **Buka Gambar / Buka Folder**: pilih satu atau banyak foto, lalu klik nama file untuk melihat hasilnya
- **Mulai Kamera**: deteksi langsung dari webcam
- **Simpan Semua**: simpan gambar beranotasi dan `hasil.csv` ke folder `hasil/`

### Command line

```bash
python deteksi_wajah.py gambar/                # semua gambar di folder
python deteksi_wajah.py foto1.jpg foto2.png    # beberapa file
python deteksi_wajah.py --kamera               # webcam (tekan q untuk keluar)
python deteksi_wajah.py gambar/ --ipd 61       # kalibrasi dengan jarak pupil asli
```

### Membuat file .exe (Windows)

Jalankan program sekali dulu supaya model terunduh, lalu:

```bash
pip install pyinstaller
pyinstaller --noconfirm --onefile --windowed --name DeteksiWajah --add-data "models;models" gui.py
```

Hasilnya ada di `dist/DeteksiWajah.exe`. Model ikut dibundel di dalam exe, jadi aplikasinya bisa dipakai offline di komputer mana pun.

## Struktur Proyek

```
├── deteksi_wajah.py   # inti: deteksi, landmark, pengukuran, umur & gender, CLI
├── gui.py             # aplikasi desktop (Tkinter)
├── test_ukur.py       # tes perhitungan ukuran & penggabungan hasil kamera
├── index.html         # versi web sederhana (face-api.js, berjalan di browser)
└── requirements.txt
```

Menjalankan tes:

```bash
python test_ukur.py
```

## Keterbatasan

- Ukuran dalam mm adalah **perkiraan**: skalanya diambil dari jarak pupil, dan hasil paling akurat saat wajah menghadap lurus ke kamera.
- Estimasi umur biasanya meleset sekitar ±5–8 tahun, dan bisa lebih jauh pada foto yang buram atau wajah yang sangat miring.
- Gender hanya diprediksi sebagai dua kelas berdasarkan penampilan wajah.

## Kredit Model

| Model | Sumber | Lisensi |
|---|---|---|
| YuNet | [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | MIT |
| Facemark LBF (`lbfmodel.yaml`) | [kurnianggoro/GSOC2017](https://github.com/kurnianggoro/GSOC2017) | lihat repo sumber |
| genderage (buffalo_l) | [InsightFace](https://github.com/deepinsight/insightface) | model hanya untuk riset/non-komersial |

## Pembuat

**aldirezap** · [github.com/aldirezap](https://github.com/aldirezap)
