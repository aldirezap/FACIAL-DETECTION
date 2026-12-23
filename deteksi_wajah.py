"""Deteksi wajah, ukuran bagian wajah (mata, alis, hidung, mulut) serta estimasi umur & gender dengan OpenCV.

Contoh:
    python deteksi_wajah.py gambar/                 # semua gambar di folder
    python deteksi_wajah.py a.jpg b.jpg c.png       # beberapa file
    python deteksi_wajah.py --kamera                # webcam (tekan q untuk keluar)
Hasil gambar beranotasi + hasil.csv disimpan ke folder hasil/.
"""
import argparse
import csv
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

FROZEN = getattr(sys, "frozen", False)  # berjalan sebagai .exe (PyInstaller)
BASE = Path(sys.executable).parent if FROZEN else Path(__file__).parent  # hasil/ & gambar/ di samping exe
MODEL_DIR = Path(sys._MEIPASS) / "models" if FROZEN else BASE / "models"  # model dibundel di dalam exe
MODELS = {
    "face_detection_yunet_2023mar.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "lbfmodel.yaml": "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml",
    # model umur InsightFace (buffalo_l): output angka umur langsung, jauh lebih akurat dari model Caffe lama
    "genderage.onnx": "https://huggingface.co/public-data/insightface/resolve/main/models/buffalo_l/genderage.onnx",
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def download_models():
    MODEL_DIR.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        path = MODEL_DIR / name
        if not path.exists():
            print(f"Mengunduh {name} ...")
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)  # hanya file lengkap yang dipakai


def _dist(a, b):
    return float(np.linalg.norm(np.subtract(a, b)))


def _path_len(pts):
    return float(sum(_dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1)))


def measure(p, ipd_mm=63.0):
    """p: 68 titik landmark (skema iBUG). Kembalikan list (nama, piksel, mm)."""
    p = np.asarray(p, dtype=float)
    eye_r, eye_l = p[36:42].mean(0), p[42:48].mean(0)
    k = ipd_mm / _dist(eye_r, eye_l)  # mm per piksel, diskalakan dari jarak pupil

    def eye_h(a, b, c, d):
        return (_dist(p[a], p[b]) + _dist(p[c], p[d])) / 2

    rows = [
        ("Lebar wajah (rahang)", _dist(p[0], p[16])),
        ("Tinggi wajah (alis-dagu)", _dist((p[19] + p[24]) / 2, p[8])),
        ("Jarak antar pupil", _dist(eye_r, eye_l)),
        ("Lebar mata kanan", _dist(p[36], p[39])),
        ("Tinggi mata kanan", eye_h(37, 41, 38, 40)),
        ("Lebar mata kiri", _dist(p[42], p[45])),
        ("Tinggi mata kiri", eye_h(43, 47, 44, 46)),
        ("Panjang alis kanan", _path_len(p[17:22])),
        ("Panjang alis kiri", _path_len(p[22:27])),
        ("Jarak antar alis", _dist(p[21], p[22])),
        ("Panjang hidung", _dist(p[27], p[33])),
        ("Lebar hidung", _dist(p[31], p[35])),
        ("Lebar mulut", _dist(p[48], p[54])),
        ("Tebal bibir", _dist(p[51], p[57])),
    ]
    return [(n, px, px * k) for n, px in rows]


def combine(samples):
    """Gabungkan hasil satu wajah dari beberapa frame jadi satu hasil stabil (median, gender suara terbanyak)."""
    last = samples[-1]
    med = lambda vals: float(np.median(vals))
    males = sum(s["gender"] == "Laki-laki" for s in samples)
    return {
        **last,
        "umur": round(med([s["umur"] for s in samples])),
        "gender": "Laki-laki" if 2 * males > len(samples) else "Perempuan",
        "ukuran": [(n, med([s["ukuran"][i][1] for s in samples]), med([s["ukuran"][i][2] for s in samples]))
                   for i, (n, _, _) in enumerate(last["ukuran"])],
    }


class Analyzer:
    def __init__(self):
        download_models()
        self.detector = cv2.FaceDetectorYN.create(str(MODEL_DIR / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.8)
        self.facemark = cv2.face.createFacemarkLBF()
        self.facemark.loadModel(str(MODEL_DIR / "lbfmodel.yaml"))
        self.age_net = cv2.dnn.readNetFromONNX(str(MODEL_DIR / "genderage.onnx"))

    def analyze(self, img, ipd_mm=63.0):
        h, w = img.shape[:2]
        self.detector.setInputSize((w, h))
        _, faces = self.detector.detect(img)
        if faces is None:
            return []
        results = []
        for f in faces:
            x, y, bw, bh = np.clip(f[:4], 0, None).astype(np.int32)
            # LBF gagal pada wajah miring: luruskan dulu dengan titik mata dari YuNet, lalu putar balik titiknya
            angle = np.degrees(np.arctan2(f[7] - f[5], f[6] - f[4]))
            M = cv2.getRotationMatrix2D((float(x + bw / 2), float(y + bh / 2)), angle, 1.0)
            rot = cv2.warpAffine(img, M, (w, h))
            # LBF dilatih dengan kotak gaya Haar (lebih besar & sedikit lebih rendah dari kotak YuNet)
            side = 1.15 * max(bw, bh)
            box = [x + bw / 2 - side / 2, y + bh * 0.55 - side / 2, side, side]
            ok, lms = self.facemark.fit(rot, np.array([box], np.int32))
            if not ok:
                continue
            lm = cv2.transform(lms[0], cv2.invertAffineTransform(M))
            # pra-proses ala InsightFace: wajah tegak, 1.5x kotak, 96x96 RGB, tanpa normalisasi (sudah di dalam model)
            cx, cy, s = x + bw / 2, y + bh / 2, 96 / (1.5 * max(bw, bh))
            A = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, s)
            A[:, 2] += (48 - cx, 48 - cy)
            self.age_net.setInput(cv2.dnn.blobFromImage(cv2.warpAffine(img, A, (96, 96)), 1.0, (96, 96), swapRB=True))
            out = self.age_net.forward()[0]  # [skor perempuan, skor laki-laki, umur/100]
            age = float(out[2]) * 100
            results.append({
                "box": (int(x), int(y), int(bw), int(bh)),
                "points": lm[0],
                "umur": round(age),
                "gender": "Laki-laki" if out[1] > out[0] else "Perempuan",
                "ukuran": measure(lm[0], ipd_mm),
            })
        return results


def draw(img, results):
    for n, r in enumerate(results, 1):
        x, y, w, h = r["box"]
        cv2.rectangle(img, (x, y), (x + w, y + h), (255, 128, 0), 2)
        for px, py in r["points"]:
            cv2.circle(img, (int(px), int(py)), 2, (0, 255, 0), -1)
        label = f"#{n} {r['gender']}, {r['umur']} th"
        cv2.putText(img, label, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(img, label, (x, max(15, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    return img


def collect_images(args):
    files = []
    for a in args:
        p = Path(a)
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT)
        elif p.is_file():
            files.append(p)
        else:
            print(f"Lewati (tidak ditemukan): {a}")
    return files


def read_image(path):
    # imdecode agar path dengan karakter non-ASCII tetap terbaca di Windows
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def run_images(paths, ipd_mm, out_dir, an=None):
    an = an or Analyzer()
    out_dir.mkdir(exist_ok=True)
    names = [n for n, _, _ in measure(np.arange(136).reshape(68, 2))]  # titik dummy, hanya untuk nama kolom
    with open(out_dir / "hasil.csv", "w", newline="", encoding="utf-8") as fcsv:
        wr = csv.writer(fcsv)
        wr.writerow(["file", "wajah", "gender", "umur"] + [f"{n} (mm)" for n in names])
        for path in paths:
            img = read_image(path)
            if img is None:
                print(f"\n{path.name}: bukan gambar / gagal dibaca")
                continue
            results = an.analyze(img, ipd_mm)
            print(f"\n=== {path.name}: {len(results)} wajah ===")
            for n, r in enumerate(results, 1):
                print(f"  Wajah #{n}  {r['gender']}, umur ~{r['umur']} th")
                for name, px, mm in r["ukuran"]:
                    print(f"    {name:<26}{px:7.0f} px {mm:8.1f} mm")
                wr.writerow([path.name, n, r["gender"], r["umur"]] + [f"{mm:.1f}" for _, _, mm in r["ukuran"]])
            cv2.imencode(".jpg", draw(img, results))[1].tofile(str(out_dir / f"{path.stem}_hasil.jpg"))
    print(f"\nSelesai. Gambar beranotasi & hasil.csv ada di: {out_dir}")


def run_camera(ipd_mm):
    an = Analyzer()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        sys.exit("Kamera tidak bisa dibuka.")
    print("Tekan q untuk keluar.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = an.analyze(frame, ipd_mm)
        draw(frame, results)
        if results:  # tampilkan ukuran wajah pertama di pojok
            for i, (name, _, mm) in enumerate(results[0]["ukuran"]):
                cv2.putText(frame, f"{name}: {mm:.1f} mm", (10, 20 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.imshow("Deteksi Wajah (q = keluar)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Deteksi wajah, ukuran mata/alis/dll, umur dan gender (OpenCV).")
    ap.add_argument("gambar", nargs="*", default=[str(BASE / "gambar")], help="file gambar dan/atau folder (default: folder gambar/)")
    ap.add_argument("--kamera", action="store_true", help="pakai webcam")
    ap.add_argument("--ipd", type=float, default=63.0, help="jarak pupil asli dalam mm untuk skala (default 63)")
    ap.add_argument("--out", default=str(BASE / "hasil"), help="folder output (default: hasil/)")
    a = ap.parse_args()
    if a.kamera:
        run_camera(a.ipd)
    else:
        files = collect_images(a.gambar)
        if not files:
            sys.exit("Tidak ada gambar yang ditemukan.")
        run_images(files, a.ipd, Path(a.out))
