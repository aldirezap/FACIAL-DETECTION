import numpy as np

from deteksi_wajah import combine, measure

# Mata kanan di (0,0), mata kiri di (100,0), rahang 0..200 px, IPD 63 mm -> 1 px = 0.63 mm
p = np.zeros((68, 2))
p[42:48] = [100, 0]
p[16] = [200, 0]
r = {n: (px, mm) for n, px, mm in measure(p, 63)}
assert r["Jarak antar pupil"] == (100, 63)
assert abs(r["Lebar wajah (rahang)"][1] - 126) < 1e-9
# combine: median umur/ukuran, gender suara terbanyak, satu frame aneh tidak berpengaruh
fr = lambda umur, g, mm: {"umur": umur, "gender": g, "ukuran": [("Lebar mulut", mm, mm)], "box": (0, 0, 1, 1)}
c = combine([fr(30, "Laki-laki", 50), fr(31, "Laki-laki", 52), fr(80, "Perempuan", 99)])
assert (c["umur"], c["gender"], c["ukuran"][0][2]) == (31, "Laki-laki", 52), c
print("OK")
