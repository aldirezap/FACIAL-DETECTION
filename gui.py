"""GUI deteksi wajah: ukuran wajah/mata/alis, umur dan gender. Jalankan: python gui.py"""
import base64
import os
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2

from deteksi_wajah import BASE, Analyzer, collect_images, combine, draw, read_image, run_images

CAM_FRAMES = 15  # jumlah frame berwajah yang digabung sebelum hasil kamera dikunci


class App:
    def __init__(self, root):
        self.root = root
        root.title("Deteksi Wajah - Ukuran, Umur & Gender")
        root.geometry("1200x700")
        if os.name == "nt":
            root.state("zoomed")  # layar penuh, aman untuk semua resolusi & scaling Windows
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.an = Analyzer()
        self.files, self.cap, self.photo, self.current = [], None, None, None

        top = ttk.Frame(root, padding=6)
        top.pack(fill="x")
        ttk.Button(top, text="Buka Gambar...", command=self.open_files).pack(side="left", padx=2)
        ttk.Button(top, text="Buka Folder...", command=self.open_folder).pack(side="left", padx=2)
        self.cam_btn = ttk.Button(top, text="Mulai Kamera", command=self.toggle_cam)
        self.cam_btn.pack(side="left", padx=2)
        ttk.Button(top, text="Simpan Semua (gambar + CSV)", command=self.save_all).pack(side="left", padx=2)
        ttk.Label(top, text="   Jarak pupil (mm):").pack(side="left")
        self.ipd = tk.StringVar(value="63")
        ttk.Spinbox(top, from_=40, to=80, increment=0.5, textvariable=self.ipd, width=6).pack(side="left")
        self.ipd.trace_add("write", lambda *_: self.current and self.show_file(self.current))
        self.status = ttk.Label(top, text="Buka gambar atau folder untuk mulai.", foreground="#555")
        self.status.pack(side="left", padx=12)

        body = ttk.Frame(root, padding=(6, 0, 6, 6))
        body.pack(fill="both", expand=True)
        left = ttk.Frame(body)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Daftar gambar").pack(anchor="w")
        self.listbox = tk.Listbox(left, width=28, exportselection=False)
        self.listbox.pack(fill="y", expand=True)
        self.listbox.bind("<<ListboxSelect>>", self.on_select)

        right = ttk.Frame(body)  # dipasang sebelum gambar supaya tabel tidak pernah terpotong
        right.pack(side="right", fill="y")

        self.view = ttk.Label(body, anchor="center", background="#222")
        self.view.pack(side="left", fill="both", expand=True, padx=6)
        ttk.Label(right, text="Hasil per wajah").pack(anchor="w")
        note = ttk.Label(right, text="mm = perkiraan, diskalakan dari jarak pupil.", foreground="#777")
        note.pack(side="bottom", anchor="w")
        sb = ttk.Scrollbar(right, orient="vertical")
        sb.pack(side="right", fill="y")
        self.tree = ttk.Treeview(right, columns=("px", "mm"), height=30, yscrollcommand=sb.set)
        sb.config(command=self.tree.yview)
        self.tree.heading("#0", text="Bagian")
        self.tree.heading("px", text="Piksel")
        self.tree.heading("mm", text="Estimasi")
        self.tree.column("#0", width=220)
        self.tree.column("px", width=70, anchor="e")
        self.tree.column("mm", width=80, anchor="e")
        self.tree.pack(side="left", fill="y", expand=True)

    def ipd_mm(self):
        try:
            v = float(self.ipd.get())
            return v if 40 <= v <= 80 else 63.0
        except ValueError:
            return 63.0

    # ---------- gambar ----------
    def set_files(self, files):
        self.stop_cam()
        self.files = files
        self.listbox.delete(0, "end")
        for f in files:
            self.listbox.insert("end", f.name)
        self.status.config(text=f"{len(files)} gambar dimuat.")
        if files:
            self.listbox.selection_set(0)
            self.show_file(files[0])

    def open_files(self):
        paths = filedialog.askopenfilenames(title="Pilih gambar", initialdir=BASE / "gambar",
                                            filetypes=[("Gambar", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if paths:
            self.set_files([Path(p) for p in paths])

    def open_folder(self):
        d = filedialog.askdirectory(title="Pilih folder gambar", initialdir=BASE / "gambar")
        if d:
            files = collect_images([d])
            if not files:
                messagebox.showinfo("Kosong", "Tidak ada gambar di folder itu.")
            self.set_files(files)

    def on_select(self, _):
        sel = self.listbox.curselection()
        if sel:
            self.stop_cam()
            self.show_file(self.files[sel[0]])

    def show_file(self, path):
        self.current = path
        img = read_image(path)
        if img is None:
            self.status.config(text=f"{path.name}: gagal dibaca.")
            return
        results = self.an.analyze(img, self.ipd_mm())
        self.show(img, results)
        self.status.config(text=f"{path.name}: {len(results)} wajah terdeteksi.")

    # ---------- tampilan ----------
    def show(self, img, results, table=True):
        draw(img, results)
        h, w = img.shape[:2]
        vw, vh = max(self.view.winfo_width(), 200), max(self.view.winfo_height(), 200)
        s = min(vw / w, vh / h, 1.0)
        if s < 1:
            img = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
        self.photo = tk.PhotoImage(data=base64.b64encode(cv2.imencode(".png", img)[1]))  # tanpa Pillow
        self.view.config(image=self.photo)
        if not table:
            return

        self.tree.delete(*self.tree.get_children())
        for n, r in enumerate(results, 1):
            node = self.tree.insert("", "end", text=f"Wajah #{n}: {r['gender']}, ~{r['umur']} th", open=True)
            for name, px, mm in r["ukuran"]:
                self.tree.insert(node, "end", text=name, values=(f"{px:.0f}", f"{mm:.1f} mm"))

    # ---------- kamera ----------
    def toggle_cam(self):
        if self.cap:
            self.stop_cam()
            return
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            self.cap = None
            messagebox.showerror("Kamera", "Kamera tidak bisa dibuka.")
            return
        self.current, self.samples, self.locked, self.missing = None, [], None, 0
        self.listbox.selection_clear(0, "end")
        self.tree.delete(*self.tree.get_children())
        self.cam_btn.config(text="Stop Kamera")
        self.status.config(text="Kamera aktif. Hadapkan wajah ke kamera...")
        self.cam_tick()

    def cam_tick(self):
        if not self.cap:
            return
        ok, frame = self.cap.read()
        if ok:
            results = self.an.analyze(frame, self.ipd_mm())
            if results:
                self.missing = 0
                # shortcut: hanya wajah terbesar yang dikunci; untuk banyak orang sekaligus pakai mode gambar
                big = max(results, key=lambda r: r["box"][2] * r["box"][3])
                if self.locked:  # kotak & titik tetap ikut wajah, label & tabel tetap hasil terkunci
                    results = [{**big, "umur": self.locked["umur"], "gender": self.locked["gender"]}]
                else:
                    self.samples.append(big)
                    results = [big]
                    if len(self.samples) >= CAM_FRAMES:
                        self.locked = combine(self.samples)
                        results = [self.locked]
                        self.show(frame.copy(), results)  # isi tabel sekali saja
                        self.status.config(text="Hasil terkunci. Keluar dari kamera untuk mengukur orang berikutnya.")
                    else:
                        self.status.config(text=f"Mendeteksi wajah... {len(self.samples)}/{CAM_FRAMES}")
            else:
                self.missing += 1
                if self.missing == CAM_FRAMES and (self.locked or self.samples):  # wajah hilang ~1 detik: siap orang baru
                    self.samples, self.locked = [], None
                    self.tree.delete(*self.tree.get_children())
                    self.status.config(text="Kamera aktif. Hadapkan wajah ke kamera...")
            self.show(frame, results, table=False)
        self.root.after(30, self.cam_tick)

    def stop_cam(self):
        if self.cap:
            self.cap.release()
            self.cap = None
            self.cam_btn.config(text="Mulai Kamera")
            self.status.config(text="Kamera berhenti.")

    # ---------- simpan ----------
    def save_all(self):
        if not self.files:
            messagebox.showinfo("Simpan", "Belum ada gambar yang dibuka.")
            return
        out = BASE / "hasil"
        self.status.config(text="Menyimpan...")
        self.root.update_idletasks()
        run_images(self.files, self.ipd_mm(), out, self.an)
        self.status.config(text=f"Tersimpan di {out}")
        if messagebox.askyesno("Selesai", f"Gambar beranotasi & hasil.csv tersimpan di:\n{out}\n\nBuka foldernya?") and hasattr(os, "startfile"):
            os.startfile(out)

    def close(self):
        self.stop_cam()
        self.root.destroy()


if __name__ == "__main__":
    if sys.stdout is None:  # exe tanpa konsol: print() di run_images jangan sampai error
        sys.stdout = sys.stderr = open(os.devnull, "w")
    root = tk.Tk()
    App(root)
    root.mainloop()
