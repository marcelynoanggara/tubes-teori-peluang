# -*- coding: utf-8 -*-
import csv
import math
import os
import statistics

# ---------------------------------------------------------------------------
# 1. BACA DATA
# ---------------------------------------------------------------------------
FOLDER = os.path.dirname(os.path.abspath(__file__))
# File data yang dicari, urut prioritas: CSV Kama yang sudah disiapkan,
# lalu file mentah UCI (seeds_dataset.txt) bila CSV tidak ada.
NAMA_FILE_DATA = ["Data-Biji-Gandum-Kama-70.csv", "seeds_dataset.txt"]

FITUR = ["luas", "keliling", "kekompakan", "panjang", "lebar",
         "asimetri", "alur"]
SATUAN = {"luas": "mm^2", "keliling": "mm", "kekompakan": "-",
          "panjang": "mm", "lebar": "mm", "asimetri": "-",
          "alur": "mm"}


def cari_file_data():
    """Kembalikan path file data pertama yang ditemukan di folder program."""
    for nama in NAMA_FILE_DATA:
        jalur = os.path.join(FOLDER, nama)
        if os.path.exists(jalur):
            return jalur
    raise FileNotFoundError(
        "File data tidak ditemukan di folder program. "
        "Letakkan Data-Biji-Gandum-Kama-70.csv atau seeds_dataset.txt "
        "di folder yang sama dengan program ini.")


def baca_data():
    """Baca file data, kembalikan dict fitur -> list nilai.

    Menerima tiga bentuk file:
    1. CSV dengan judul kolom (luas,keliling,...), pemisah koma atau titik koma.
    2. File mentah UCI seeds_dataset.txt: tanpa judul, angka dipisah
       spasi/tab, kolom ke-8 adalah kode varietas (1=Kama, 2=Rosa,
       3=Canadian); hanya baris Kama (kode 1) yang dipakai.
    3. Keduanya, dengan atau tanpa BOM di awal file.
    """
    jalur = cari_file_data()
    data = {f: [] for f in FITUR}
    with open(jalur, newline="", encoding="utf-8-sig") as f:
        isi = f.read()
    baris_teks = [b for b in isi.splitlines() if b.strip()]
    if not baris_teks:
        raise ValueError("File data kosong: " + jalur)
    kepala = baris_teks[0].strip()
    if "luas" in kepala:
        pemisah = ";" if (";" in kepala and "," not in kepala) else ","
        for baris in csv.DictReader(baris_teks, delimiter=pemisah):
            baris = {str(k).strip(): v for k, v in baris.items()
                     if k is not None}
            for fitur in FITUR:
                data[fitur].append(float(baris[fitur]))
    else:
        for teks in baris_teks:
            bagian = teks.replace(";", " ").split()
            if len(bagian) < 8:
                continue
            try:
                angka = [float(v) for v in bagian[:8]]
            except ValueError:
                continue
            if int(angka[7]) != 1:
                continue
            for fitur, nilai in zip(FITUR, angka[:7]):
                data[fitur].append(nilai)
    if not data["luas"]:
        raise ValueError(
            "Tidak ada baris Kama yang terbaca dari " + jalur + ". "
            "Periksa isi file datanya.")
    return data


# ---------------------------------------------------------------------------
# 2. FUNGSI DISTRIBUSI NORMAL
# ---------------------------------------------------------------------------
def pdf_normal(x, mu, sd):
    return (1.0 / (sd * math.sqrt(2.0 * math.pi))) * math.exp(
        -0.5 * ((x - mu) / sd) ** 2)


def cdf_normal(x, mu, sd):
    return 0.5 * (1.0 + math.erf((x - mu) / (sd * math.sqrt(2.0))))


def uji_chi_square_normal(data, k=8):
    """Uji chi-square dengan kelas peluang sama (kuantil Normal).

    Mengembalikan (chi2, df, kelas) dengan kelas berisi
    (batas_bawah, batas_atas, teramati, harapan).
    """
    n = len(data)
    mu = statistics.mean(data)
    sd = statistics.stdev(data)
    dist = statistics.NormalDist(mu, sd)
    batas = [dist.inv_cdf(i / k) for i in range(1, k)]
    teramati = [0] * k
    for x in data:
        idx = sum(1 for t in batas if x > t)
        teramati[idx] += 1
    harapan = n / k
    chi2 = sum((o - harapan) ** 2 / harapan for o in teramati)
    df = k - 1 - 2  # 2 parameter diestimasi: mean dan simpangan baku
    kelas = []
    bawah = float("-inf")
    for i in range(k):
        atas = batas[i] if i < k - 1 else float("inf")
        kelas.append((bawah, atas, teramati[i], harapan))
        bawah = atas
    return chi2, df, kelas


# ---------------------------------------------------------------------------
# 3. PROGRAM UTAMA
# ---------------------------------------------------------------------------
def main():
    data = baca_data()
    x = data["luas"]  # variabel utama: luas biji (mm^2)
    n = len(x)
    mu = statistics.mean(x)
    sd = statistics.stdev(x)
    median = statistics.median(x)
    xmin = min(x)
    xmax = max(x)

    print("=" * 62)
    print("TUGAS BESAR TEORI PELUANG")
    print("Topik: Luas Biji Gandum Varietas Kama (Seeds Dataset, UCI 236)")
    print("Variabel acak X = luas biji gandum varietas Kama (mm^2)")
    print("Distribusi yang diuji: Normal")
    print("=" * 62)

    print("\n--- STATISTIK DESKRIPTIF ---")
    print("Jumlah observasi (n) : %d" % n)
    print("Rata-rata (mean)     : %.2f mm^2" % mu)
    print("Median               : %.2f mm^2" % median)
    print("Simpangan baku (sd)  : %.2f mm^2" % sd)
    print("Nilai minimum        : %.2f mm^2" % xmin)
    print("Nilai maksimum       : %.2f mm^2" % xmax)

    print("\n--- NILAI HARAPAN DAN VARIANS (DISTRIBUSI NORMAL) ---")
    print("E[X]  = mu          = %.2f mm^2" % mu)
    print("Var(X) = sd^2       = %.2f (mm^2)^2" % (sd ** 2))

    print("\n--- TABEL PDF DAN CDF NORMAL ---")
    print("   x (mm^2)      f(x)        F(x)")
    for z in (-2, -1, 0, 1, 2):
        titik = mu + z * sd
        print("  %10.2f  %10.4f  %10.4f" % (
            titik, pdf_normal(titik, mu, sd), cdf_normal(titik, mu, sd)))

    print("\n--- UJI CHI-SQUARE (KELAS PELUANG SAMA, k = 8) ---")
    chi2, df, kelas = uji_chi_square_normal(x, k=8)
    print("  Kelas (mm^2)              Teramati   Harapan")
    for bawah, atas, o, e in kelas:
        b = "  -inf" if bawah == float("-inf") else "%6.2f" % bawah
        a = "   inf" if atas == float("inf") else "%6.2f" % atas
        print("  %s s.d. %s      %5d   %8.2f" % (b, a, o, e))
    print("\nchi-square hitung = %.2f" % chi2)
    print("derajat bebas (df) = %d" % df)
    print("nilai kritis 5%%    = 11,07" % ())
    if chi2 < 11.07:
        print("KESIMPULAN: chi2 (%.2f) < 11,07 -> data COCOK dengan "
              "distribusi Normal." % chi2)
    else:
        print("KESIMPULAN: chi2 (%.2f) >= 11,07 -> data DITOLAK dari "
              "distribusi Normal." % chi2)

    print("\n--- UJI KETAHANAN: KETUJUH FITUR BIJI GANDUM KAMA ---")
    print("(Semua fitur diuji Normal, k = 8, kritis 5% = 11,07)")
    for fitur in FITUR:
        c2, d, _ = uji_chi_square_normal(data[fitur], k=8)
        status = "COCOK" if c2 < 11.07 else "DITOLAK"
        print("  %-10s (%s): chi2 = %5.2f -> %s" % (
            fitur, SATUAN[fitur], c2, status))

    print("\n--- GRAFIK ---")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure()
        plt.hist(x, bins=10, density=True, edgecolor="black")
        xs = [xmin + (xmax - xmin) * i / 200.0 for i in range(201)]
        ys = [pdf_normal(v, mu, sd) for v in xs]
        plt.plot(xs, ys)
        plt.xlabel("Luas biji (mm^2)")
        plt.ylabel("Densitas")
        plt.title("Histogram Luas Biji Gandum Kama dan Kurva Normal")
        plt.savefig(os.path.join(FOLDER, "grafik-luas-gandum-kama.png"),
                    dpi=150)
        print("Grafik tersimpan: grafik-luas-gandum-kama.png")
    except ImportError:
        print("matplotlib tidak terpasang, grafik tidak dibuat.")
        print("Hasil uji di atas tetap lengkap tanpa grafik.")

    print("\nSelesai.")


if __name__ == "__main__":
    main()
