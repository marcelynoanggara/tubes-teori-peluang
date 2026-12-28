# -*- coding: utf-8 -*-
"""
TUGAS BESAR TEORI PELUANG
Topik   : Luas Biji Gandum Varietas Kama
Sumber  : Seeds Dataset, UCI Machine Learning Repository (dataset 236)
          Charytanowicz dkk., 2010
          https://archive.ics.uci.edu/dataset/236/seeds

Variabel acak X = luas biji gandum varietas Kama (mm^2)
Distribusi yang diuji: Normal
Model tambahan: Binomial untuk kejadian biji besar (X > 15 mm^2),
uji Kolmogorov-Smirnov, dan aproksimasi Binomial ke Normal
Jumlah observasi: n = 70 (seluruh biji varietas Kama)

Cara menjalankan:
    python program-teori-peluang-gandum.py

File data (Data-Biji-Gandum-Kama-70.csv) harus berada di folder yang sama
dengan program ini. Bila file itu tidak ada, program memakai file mentah
UCI seeds_dataset.txt di folder yang sama (hanya baris Kama yang dipakai).
"""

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
    # Pemeriksaan kewarasan: luas biji gandum Kama yang wajar hanya
    # sekitar 11-17 mm^2. Bila nilainya ratusan atau ribuan, hampir pasti
    # titik desimal pada file hilang saat file dibuka lalu disimpan ulang
    # di Excel (contoh: 15.26 menjadi 1526, 13.5 menjadi 135).
    if min(data["luas"]) < 5 or max(data["luas"]) > 30:
        raise ValueError(
            "Nilai luas di luar rentang wajar (5-30 mm^2): " 
            "min %.2f, max %.2f. " 
            "Kemungkinan titik desimal pada file data hilang saat dibuka "
            "lalu disimpan ulang di Excel. Pakai file asli "
            "Data-Biji-Gandum-Kama-70.csv dari zip dan jangan dibuka lalu "
            "disimpan ulang di Excel." % (
                min(data["luas"]), max(data["luas"])))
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

    print("\n--- UJI KOLMOGOROV-SMIRNOV (NORMAL) ---")
    urut = sorted(x)
    d_ks = 0.0
    for i, v in enumerate(urut):
        f_emp = (i + 1) / n
        f_teo = cdf_normal(v, mu, sd)
        d_ks = max(d_ks, abs(f_emp - f_teo), abs(i / n - f_teo))
    d_kritis = 1.36 / math.sqrt(n)
    print("Statistik D = %.4f" % d_ks)
    print("Nilai kritis 5%% = %.4f" % d_kritis)
    if d_ks < d_kritis:
        print("KESIMPULAN: D (%.4f) < %.4f -> data COCOK dengan "
              "distribusi Normal." % (d_ks, d_kritis))
    else:
        print("KESIMPULAN: D (%.4f) >= %.4f -> data DITOLAK dari "
              "distribusi Normal." % (d_ks, d_kritis))

    print("\n--- UJI KETAHANAN: KETUJUH FITUR BIJI GANDUM KAMA ---")
    print("(Semua fitur diuji Normal, k = 8, kritis 5% = 11,07)")
    for fitur in FITUR:
        c2, d, _ = uji_chi_square_normal(data[fitur], k=8)
        status = "COCOK" if c2 < 11.07 else "DITOLAK"
        print("  %-10s (%s): chi2 = %5.2f -> %s" % (
            fitur, SATUAN[fitur], c2, status))

    print("\n--- MODEL BINOMIAL: BIJI BESAR (X > 15 mm^2) ---")
    p_emp = sum(1 for v in x if v > 15) / n
    p_teor = 1.0 - cdf_normal(15.0, mu, sd)
    print("Peluang empiris biji besar : %.4f (%d dari %d biji)" % (
        p_emp, sum(1 for v in x if v > 15), n))
    print("Peluang teoretis (Normal)  : %.4f" % p_teor)
    print("Y ~ Bernoulli(p = %.4f): E[Y] = %.4f, Var(Y) = %.4f" % (
        p_emp, p_emp, p_emp * (1 - p_emp)))
    n_bin = 10
    print("\nK ~ Binomial(n = 10, p = %.4f):" % p_emp)
    print("   k      P(K = k)     F(k)")
    pmf_bin = []
    f_kumul = 0.0
    for k in range(n_bin + 1):
        pk = (math.comb(n_bin, k) * p_emp ** k
              * (1 - p_emp) ** (n_bin - k))
        pmf_bin.append(pk)
        f_kumul += pk
        print("  %2d    %10.6f  %10.6f" % (k, pk, f_kumul))
    print("Jumlah PMF = %.6f" % sum(pmf_bin))
    print("E[K] = %.4f, Var(K) = %.4f, sd = %.4f" % (
        n_bin * p_emp, n_bin * p_emp * (1 - p_emp),
        math.sqrt(n_bin * p_emp * (1 - p_emp))))
    print("P(K >= 7) = %.4f" % (1 - sum(pmf_bin[:7])))
    print("P(K <= 5) = %.4f" % sum(pmf_bin[:6]))
    print("P(4 <= K <= 7) = %.4f" % sum(pmf_bin[4:8]))

    print("\n--- APROKSIMASI BINOMIAL KE NORMAL (n = 50) ---")
    n50 = 50
    mu50 = n50 * p_emp
    sd50 = math.sqrt(n50 * p_emp * (1 - p_emp))
    print("Syarat: n*p = %.2f > 5 dan p = %.4f <= 0,5 -> terpenuhi" % (
        mu50, p_emp))
    print("K mendekati Normal(mu = %.4f, sd = %.4f)" % (mu50, sd50))
    eksak = sum(math.comb(n50, k) * p_emp ** k * (1 - p_emp) ** (n50 - k)
                for k in range(19, n50 + 1))
    aproks = 1.0 - cdf_normal(18.5, mu50, sd50)
    print("P(K > 18) eksak Binomial = %.4f" % eksak)
    print("P(K > 18) aproks Normal  = %.4f (selisih %.4f)" % (
        aproks, abs(eksak - aproks)))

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
        kel = data["keliling"]
        muk = statistics.mean(kel)
        sdk = statistics.stdev(kel)
        plt.figure()
        plt.hist(kel, bins=10, density=True, edgecolor="black")
        xs = [min(kel) + (max(kel) - min(kel)) * i / 200.0
              for i in range(201)]
        plt.plot(xs, [pdf_normal(v, muk, sdk) for v in xs])
        plt.xlabel("Keliling biji (mm)")
        plt.ylabel("Densitas")
        plt.title("Histogram Keliling Biji Gandum Kama dan Kurva Normal")
        plt.savefig(os.path.join(FOLDER, "grafik-keliling-gandum-kama.png"),
                    dpi=150)
        print("Grafik tersimpan: grafik-keliling-gandum-kama.png")

        plt.figure()
        plt.bar(list(range(11)), pmf_bin, edgecolor="black")
        plt.xticks(list(range(11)))
        plt.xlabel("k (banyak biji besar dari 10 biji)")
        plt.ylabel("P(K = k)")
        plt.title("PMF Distribusi Binomial K ~ B(10; %.4f)" % p_emp)
        for k, v in enumerate(pmf_bin):
            if v >= 0.02:
                plt.text(k, v + 0.008, "%.3f" % v, ha="center", fontsize=8)
        plt.savefig(os.path.join(FOLDER, "grafik-pmf-binomial.png"),
                    dpi=150)
        print("Grafik tersimpan: grafik-pmf-binomial.png")

        plt.figure()
        cdf_bin = []
        s = 0.0
        for v in pmf_bin:
            s += v
            cdf_bin.append(s)
        plt.step(list(range(11)), cdf_bin, where="post")
        plt.scatter(list(range(11)), cdf_bin, s=18)
        plt.xticks(list(range(11)))
        plt.xlabel("k (banyak biji besar dari 10 biji)")
        plt.ylabel("F(k) = P(K <= k)")
        plt.title("CDF Fungsi Tangga Distribusi Binomial K ~ B(10; %.4f)"
                  % p_emp)
        plt.ylim(-0.02, 1.05)
        plt.savefig(os.path.join(FOLDER, "grafik-cdf-binomial.png"),
                    dpi=150)
        print("Grafik tersimpan: grafik-cdf-binomial.png")

        plt.figure()
        grid = [11 + i * 0.05 for i in range(141)]
        emp = [sum(1 for v in x if v <= g) / n for g in grid]
        teo = [cdf_normal(g, mu, sd) for g in grid]
        plt.step(grid, emp, where="post", label="CDF empiris")
        plt.plot(grid, teo, label="CDF teoretis Normal")
        plt.xlabel("Luas biji (mm^2)")
        plt.ylabel("F(x) = P(X <= x)")
        plt.title("Perbandingan CDF Empiris dan CDF Teoretis Normal Luas")
        plt.legend()
        plt.savefig(os.path.join(FOLDER, "grafik-cdf-luas.png"), dpi=150)
        print("Grafik tersimpan: grafik-cdf-luas.png")

        plt.figure()
        chi2_semua = []
        for fitur in FITUR:
            c2, _, _ = uji_chi_square_normal(data[fitur], k=8)
            chi2_semua.append(c2)
        plt.bar([c.capitalize() for c in FITUR], chi2_semua,
                edgecolor="black")
        plt.axhline(11.07, color="red", linestyle="--",
                    label="Nilai kritis (11,07)")
        plt.ylabel("Chi-square hitung")
        plt.title("Nilai Chi-Square Ketujuh Ciri dan Nilai Kritis (df = 5)")
        plt.legend()
        plt.xticks(rotation=25, ha="right")
        for i, v in enumerate(chi2_semua):
            plt.text(i, v + 0.25, "%.2f" % v, ha="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(os.path.join(FOLDER, "grafik-chi2-ciri.png"), dpi=150)
        print("Grafik tersimpan: grafik-chi2-ciri.png")
    except ImportError:
        print("matplotlib tidak terpasang, grafik tidak dibuat.")
        print("Hasil uji di atas tetap lengkap tanpa grafik.")

    print("\nSelesai.")


if __name__ == "__main__":
    main()
