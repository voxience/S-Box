# S-Box ML Constructor

Konstruksi S-box dengan pendekatan *machine learning* (KNN, Random Forest, Ridge Regression),
dikembangkan dari jurnal:

> Alamsyah, Setiawan, A., Putra, A.T., Budiman, K., Muslim, M.A., Salahudin, S.N., Prasetiyo, B. (2025).
> *AES S-box modification uses affine matrices exploration for increased S-box strength.*
> Nonlinear Dynamics, 113, 3869–3890. https://doi.org/10.1007/s11071-024-10414-3

Aplikasi punya **dua mode**:

- **Mode 1 (ML-affine, metode paper):** `B(X) = K·X⁻¹ + C` di GF(2⁸); ML memprediksi SAC/BIC-SAC dari matriks affine.
- **Mode 2 (ML-permutasi, baru):** S-box dibangun dari **permutasi acak** dan dioptimasi dengan hill-climbing
  yang dipandu *surrogate model* ML, lalu **dipoles** (post-processing) dengan syarat NL komponen ≥ 104.
  Tidak memakai invers GF(2⁸), matriks affine, atau S-box AES.
- **Demo enkripsi (SPN-Sbox):** cipher blok demonstrasi berbasis S-box usulan untuk teks & gambar, tanpa
  aritmetika GF(2⁸) sama sekali (termasuk tanpa MixColumns AES).

Ringkasan angka final untuk presentasi: [`RINGKASAN_HASIL.md`](RINGKASAN_HASIL.md).

## Isi aplikasi

| Menu | Isi |
|---|---|
| 1. Ringkasan & Reproduksi Paper | Konstruksi AES S-box & S-box44, nilai NL/SAC/BIC-NL/BIC-SAC/LAP/DAP dicocokkan dengan tabel paper |
| 2. Eksplorasi Affine Sirkulan | Metode paper: 256 matriks sirkulan → 128 valid → K44 terbaik (S = 0,00155) |
| 3. Konstruksi S-box dengan ML | Mode 1: dataset → latih KNN/RF/Ridge → saring ribuan kandidat → uji penuh top-k → bandingkan |
| 4. Uji S-box Sendiri | Tempel/unggah 256 nilai, langsung diuji (termasuk NL komponen & DU) |
| 5. Mode 2 — Konstruksi Permutasi Berpandu ML | Hasil eksperimen offline, demo live, pemolesan, S-box final, tabel perbandingan akhir berkelompok |
| 6. Demo Teks (SPN-Sbox) | Enkripsi/dekripsi teks (ECB/CBC), ciphertext hex & base64, uji avalanche plaintext & kunci antar S-box dan vs jumlah ronde |
| 7. Demo Gambar (SPN-Sbox) | Enkripsi citra (contoh prosedural / unggah), ECB vs CBC, histogram, entropi, korelasi H/V/D, NPCR & UACI, perbandingan antar S-box vs ronde |

## Struktur file

```
app.py              # antarmuka Streamlit (menu 1–4, Tentang) + memanggil mode2_ui & demo_ui
mode2_ui.py         # halaman menu 5 (Mode 2, termasuk tab pemolesan & tabel akhir berkelompok)
demo_ui.py          # halaman menu 6 & 7 (demo teks & gambar dengan SPN-Sbox)
sbox_core.py        # GF(2^8), invers, affine, uji NL/SAC/BIC/LAP/DAP + evaluasi exact tervektorisasi
ml_engine.py        # Mode 1: dataset, fitur, model ML, pencarian matriks affine
ml_permutation.py   # Mode 2: cost WHS, fitur murah, surrogate, hill-climbing, eksperimen pembanding
polish.py           # Mode 2: pemolesan S-box NL 104 (iterated local search, delta exact inkremental)
sbox_cipher.py      # SPN-Sbox: cipher demo berbasis S-box (tanpa GF(2^8)), ECB/CBC, PKCS#7, avalanche
run_experiment.py   # eksperimen offline Mode 2 (paralel) -> results/*.json
run_polish.py       # pemolesan offline (paralel) -> results_polish/*.json
results/            # HASIL RESMI Mode 2 (anggaran 6.000) — jangan ditimpa
results_b*/         # sweep anggaran & annealing (lihat CATATAN_EKSPERIMEN.md)
results_polish/     # polish_results.json, best_sbox_final.json (dibaca aplikasi)
tests/              # pytest: anti-polynomial, cipher (round-trip, difusi, KAT), pemolesan, semua menu
requirements.txt    # dependency aplikasi (Streamlit Cloud)
requirements-dev.txt# + pytest
```

## Menjalankan di komputer sendiri

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Test (±1–2 menit):

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

## Upload ke Streamlit Community Cloud

1. Buat repository baru di GitHub (boleh public), lalu upload semua file di atas **termasuk folder `results/`**.
   ```bash
   git add app.py mode2_ui.py demo_ui.py sbox_core.py ml_engine.py ml_permutation.py polish.py \
           sbox_cipher.py run_experiment.py run_polish.py requirements.txt README.md results/ results_polish/
   git commit -m "S-box ML constructor + Mode 2"
   git push
   ```
2. Buka https://share.streamlit.io → login dengan akun GitHub.
3. Klik **Create app** → pilih **Deploy a public app from GitHub**.
4. Isi: Repository = `<username>/<nama-repo>`, Branch = `main`, Main file path = `app.py`.
5. Klik **Deploy**. Tunggu 1–3 menit sampai dependency terpasang.

## Mode 1 — ringkasan metode & hasil

- Konstruksi: `B(X) = (K · X⁻¹ + C) mod 2`, polinomial `x⁸+x⁴+x³+x+1`, `C = 0x63`.
- NL, BIC-NL, LAP, DAP **tidak berubah** oleh matriks affine invertible (selalu 112, 112, 0,0625, 0,015625),
  jadi kualitas kandidat dibedakan oleh SAC & BIC-SAC → nilai S (Eq. 9).
- ML dipakai sebagai *surrogate model* untuk memprediksi SAC & BIC-SAC dari matriks affine, sehingga ruang
  pencarian bisa diperluas dari 128 matriks sirkulan ke semua matriks 8×8 invertible (~5,3×10¹⁸).
- Fitur: 64 bit mentah (gagal, R² ≈ 0) vs struktur baris (one-hot nilai baris + XOR pasangan baris).
  Dengan fitur struktur baris, Ridge Regression mencapai R² ≈ 1; KNN & Random Forest jauh lebih lemah.

| S-box | NL | SAC | BIC-NL | BIC-SAC | LAP | DAP | S | SV |
|---|---|---|---|---|---|---|---|---|
| AES | 112 | 0,50488 | 112 | 0,50460 | 0,0625 | 0,015625 | 0,00474 | 16,0095 |
| S-box44 (paper) | 112 | 0,50073 | 112 | 0,50237 | 0,0625 | 0,015625 | 0,00155 | 16,0031 |
| S-box ML (Ridge, contoh) | 112 | 0,50000 | 112 | 0,50000 | 0,0625 | 0,015625 | 0,00000 | 16,0000 |

Catatan: SAC/BIC-SAC adalah rata-rata matriks; rata-rata 0,5 tidak berarti tiap entri 0,5 (lihat heatmap di aplikasi).

## Mode 2 — Konstruksi permutasi berpandu ML (surrogate-assisted)

### Mengapa perlu Mode 2
Pada Mode 1 semua matriks affine invertible menghasilkan NL = 112, BIC-NL = 112, LAP = 0,0625, DAP = 0,015625,
karena nilai itu milik fungsi invers GF(2⁸) dan tidak diubah oleh transformasi affine. Jadi nilai tinggi itu
**berasal dari matematika AES, bukan dari ML**. Mode 2 membangun S-box dari **permutasi acak** dan
memperbaikinya dengan operator **swap dua nilai output** (selalu bijektif). Tidak ada invers GF(2⁸), matriks
affine, atau S-box AES yang dipakai, sehingga NL/DU/LAP **tidak dijamin** dan kontribusi ML dapat diukur.

### Metode
- **Evaluasi exact ("mahal")** — `sbox_core.evaluate_full`: spektrum Walsh 255 fungsi komponen (= LAT penuh,
  via perkalian matriks Hadamard), DDT penuh, SAC (mean/std/max dev), BIC-NL, BIC-SAC, fixed point.
  NL dilaporkan dua versi: **NL komponen** (min atas 255 fungsi b·S(x)) dan **NL koordinat** (min 8 bit, definisi paper).
  **1 evaluasi exact = 1 unit anggaran**, sama untuk semua metode.
- **Cost yang dioptimasi**: `Σ_{b≠0} Σ_a | |W_b(a)| − X |^r`. Default **X = 0, r = 8**, dipilih dari studi
  parameter (8.000 evaluasi, 2 seed): r = 3/4 → hill-climbing hanya mencapai NL 100; r = 6–8 → NL 102 (tanpa ML)
  dan 104 (dengan ML). X dan r bisa diatur di UI dan `run_experiment.py`.
- **Skor akhir (leksikografis)**: NL komponen ↑ → DU ↓ → LAP ↓ → |SAC−0,5| + |BIC-SAC−0,5| ↓.
- **Fitur murah per kandidat swap** (inkremental, ribuan kandidat sekaligus):
  1. 10 fitur dari **8 fungsi koordinat + matriks SAC 8×8**: Δcost koordinat, Δmax|W|, Δ#|W| ≥ ambang, Δ Σ max|W_i|,
     #koordinat berubah, Δ Σ|SAC−0,5|, Δmax|SAC−0,5|, jarak Hamming posisi swap;
  2. 4 fitur **entri puncak spektrum** S-box *saat ini* (Δ#|W| ≥ puncak, Δ#|W| ≥ puncak−4, Δmax|W|, Δcost parsial).
     Spektrum itu sudah tersedia dari evaluasi exact solusi sekarang, jadi tidak menambah evaluasi exact.
     Karena satu swap mengubah tiap W_b(a) sebesar 0 atau ±4, dua fitur pertama bersifat exact.
  Fitur dinormalisasi z-score di dalam kolam kandidat tiap iterasi (mengatasi drift skala selama optimasi).
- **Loop surrogate (C)**: warm-up swap acak → tiap iterasi bangkitkan 1.000 kandidat swap → surrogate
  (KNN k = 15 / Random Forest / Ridge) memprediksi Δcost → **hanya top-10 dievaluasi exact** → terima yang terbaik
  jika cost turun → surrogate dilatih ulang online dari data exact (active learning).
- **Pembanding (anggaran sama)**: (A) random search, (B) hill-climbing tanpa ML (1 swap acak = 1 evaluasi exact),
  (C) hill-climbing + ML, serta ablasi **(D)** penyaringan dengan *satu* fitur murah (Δcost parsial puncak) tanpa ML
  dan **(C′)** KNN dengan fitur 8 koordinat + SAC saja.

### Menjalankan eksperimen offline

```bash
python run_experiment.py --budget 2000 --seeds 0 1 --jobs 4            # cek cepat (±1 menit)
python run_experiment.py --budget 6000 --seeds 0 1 2 3 4 --jobs 8      # setting hasil di bawah (±11 menit)
python run_experiment.py --help                                         # semua opsi (X, r, k, top-m, model, ...)
```

Hasil disimpan ke `results/mode2_results.json` (ringkasan, uji statistik, kurva konvergensi, detail run) dan
`results/best_sbox_mode2.json` (S-box terbaik + metrik). Aplikasi otomatis menampilkan file ini di menu 5.
Demo live di aplikasi memakai anggaran kecil (default 1.000 evaluasi, 1 seed; ±15 detik di laptop, 1 thread).

### Hasil aktual

Dijalankan 2026-11-25 12:06:06: **anggaran 6.000 evaluasi exact per run, 5 seed (0–4)**,
1.000 kandidat/iterasi, top-m = 10, X = 0, r = 8, k = 15. Nilai = S-box terbaik tiap run, rata-rata ± std atas seed.
"Capai NL ≥ …" = persentase seed yang mencapai level itu (rata-rata evaluasi exact yang dibutuhkan).

| Metode | NL komponen | maks | DU | LAP | SAC | BIC-SAC | cost akhir | capai NL ≥ 102 | capai NL ≥ 104 |
|---|---|---|---|---|---|---|---|---|---|
| A. Random search | 98,0 ± 0,0 | 98 | 10,0 ± 0,0 | 0,1172 | 0,5007 | 0,5004 | 2,51e+16 | 0% | 0% |
| B. Hill-climbing tanpa ML | 102,0 ± 0,0 | 102 | 8,0 ± 0,0 | 0,1016 | 0,5021 | 0,5012 | 1,71e+16 | 100% (≈1.044) | 0% |
| C'. Hill-climbing + ML (KNN, fitur koordinat saja) | 102,0 ± 0,0 | 102 | 8,4 ± 0,8 | 0,1016 | 0,4987 | 0,5012 | 1,69e+16 | 100% (≈1.342) | 0% |
| C. Hill-climbing + ML (KNN) | 104,0 ± 0,0 | 104 | 8,0 ± 0,0 | 0,0938 | 0,5022 | 0,5023 | 1,44e+16 | 100% (≈320) | 100% (≈2.186) |
| C. Hill-climbing + ML (Random Forest) | 104,0 ± 0,0 | 104 | 8,0 ± 0,0 | 0,0938 | 0,5018 | 0,4997 | 1,48e+16 | 100% (≈328) | 100% (≈1.968) |
| C. Hill-climbing + ML (Ridge Regression) | 104,0 ± 0,0 | 104 | 8,0 ± 0,0 | 0,0938 | 0,4980 | 0,5033 | 1,46e+16 | 100% (≈331) | 100% (≈2.301) |
| D. Penyaringan heuristik (tanpa ML) | 104,0 ± 0,0 | 104 | 8,0 ± 0,0 | 0,0938 | 0,5030 | 0,4990 | 1,48e+16 | 100% (≈242) | 100% (≈2.452) |

**Uji Mann–Whitney U satu sisi vs (B)** (5 vs 5 seed):

| Pembanding | Metrik | p-value |
|---|---|---|
| C'. Hill-climbing + ML (KNN, fitur koordinat saja) vs B | NL_comp | 1,0000 |
| C'. Hill-climbing + ML (KNN, fitur koordinat saja) vs B | cost | 0,2103 |
| C. Hill-climbing + ML (KNN) vs B | NL_comp | 0,0020 |
| C. Hill-climbing + ML (KNN) vs B | cost | 0,0040 |
| C. Hill-climbing + ML (Random Forest) vs B | NL_comp | 0,0020 |
| C. Hill-climbing + ML (Random Forest) vs B | cost | 0,0040 |
| C. Hill-climbing + ML (Ridge Regression) vs B | NL_comp | 0,0020 |
| C. Hill-climbing + ML (Ridge Regression) vs B | cost | 0,0040 |
| D. Penyaringan heuristik (tanpa ML) vs B | NL_comp | 0,0020 |
| D. Penyaringan heuristik (tanpa ML) vs B | cost | 0,0040 |

**Akurasi surrogate** (kandidat acak dievaluasi exact khusus untuk diagnostik, tidak dihitung anggaran):

| Metode | Spearman prediksi vs Δcost aktual | Spearman heuristik 1 fitur | Precision@top-10 | % kandidat yang memperbaiki: acak → top-m |
|---|---|---|---|---|
| C'. Hill-climbing + ML (KNN, fitur koordinat saja) | 0,02 | 0,06 | 0,03 (acak 0,03) | 1,13% → 0,7% |
| C. Hill-climbing + ML (KNN) | 0,85 | 0,96 | 0,61 (acak 0,03) | 0,04% → 1,3% |
| C. Hill-climbing + ML (Random Forest) | 0,76 | 0,96 | 0,64 (acak 0,03) | 0,02% → 0,7% |
| C. Hill-climbing + ML (Ridge Regression) | 0,96 | 0,97 | 0,77 (acak 0,03) | 0,04% → 1,3% |

**Waktu** (laptop i7-1360P, 8 proses paralel): evaluasi exact ≈ 5,0 ms/S-box, fitur murah ≈ 0,16 ms/kandidat (±32× lebih murah).

**S-box Mode 2 terbaik** (C. Hill-climbing + ML (Ridge Regression), seed 3): NL komponen = 104, NL koordinat = 104,
BIC-NL = 104, DU = 8 (DAP = 0.03125), LAP = 0.09375, SAC = 0.50000,
BIC-SAC = 0.50028, fixed point = 3, bijektif ✅.

### NL per-bit vs NL komponen

- **NL per-bit** (= NL koordinat, definisi paper): minimum NL atas **8 fungsi koordinat** (tiap bit output).
- **NL komponen**: minimum NL atas **semua 255 fungsi komponen** b·S(x), b ≠ 0 (semua kombinasi XOR bit output).
  Penyerang bebas memilih kombinasi mana pun, jadi inilah ukuran yang relevan untuk kriptanalisis linear.
- Selalu NL komponen ≤ NL per-bit, dan NL per-bit tinggi **tidak menjamin** aman: ablasi C′ punya NL per-bit 106
  tetapi NL komponen hanya 102.
- **LAP ditentukan oleh NL komponen terendah**: LAP = max|W|/512 = (128 − NL_komponen)/256.
  NL komponen 104 → LAP = 0,09375; NL 112 (AES) → LAP = 0,0625.

### Perbandingan akhir (berkelompok)

Nilai = S-box terbaik (leksikografis) dari hasil resmi `results/` (anggaran 6.000, 5 seed), ditambah S-box final
hasil pemolesan (anggaran terpisah — lihat bagian berikut). Fixed point = fixed / opposite fixed point.
SV = Eq. 20 paper (memakai NL per-bit).

| Kelompok | S-box | NL komponen | NL per-bit | BIC-NL | LAP | DU / DAP | SAC | BIC-SAC | SV | Fixed point |
|---|---|---|---|---|---|---|---|---|---|---|
| Berbasis irreducible polynomial | AES | 112 | 112 | 112 | 0,0625 | 4 / 0,0156 | 0,50488 | 0,50460 | 16,0095 | 0 / 0 |
| Berbasis irreducible polynomial | S-box44 (paper) | 112 | 112 | 112 | 0,0625 | 4 / 0,0156 | 0,50073 | 0,50237 | 16,0031 | 1 / 2 |
| Tanpa polynomial | Random search (terbaik) | 98 | 100 | 98 | 0,1172 | 10 / 0,0391 | 0,49878 | 0,50007 | 42,0013 | 1 / 0 |
| Tanpa polynomial | Hill-climbing tanpa ML (terbaik) | 102 | 104 | 102 | 0,1016 | 8 / 0,0313 | 0,50073 | 0,50077 | 34,0015 | 2 / 0 |
| Tanpa polynomial | ML terbaik (C, Ridge, seed 3) | 104 | 104 | 104 | 0,0938 | 8 / 0,0313 | 0,50000 | 0,50028 | 32,0003 | 3 / 0 |
| Tanpa polynomial | Heuristik terbaik (D, seed 0) | 104 | 104 | 104 | 0,0938 | 8 / 0,0313 | 0,50146 | 0,50077 | 32,0022 | 0 / 0 |
| Tanpa polynomial | **S-box final setelah pemolesan** | **104** | **106** | **104** | **0,0938** | **6 / 0,0234** | 0,50879 | 0,50265 | **30,0114** | **0 / 0** |

Kelompok pertama memperoleh NL 112 / DU 4 dari sifat aljabar fungsi invers GF(2⁸) — sama untuk matriks affine
invertible mana pun (termasuk Mode 1). Kelompok kedua adalah hasil pencarian murni pada ruang permutasi.

### Interpretasi (jujur)
1. **ML-guided (C) konsisten lebih baik daripada hill-climbing tanpa ML (B) pada anggaran evaluasi exact yang sama**:
   NL komponen 104 vs 102 di kelima seed (p = 0,002), cost akhir lebih rendah (p = 0,004), dan NL ≥ 102 dicapai
   ±3× lebih cepat (≈ 320 vs ≈ 1.040 evaluasi). (B) macet di optimum lokal: hanya ±0,04% swap acak yang masih
   memperbaiki cost, sedangkan top-m pilihan surrogate memperbaiki ±30× lebih sering.
2. **Surrogate benar-benar memprediksi**: Spearman 0,76–0,96 dan precision@top-10 0,61–0,77 (acak: 0,03).
3. **Ablasi D — ML vs kriteria rancangan manual.** (C) dan (D) memakai fitur murah yang sama; bedanya hanya siapa
   yang menentukan urutan kandidat. **ML mempelajari kriteria penyaringan dari data** (surrogate dilatih online dari
   evaluasi exact, tanpa diberi tahu fitur mana yang penting), sedangkan **D adalah satu kriteria yang dirancang
   manual** (Δcost parsial entri puncak spektrum). Hasilnya **ML ≈ D, dan keduanya > B secara signifikan**
   (p = 0,002). Jadi keuntungan utama berasal dari *penyaringan kandidat dengan fitur murah yang informatif*; ML
   berguna karena menemukan pembobotan yang setara dengan kriteria rancangan manusia secara otomatis.
4. **Kualitas fitur menentukan**: C′ (ML yang sama, fitur 8 koordinat + SAC saja) **gagal** — Spearman ≈ 0,02,
   setara acak, hasil sama dengan B. Satu swap mengubah 128 fungsi komponen; 8 koordinat hanya melihat ±4 di antaranya.
5. **NL 104 adalah batas praktis metode ini**: sweep anggaran 4.000–10.000 dan simulated annealing semuanya berhenti
   di NL 104 (`CATATAN_EKSPERIMEN.md`). Fokus dipindah ke pemolesan kriteria lain dengan syarat NL ≥ 104.
6. Catatan biaya: untuk cost WHS saja sebenarnya ada pembaruan inkremental exact; anggaran di sini dihitung dalam
   evaluasi *penuh* (termasuk DDT, LAT, SAC, BIC) karena semua metrik itu dipakai dalam skor leksikografis.

### Batas teoretis & literatur

- **NL 112** (bersama DU 4) untuk S-box 8×8 bijektif dicapai oleh **fungsi invers di GF(2⁸)**, seperti pada AES
  [1, 2]; NL yang lebih tinggi untuk permutasi 8-bit belum diketahui [2]. Konstruksi itu memakai polinomial
  irreducible, yang **dilarang** untuk metode usulan di tugas ini.
- Batas atas NL fungsi Boolean 8-variabel adalah 2⁷ − 2³ = 120, yang hanya dicapai **fungsi bent** [3]. Fungsi bent
  tidak seimbang, sehingga tidak bisa menjadi fungsi komponen sebuah permutasi [2, 3].
- **Permutasi acak** sulit menghasilkan NL tinggi; karena itulah metode perbaikan seperti swap output
  dikembangkan [4]. Di eksperimen ini, dari 30.000 permutasi acak (random search, 5 seed × 6.000) tidak ada yang
  melebihi NL komponen 98.
- **Pencarian heuristik** pada ruang permutasi sudah lama dipakai: simulated annealing [5], algoritma genetik [6],
  dan hill climbing [7, 8]. Studi hill climbing terbaru menjadikan **NL 104** sebagai target untuk S-box bijektif
  8-bit [7, 8] dan menyebut NL 106 dengan pendekatan ini masih masalah terbuka [8].

Nomor dalam kurung siku merujuk ke [Daftar pustaka](#daftar-pustaka).


## Mode 2 — Tahap pemolesan (post-processing)

> **Anggaran terpisah — BUKAN bagian perbandingan anggaran-sama A/B/C/D.** Angka di bagian ini jangan dicampur
> dengan tabel A/B/C/D di atas. Tidak memakai GF(2⁸) / polinomial; operatornya tetap swap (selalu bijektif).

**Input:** S-box terbaik tiap run (NL komponen ≥ 104) dari `results/` dan `results_b*/` — 75 S-box berbeda; untuk
tiap seed 0–4 diambil satu input terbaik menurut kunci pemolesan.

**Syarat keras:** NL komponen ≥ 104 dan bijektif. **Tujuan leksikografis** (`polish.polish_key`):
DU ↓ → #entri DDT bernilai DU ↓ → max|W| (LAP) ↓ → #entri |W| = maks ↓ → NL per-bit ↑ → BIC-NL ↑ →
fixed + opposite fixed point ↓ → (#|W| = maks di koordinat / pasangan) → |SAC−0,5| + |BIC-SAC−0,5| ↓ → SAC max dev ↓.
Fixed point ditaruh sebelum SAC karena SAC bernilai kontinu sehingga hampir tidak pernah seri.

**Pencarian — iterated local search dengan delta exact:**
- Tiap langkah menghitung kunci baru untuk **seluruh 32.640 swap** secara inkremental dan exact (delta DDT, delta
  entri Walsh di sekitar puncak, delta SAC/BIC-SAC, fixed point; ±0,4 s per langkah). Kunci inkremental diuji
  identik dengan evaluasi penuh (`tests/test_polish.py`); setiap swap yang diterima tetap diverifikasi dengan
  evaluasi penuh dari nol.
- Swap terbaik diambil bila memperbaiki; bila tidak ada, S-box itu **optimum lokal yang pasti** → kembali ke S-box
  terbaik lalu perturbasi 1–3 swap acak yang menjaga NL ≥ 104 (DU boleh naik sementara).
- Alasan desain: pada S-box DU 6, **tidak ada satu pun dari 32.640 swap** yang menjaga DU ≤ 6 dan NL ≥ 104 sekaligus
  (diperiksa exhaustive), jadi perbaikan lanjutan hanya mungkin lewat naik-turun antar basin.
- **Tanpa surrogate ML** di tahap ini: kunci kandidat sudah exact dan murah, sehingga prediksi tidak diperlukan —
  sejalan dengan temuan ablasi D.
- **Tahap akhir:** translasi output S'(x) = S(x) ⊕ c untuk menghapus fixed point. Hanya XOR konstanta, jadi DDT,
  |W|, NL, LAP, BIC-NL, SAC, BIC-SAC, dan derajat aljabar tidak berubah (diverifikasi di `run_polish.finalize`).

```bash
python run_polish.py --seeds 0 1 2 3 4 --steps 1800 --time-limit 1500 --jobs 8   # setting hasil di bawah (25 menit)
python run_polish.py --refinalize                                                # ulang tahap akhir saja
```

**Hasil** (2026-11-30, i7-1360P, 5 job paralel, batas 1.500 s/job — tercapai sebelum 1.800 langkah):

| Seed | Asal input | NL komp. | NL per-bit | BIC-NL | DU | #DDT = DU | LAP | SAC | BIC-SAC | SV | Fixed / opp. | Derajat | Langkah | Optimum lokal |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | b4000_T0.01, C Ridge | 104 → 104 | 104 → 104 | 104 → 104 | **8 → 6** | 9 → 475 | 0,0938 → 0,0938 | 0,5029 → 0,5063 | 0,5082 → 0,5069 | 32,01 → 32,01 | 4/0 → 0/0 | 6 → 7 | 1.351 | 440 |
| 1 ⭐ | b10000, C KNN | 104 → 104 | 104 → **106** | 104 → 104 | **8 → 6** | 7 → 452 | 0,0938 → 0,0938 | 0,5059 → 0,5088 | 0,5026 → 0,5027 | 32,01 → **30,01** | 3/0 → 0/0 | 6 → 6 | 1.424 | 489 |
| 2 | b4000_T0.01, D | 104 → 104 | 106 → 104 | 104 → 104 | **8 → 6** | 6 → 426 | 0,0938 → 0,0938 | 0,5002 → 0,4944 | 0,4979 → 0,4978 | 30,00 → 32,01 | 0/0 → 0/0 | 7 → 6 | 1.443 | 490 |
| 3 | b10000, C RF | 104 → 104 | 106 → 104 | 104 → 104 | **8 → 6** | 7 → 444 | 0,0938 → 0,0938 | 0,5000 → 0,5027 | 0,4957 → 0,4964 | 30,00 → 32,01 | 4/1 → 0/0 | 6 → 7 | 1.436 | 493 |
| 4 | b4000_T0.003, C Ridge | 104 → 104 | 104 → 104 | 104 → 104 | **8 → 6** | 9 → 396 | 0,0938 → 0,0938 | 0,5078 → 0,5066 | 0,5025 → 0,5017 | 32,01 → 32,01 | 1/0 → 0/0 | 6 → 6 | 1.501 | 494 |

(#DDT = DU dihitung pada nilai DU masing-masing, mis. seed 1: 7 entri bernilai 8 sebelum, 452 entri bernilai 6 sesudah.)

**S-box final** (seed 1, `results_polish/best_sbox_final.json`, **dipilih manual** dengan
`python run_polish.py --refinalize --final-seed 1`): NL komponen 104, **NL per-bit 106**
(per bit: 106, 106, 110, 106, 106, 106, 108, 108), BIC-NL 104, **DU 6 (DAP 0,0234)**, LAP 0,09375,
SAC 0,50879 (max dev 0,09375), BIC-SAC 0,50265, **SV 30,0114**, **fixed / opposite fixed point 0 / 0**
(translasi c = 8), derajat aljabar 6 (min komponen; tiap koordinat 7), bijektif ✅.

Alasan pemilihan: menurut kunci leksikografis murni, seed 4 terbaik (entri DDT = 6 paling sedikit: 396 vs 452).
Seed 1 dipilih karena NL per-bit 106 (definisi paper) dan SV 30,01 lebih baik daripada seed 4 (NL per-bit 104,
SV 32,01), dengan DU, LAP, NL komponen, dan BIC-NL yang sama. SAC max deviasinya juga lebih kecil (0,094 vs 0,125).
Harganya: 452 vs 396 entri DDT bernilai 6, dan rata-rata SAC lebih jauh dari 0,5 (0,5088 vs 0,5066).

**Interpretasi jujur:**
1. **DU 8 → 6 tercapai di kelima seed** (DAP 0,03125 → 0,0234) dengan NL komponen tetap 104. Fixed point dihapus
   ke 0 / 0 di semua seed.
2. **LAP tidak membaik** (tetap 0,09375): menurunkan max|W| ke 44 berarti NL komponen 106, yang tidak tercapai.
3. **Ada harga yang dibayar**: karena DU diprioritaskan, NL per-bit turun 106 → 104 di seed 2 & 3 (SV memburuk
   30,0 → 32,0). Hanya seed 1 yang NL per-bit-nya naik (104 → 106); karena itu seed 1 dipilih sebagai S-box final.
4. Perbaikan berhenti cepat: tiap job hanya 4–12 kali memperbaiki best dalam ±1.400 langkah (±490 optimum lokal),
   jadi anggaran lebih besar kemungkinan hanya memberi perbaikan kecil pada jumlah entri DDT = 6.

## Demo enkripsi — SPN-Sbox (menu 6 & 7)

> **SPN-Sbox adalah cipher DEMONSTRASI** untuk menguji perilaku S-box — bukan cipher standar dan **tidak untuk
> dipakai di produksi**.

Library standar (pycryptodome, dll.) tidak bisa mengganti S-box, dan AES sendiri memakai MixColumns berbasis
perkalian GF(2⁸). Karena metode usulan tidak boleh memakai polinomial irreducible, demo memakai cipher SPN
buatan sendiri (`sbox_cipher.py`) yang **tanpa aritmetika GF(2⁸) sama sekali** — hanya substitusi tabel, XOR,
rotasi bit, dan permutasi byte. Rencana awal `aes_custom.py` (AES dengan MixColumns) dibatalkan sesuai revisi.

**Struktur** (blok 128 bit, kunci 128 bit, 10 ronde; state 4×4 byte per kolom):

1. Tiap ronde: **AddRoundKey** → **SubBytes** (S-box pilihan) → **ShiftRows** (baris r digeser r posisi) →
   **difusi linear XOR-rotasi** per kolom: `b_i' = b_i ⊕ rotl8(b_{i+1}, 1) ⊕ rotl8(b_{i+2}, 3)`.
   Ronde terakhir tanpa difusi, lalu AddRoundKey akhir.
2. Lapisan difusi = matriks biner 32×32 berank 32 (invertible atas GF(2)); inversnya dihitung dengan eliminasi
   Gauss biner (hanya XOR baris). Branch number per byte = 4. Semua 64 pasangan rotasi (k1, k2) invertible dengan
   branch number 4; branch number 5 (MDS) dengan biaya serendah ini butuh perkalian GF(2⁸), jadi tidak dipakai.
3. **Key schedule**: 44 word 32-bit, `w[i] = w[i-4] ⊕ t`; untuk i kelipatan 4, `t = SubWord(RotWord(w[i-1])) ⊕ (i/4)`
   — S-box yang sama, konstanta ronde = penghitung biasa.
4. **Dekripsi**: invers semua lapisan; inverse S-box = tabel balik dari S-box.
5. **Mode**: ECB dan CBC (IV acak 16 byte, PKCS#7). Tervektorisasi numpy: ECB & dekripsi CBC paralel antar blok;
   banyak S-box / percobaan diproses sekaligus sebagai "lane".
6. **Pembanding**: struktur cipher identik, hanya S-box yang diganti — S-box final Mode 2, Mode 2 sebelum pemolesan,
   random search terbaik, hill-climbing tanpa ML terbaik, AES & S-box44 (berlabel *pembanding berbasis
   polynomial*), dan S-box identitas (kontrol tanpa substitusi).

**Menu 6 — Demo Teks:** pilih S-box, mode, jumlah ronde, kunci (passphrase → SHA-256 → 16 byte / hex / 16 karakter);
tampil ciphertext hex & base64 dan hasil dekripsi. Uji avalanche 1 bit plaintext & 1 bit kunci dibandingkan antar
S-box, untuk ronde 1–6 dan 10.

**Menu 7 — Demo Gambar:** gambar contoh prosedural atau unggahan (resize ≤ 256×256, grayscale/RGB); asli vs ECB vs CBC
vs dekripsi; histogram, entropi, korelasi piksel H/V/D, NPCR & UACI; perbandingan antar S-box vs jumlah ronde.

**Hasil (S-box final, 10 ronde):**

| Uji | Hasil | Ideal |
|---|---|---|
| Avalanche 1 bit plaintext (1.000 percobaan) | 50,02% ± 4,48% | 50% |
| Avalanche 1 bit kunci (1.000 percobaan) | 50,14% ± 4,36% | 50% |
| Gambar contoh 256×256 grayscale, CBC: entropi | 7,9968 (asli 6,4153) | 8 |
| Korelasi piksel H / V / D, CBC | −0,0032 / −0,0050 / −0,0003 (asli 0,985 / 0,985 / 0,975) | 0 |
| Korelasi piksel H / V / D, ECB | 0,002 / **0,248** / −0,000 | 0 |
| NPCR / UACI, CBC, piksel pertama diubah | 99,61% / 33,54% | 99,61% / 33,46% |
| NPCR / UACI, CBC, piksel tengah diubah | 49,64% / 16,61% | — |
| NPCR / UACI, ECB | 0,02% / 0,01% | — |
| Waktu enkripsi CBC 256×256 grayscale (2 lane) | ±1,1 s | — |

**Interpretasi jujur:**
1. **Avalanche & statistik citra tidak membedakan S-box yang layak.** Pada 10 ronde semua S-box (NL 98–112) memberi
   ≈ 50%. Pada ronde sedikit pun angkanya praktis sama (avalanche plaintext 3 ronde: 28,1–28,3% untuk semua S-box,
   termasuk random search; kunci 2 ronde: 27,1–27,5%). Hanya S-box identitas yang jelas berbeda (plaintext 2,3% pada
   10 ronde, karena cipher menjadi linear). Keunggulan NL/DU berpengaruh pada ketahanan terhadap **kriptanalisis
   linear & diferensial**, yang tidak terlihat dari statistik ini. Demo menunjukkan S-box usulan **berfungsi dengan
   benar** di dalam cipher, bukan bahwa ia lebih kuat dari S-box lain.
2. **ECB membocorkan pola** (korelasi vertikal 0,25; perubahan 1 piksel hanya mengubah 1 blok).
3. **NPCR CBC bergantung posisi piksel yang diubah**: CBC hanya menyebarkan perubahan ke blok *sesudahnya*.
   Angka ≈ 99,6% hanya didapat bila piksel pertama yang diubah; UI menyediakan pilihan posisi agar ini terlihat.

## Test

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q            # ±30 detik
```

| File | Isi |
|---|---|
| `tests/test_no_polynomial.py` | **Anti-polynomial**: `ml_permutation.py`, `polish.py`, `run_polish.py`, `sbox_cipher.py` tidak memuat identifier GF(2⁸)/AES (`gf_mul`, `INV_TABLE`, `xtime`, `MixColumns`, `construct_sbox`, …) atau literal `0x11B`/`0x1B`; plus uji perilaku: Mode 2, pemolesan, dan cipher tetap jalan saat semua fungsi GF(2⁸) di `sbox_core` diganti fungsi yang melempar error. `sbox_core.py` dikecualikan karena memang berisi GF(2⁸) untuk Mode 1 & pembanding. |
| `tests/test_sbox_cipher.py` | Round-trip semua S-box (ECB & CBC, panjang 0–1000 byte, ronde dikurangi), batch = tunggal, difusi rank 32 & invers benar & tabel = definisi, branch number 4, **known-answer test internal** (`tests/kat_sbox_cipher.json`, dibuat dengan `python tests/make_kat.py`), avalanche ≈ 50%. Menggantikan test FIPS-197 (AES tidak dipakai lagi). |
| `tests/test_polish.py` | Kunci inkremental = evaluasi penuh, syarat NL ≥ 104 terjaga, S-box final bijektif & NL ≥ 104, derajat aljabar. |
| `tests/test_app.py` | Semua menu (1–7 & Tentang) jalan tanpa error via `streamlit.testing.v1.AppTest`; tombol menu 4, 6, 7 diklik. |

## Daftar pustaka

Jurnal acuan Mode 1: Alamsyah dkk. (2025), lihat bagian atas README.

1. K. Nyberg, "Differentially uniform mappings for cryptography," dalam *Advances in Cryptology — EUROCRYPT '93*,
   LNCS 765, Springer, 1994, hlm. 55–64. doi:10.1007/3-540-48285-7_6
2. C. Carlet, *Boolean Functions for Cryptography and Coding Theory*. Cambridge University Press, 2021.
   doi:10.1017/9781108606806
3. O. S. Rothaus, "On 'bent' functions," *Journal of Combinatorial Theory, Series A*, vol. 20, no. 3, hlm. 300–305,
   1976. doi:10.1016/0097-3165(76)90024-8
4. W. Millan, "How to improve the nonlinearity of bijective S-boxes," dalam *Information Security and Privacy —
   ACISP 1998*, LNCS 1438, Springer, 1998. doi:10.1007/BFb0053732
5. J. A. Clark, J. L. Jacob, S. Stepney, "The design of S-boxes by simulated annealing," *New Generation Computing*,
   vol. 23, no. 3, hlm. 219–231, 2005. doi:10.1007/BF03037656
6. G. Ivanov, N. Nikolov, S. Nikova, "Reversed genetic algorithms for generation of bijective s-boxes with good
   cryptographic properties," *Cryptography and Communications*, vol. 8, no. 2, hlm. 247–276, 2016.
   doi:10.1007/s12095-015-0170-5
7. A. Kuznetsov, E. Frontoni, L. Romeo, N. Poluyanenko, dkk., "Optimizing hill climbing algorithm for S-boxes
   generation," *Electronics*, vol. 12, no. 10, art. 2338, 2023. doi:10.3390/electronics12102338
8. O. Kuznetsov, N. Poluyanenko, E. Frontoni, S. Kandiy, M. Karpinski, R. Shevchuk, "Enhancing cryptographic
   primitives through dynamic cost function optimization in heuristic search," *Electronics*, vol. 13, no. 10,
   art. 1825, 2024. doi:10.3390/electronics13101825
