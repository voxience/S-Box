# Ringkasan Hasil — S-box ML Constructor (Mode 2)

Bahan presentasi. Detail metode di `README.md`; sweep anggaran & annealing di `CATATAN_EKSPERIMEN.md`.
Semua angka diambil dari `results/`, `results_b*/`, `results_polish/`, dan pengukuran cipher demo.

## 1. Inti klaim

- S-box 8×8 dibangun dari **permutasi acak** + swap, **tanpa polinomial irreducible / GF(2⁸)** (diuji otomatis).
- **Penyaringan kandidat berpandu ML (C) > hill-climbing tanpa ML (B)** pada anggaran evaluasi exact yang sama:
  NL komponen 104 vs 102 di 5/5 seed, p = 0,002.
- **ML ≈ heuristik rancangan manual (D)**; fitur yang buruk (C′) membuat ML gagal → kualitas fitur menentukan.
- **Pemolesan** (anggaran terpisah): **DU 8 → 6** dan fixed point → 0 di 5/5 seed, NL komponen tetap 104.
- **NL 104** adalah batas praktis metode ini (anggaran 4.000–10.000 & annealing tidak menembusnya); NL 112 hanya
  dari konstruksi aljabar GF(2⁸) yang dilarang [1, 2]; studi hill climbing terbaru juga menargetkan NL 104
  dan menyebut NL 106 masih terbuka [7, 8].

## 2. Konfigurasi

| Bagian | Konfigurasi | Waktu (i7-1360P) |
|---|---|---|
| Perbandingan A/B/C/D (`results/`) | anggaran 6.000 evaluasi exact/run, 5 seed (0–4), 1.000 kandidat/iterasi, top-m 10, warm-up 200, cost WHS X = 0, r = 8, KNN k = 15, 8 proses | 11,5 menit |
| Sweep anggaran | 4.000 / 6.000 / 10.000, konfigurasi sama | 7,3 / 11,5 / 20,0 menit |
| Annealing | temp0 0,001 / 0,003 / 0,01, Ridge, anggaran 4.000 | ±2,5 menit per nilai |
| Pemolesan (`results_polish/`) | 5 job (seed 0–4), maks 1.800 langkah, batas 1.500 s/job, kick ≤ 3, p_side 0,2 | 25 menit |

Biaya: evaluasi exact ≈ 5,0 ms/S-box; fitur murah ≈ 0,16 ms/kandidat (±32× lebih murah);
pemindaian 32.640 swap pada pemolesan ≈ 0,4 s.

## 3. Perbandingan anggaran-sama A/B/C/D (anggaran 6.000, 5 seed)

| Metode | NL komponen | DU | LAP | Capai NL ≥ 102 | Capai NL ≥ 104 |
|---|---|---|---|---|---|
| A. Random search | 98,0 ± 0,0 | 10,0 | 0,1172 | 0% | 0% |
| B. Hill-climbing tanpa ML | 102,0 ± 0,0 | 8,0 | 0,1016 | 100% (≈1.044 eval) | 0% |
| C′. ML KNN, fitur koordinat saja | 102,0 ± 0,0 | 8,4 | 0,1016 | 100% (≈1.342) | 0% |
| C. ML KNN | 104,0 ± 0,0 | 8,0 | 0,0938 | 100% (≈320) | 100% (≈2.186) |
| C. ML Random Forest | 104,0 ± 0,0 | 8,0 | 0,0938 | 100% (≈328) | 100% (≈1.968) |
| C. ML Ridge | 104,0 ± 0,0 | 8,0 | 0,0938 | 100% (≈331) | 100% (≈2.301) |
| D. Heuristik (tanpa ML) | 104,0 ± 0,0 | 8,0 | 0,0938 | 100% (≈242) | 100% (≈2.452) |

**Uji Mann–Whitney U satu sisi vs B** (5 vs 5 seed): C (KNN/RF/Ridge) dan D — NL komponen p = 0,0020, cost
p = 0,0040; C′ — NL komponen p = 1,0000, cost p = 0,2103.

**Akurasi surrogate** (kandidat acak dievaluasi exact khusus diagnostik):

| Metode | Spearman prediksi vs Δcost | Precision@top-10 (acak 0,03) |
|---|---|---|
| C′. KNN, fitur koordinat saja | 0,02 | 0,03 |
| C. KNN | 0,85 | 0,61 |
| C. Random Forest | 0,76 | 0,64 |
| C. Ridge | 0,96 | 0,77 |
| (heuristik 1 fitur, pembanding) | 0,96–0,97 | — |

**Narasi ablasi:** ML mempelajari kriteria penyaringan **dari data**; D adalah kriteria **rancangan manual**.
ML ≈ D, keduanya > B (signifikan). C′ gagal (Spearman ≈ 0) → **kualitas fitur menentukan**.

## 4. Apakah anggaran / annealing membantu? (`CATATAN_EKSPERIMEN.md`)

| Konfigurasi | B | C (Ridge) | D |
|---|---|---|---|
| Anggaran 4.000 | 102 | 104 | 104 |
| Anggaran 6.000 | 102 | 104 | 104 |
| Anggaran 10.000 | 102 | 104 | 104 |
| Annealing temp0 0,001 / 0,003 / 0,01 (4.000) | 102 / 102 / 100,8 | 104 / 103,6 / 104 | 103,2 / 104 / 103,6 |

Tidak ada seed yang mencapai NL 106 → fokus dipindah ke pemolesan.

## 5. Pemolesan (post-processing, anggaran terpisah — jangan dicampur dengan bagian 3)

Syarat keras NL komponen ≥ 104; tujuan leksikografis DU → #DDT = DU → LAP → NL per-bit → BIC-NL → fixed point → SAC.
Iterated local search pada seluruh 32.640 swap dengan delta exact; tahap akhir translasi output S(x) ⊕ c
(menghapus fixed point tanpa mengubah metrik lain).

| Seed | NL komp. | NL per-bit | DU | #DDT = DU | LAP | SV | Fixed / opp. | Optimum lokal |
|---|---|---|---|---|---|---|---|---|
| 0 | 104 → 104 | 104 → 104 | 8 → **6** | 9 → 475 | 0,0938 → 0,0938 | 32,01 → 32,01 | 4/0 → 0/0 | 440 |
| 1 ⭐ | 104 → 104 | 104 → 106 | 8 → **6** | 7 → 452 | 0,0938 → 0,0938 | 32,01 → 30,01 | 3/0 → 0/0 | 489 |
| 2 | 104 → 104 | 106 → 104 | 8 → **6** | 6 → 426 | 0,0938 → 0,0938 | 30,00 → 32,01 | 0/0 → 0/0 | 490 |
| 3 | 104 → 104 | 106 → 104 | 8 → **6** | 7 → 444 | 0,0938 → 0,0938 | 30,00 → 32,01 | 4/1 → 0/0 | 493 |
| 4 | 104 → 104 | 104 → 104 | 8 → **6** | 9 → 396 | 0,0938 → 0,0938 | 32,01 → 32,01 | 1/0 → 0/0 | 494 |

- **DU 6 tercapai 5/5 seed**; LAP tidak membaik (butuh NL komponen 106, tidak tercapai).
- Harga yang dibayar: NL per-bit turun 106 → 104 di seed 2 & 3.
- **S-box final = seed 1, dipilih manual** (`run_polish.py --refinalize --final-seed 1`): NL per-bit 106 dan SV 30,01,
  lebih baik dari seed 4 (NL per-bit 104, SV 32,01) dengan DU/LAP/NL komponen/BIC-NL sama. Menurut kunci
  leksikografis murni seed 4 terbaik (396 vs 452 entri DDT = 6).

## 6. Tabel perbandingan akhir

| Kelompok | S-box | NL komponen | NL per-bit | BIC-NL | LAP | DU / DAP | SAC | BIC-SAC | SV | Fixed point |
|---|---|---|---|---|---|---|---|---|---|---|
| Berbasis polynomial | AES | 112 | 112 | 112 | 0,0625 | 4 / 0,0156 | 0,50488 | 0,50460 | 16,0095 | 0 / 0 |
| Berbasis polynomial | S-box44 (paper) | 112 | 112 | 112 | 0,0625 | 4 / 0,0156 | 0,50073 | 0,50237 | 16,0031 | 1 / 2 |
| Tanpa polynomial | Random search (terbaik) | 98 | 100 | 98 | 0,1172 | 10 / 0,0391 | 0,49878 | 0,50007 | 42,0013 | 1 / 0 |
| Tanpa polynomial | Hill-climbing tanpa ML (terbaik) | 102 | 104 | 102 | 0,1016 | 8 / 0,0313 | 0,50073 | 0,50077 | 34,0015 | 2 / 0 |
| Tanpa polynomial | ML terbaik (C, Ridge) | 104 | 104 | 104 | 0,0938 | 8 / 0,0313 | 0,50000 | 0,50028 | 32,0003 | 3 / 0 |
| Tanpa polynomial | Heuristik terbaik (D) | 104 | 104 | 104 | 0,0938 | 8 / 0,0313 | 0,50146 | 0,50077 | 32,0022 | 0 / 0 |
| Tanpa polynomial | **S-box final (dipoles, seed 1)** | **104** | **106** | **104** | **0,0938** | **6 / 0,0234** | 0,50879 | 0,50265 | **30,0114** | **0 / 0** |

S-box final: derajat aljabar 6 (min 255 komponen; tiap koordinat 7), NL per bit 106/106/110/106/106/106/108/108,
SAC max deviasi 0,094.
LAP = (128 − NL komponen)/256; NL per-bit (8 koordinat) ≥ NL komponen (255 fungsi).

## 7. Demo enkripsi — SPN-Sbox (cipher demonstrasi, tanpa GF(2⁸))

SPN 10 ronde, blok/kunci 128 bit; difusi `b_i ⊕ rotl(b_{i+1},1) ⊕ rotl(b_{i+2},3)` (rank 32, branch number 4).
Bukan cipher standar, tidak untuk produksi.

| Uji (S-box final, 10 ronde) | Hasil | Ideal |
|---|---|---|
| Avalanche plaintext / kunci (1.000 percobaan) | 50,02% / 50,14% | 50% |
| Entropi citra terenkripsi (CBC, 256×256 grayscale) | 7,9968 (asli 6,4153) | 8 |
| Korelasi H / V / D (CBC) | −0,003 / −0,005 / −0,000 (asli 0,985 / 0,985 / 0,975) | 0 |
| Korelasi V (ECB) | 0,248 — pola bocor | 0 |
| NPCR / UACI (CBC, piksel pertama) | 99,61% / 33,54% | 99,61% / 33,46% |
| NPCR / UACI (CBC, piksel tengah) | 49,64% / 16,61% | — |

Perbandingan antar S-box (struktur cipher identik):

| S-box | Avalanche plaintext 10 ronde | 3 ronde | Avalanche kunci 2 ronde |
|---|---|---|---|
| AES (pembanding polynomial) | 49,93% | 28,06% | 27,45% |
| S-box44 (pembanding polynomial) | 50,07% | 28,26% | 27,15% |
| Random search | 50,16% | 28,19% | 27,11% |
| Hill-climbing tanpa ML | 50,06% | 28,31% | 27,21% |
| ML terbaik (C) | 50,17% | 28,24% | 27,38% |
| Heuristik (D) | 50,02% | 28,23% | 27,51% |
| S-box final (seed 1) | 50,02% | 28,06% | 27,46% |
| Identitas (kontrol) | 2,34% | 7,03% | 6,95% |

**Pesan jujur:** avalanche & statistik citra menunjukkan S-box usulan **berfungsi benar** di dalam cipher, tetapi
**tidak membedakan** S-box yang layak (semua dalam derau statistik). Keunggulan NL/DU berdampak pada ketahanan
kriptanalisis linear/diferensial, yang tidak diukur oleh uji-uji ini. NPCR ≈ 99,6% di CBC hanya bila piksel
pertama yang diubah.

## 8. Verifikasi

- `python -m pytest tests -q` — anti-polynomial (jalur konstruksi & cipher), round-trip semua S-box ECB/CBC,
  difusi invertible & branch number, KAT internal, delta inkremental pemolesan, semua menu (AppTest).
- S-box final bijektif, NL komponen 104 ≥ 104.

## Daftar pustaka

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
