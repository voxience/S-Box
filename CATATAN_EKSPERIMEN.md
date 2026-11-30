# Catatan eksperimen Mode 2 — sweep anggaran & annealing (2026-11-30)

Lanjutan dari eksperimen di README (bagian "Mode 2 — Hasil aktual", anggaran 6.000, dijalankan 2026-11-25).
Tujuan: melihat apakah anggaran lebih besar atau simulated annealing (`--temp0`) bisa membawa NL komponen
dari 104 ke 106. **Jawabannya: tidak** — pada semua konfigurasi yang dicoba, NL mentok di 104.

Mesin: laptop i7-1360P (16 thread, RAM 15 GB), `--jobs 8`, Python 3.14 di `.venv`.
Kode tidak diubah sama sekali; semua lewat opsi `run_experiment.py`.

## Konfigurasi bersama

5 seed (0–4), `--n-cand 1000 --top-m 10 --warmup 200 --X 0 --r 8 --k 15 --features full`.
1 evaluasi exact (penuh: Walsh/LAT, DDT, SAC, BIC) = 1 unit anggaran, sama untuk semua metode.
Nilai = S-box terbaik tiap run, rata-rata ± std atas 5 seed. "eval→102/104" = rata-rata evaluasi exact
sampai pertama kali mencapai NL itu (hanya atas seed yang mencapainya).

## Percobaan 1 — sweep anggaran (temp0 = 0, semua metode)

```bash
python run_experiment.py --budget 4000  --seeds 0 1 2 3 4 --jobs 8 --out results_b4000
# 6000 = hasil lama di results/ (disalin ke results_b6000/, konfigurasi identik)
python run_experiment.py --budget 10000 --seeds 0 1 2 3 4 --jobs 8 --out results_b10000
```

Waktu: 4.000 → 7,3 menit · 6.000 → 11,5 menit · 10.000 → 20,0 menit (≈ linear, ±1,9 menit per 1.000).

| Metode | Anggaran | NL komponen | maks | DU | LAP | cost akhir | eval→102 | eval→104 |
|---|---|---|---|---|---|---|---|---|
| A. Random search | 4.000 | 98,0 ± 0,0 | 98 | 10,4 | 0,1172 | 2,519e16 | – | – |
| | 6.000 | 98,0 ± 0,0 | 98 | 10,0 | 0,1172 | 2,512e16 | – | – |
| | 10.000 | 98,0 ± 0,0 | 98 | 10,0 | 0,1172 | 2,498e16 | – | – |
| B. Hill-climbing tanpa ML | 4.000 | 102,0 ± 0,0 | 102 | 8,4 | 0,1016 | 1,742e16 | 1.044 | – |
| | 6.000 | 102,0 ± 0,0 | 102 | 8,0 | 0,1016 | 1,706e16 | 1.044 | – |
| | 10.000 | 102,0 ± 0,0 | 102 | 8,0 | 0,1016 | 1,661e16 | 1.044 | – |
| C′. ML KNN, fitur koordinat saja | 4.000 | 102,0 ± 0,0 | 102 | 8,8 | 0,1016 | 1,722e16 | 1.717 | – |
| | 6.000 | 102,0 ± 0,0 | 102 | 8,4 | 0,1016 | 1,692e16 | 1.342 | – |
| | 10.000 | 102,0 ± 0,0 | 102 | 8,0 | 0,1016 | 1,640e16 | 1.525 | – |
| C. ML KNN | 4.000 | 103,6 ± 0,8 | 104 | 8,0 | 0,0953 | 1,485e16 | 320 | 2.798 (4/5 seed) |
| | 6.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,441e16 | 320 | 2.186 |
| | 10.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,469e16 | 320 | 2.427 |
| C. ML Random Forest | 4.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,469e16 | 328 | 1.937 |
| | 6.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,477e16 | 328 | 1.968 |
| | 10.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,467e16 | 328 | 1.982 |
| C. ML Ridge | 4.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,471e16 | 331 | 2.241 |
| | 6.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,465e16 | 331 | 2.301 |
| | 10.000 | 104,0 ± 0,0 | 104 | 8,8 | 0,0938 | 1,464e16 | 331 | 3.521 |
| D. Penyaringan heuristik (tanpa ML) | 4.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,483e16 | 242 | 2.452 |
| | 6.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,480e16 | 242 | 2.452 |
| | 10.000 | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,478e16 | 242 | 2.452 |

Mann–Whitney U satu sisi vs B (NL komponen): C (semua model) dan D p = 0,002 di ketiga anggaran
(kecuali KNN @4.000 p = 0,010); C′ p = 1,0. Cost: C dan D p = 0,004 di ketiga anggaran.

S-box terbaik: @4.000 RF seed 0, @6.000 dan @10.000 Ridge seed 3 — semuanya NL 104, DU 8, LAP 0,0938.

**Kesimpulan:** jenuh. NL 104 sudah tercapai di anggaran 4.000; 10.000 hanya menurunkan cost ±1–3% dengan
waktu ±2,7×. Tidak ada seed yang mencapai NL 106. Di 10.000, DU rata-rata Ridge sedikit memburuk (satu seed DU 10).

## Percobaan 2 — simulated annealing (`--temp0`), anggaran 4.000, Ridge saja

Annealing di `ml_permutation.py` (`run_method`): swap yang memperburuk diterima dengan peluang
`exp(-Δcost_rel / T)`, `T = temp0 · (1 − n/budget)` (turun linear ke 0). Berlaku juga untuk B dan D.

```bash
for T in 0.001 0.003 0.01; do
  python run_experiment.py --budget 4000 --seeds 0 1 2 3 4 --models "Ridge Regression" --temp0 $T \
    --no-random --no-coord-ablation --no-mode1 --jobs 8 --out results_b4000_T$T
done
```

Waktu ±2,5 menit per nilai temp0.

| temp0 | Metode | NL komponen | maks | DU | LAP | cost akhir | eval→102 | eval→104 |
|---|---|---|---|---|---|---|---|---|
| 0 (Percobaan 1) | B | 102,0 ± 0,0 | 102 | 8,4 | 0,1016 | 1,742e16 | 1.044 | – |
| | C Ridge | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,471e16 | 331 | 2.241 |
| | D | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,483e16 | 242 | 2.452 |
| 0,001 | B | 102,0 ± 0,0 | 102 | 8,8 | 0,1016 | 1,729e16 | 1.258 | – |
| | C Ridge | 104,0 ± 0,0 | 104 | 8,4 | 0,0938 | 1,452e16 | 347 | 1.971 |
| | D | 103,2 ± 1,0 | 104 | 8,4 | 0,0969 | 1,460e16 | 242 | 1.530 |
| 0,003 | B | 102,0 ± 0,0 | 102 | 9,2 | 0,1016 | 1,759e16 | 2.440 | – |
| | C Ridge | 103,6 ± 0,8 | 104 | 8,0 | 0,0953 | 1,454e16 | 330 | 2.011 |
| | D | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,456e16 | 242 | 1.748 |
| 0,01 | B | 100,8 ± 1,0 | 102 | 8,4 | 0,1062 | 1,854e16 | 3.823 | – |
| | C Ridge | 104,0 ± 0,0 | 104 | 8,0 | 0,0938 | 1,471e16 | 362 | 2.857 |
| | D | 103,6 ± 0,8 | 104 | 8,4 | 0,0953 | 1,475e16 | 242 | 2.768 |

Mann–Whitney C Ridge vs B (NL): p = 0,002 / 0,010 / 0,003 untuk temp0 0,001 / 0,003 / 0,01.

**Kesimpulan:** annealing tidak menembus NL 104. temp0 = 0,001 sedikit menurunkan cost C (1,452e16 vs 1,471e16)
tapi NL sama; suhu lebih tinggi justru merugikan (B turun ke 100,8; D kadang berhenti di 102).
Urutan metode tetap C/D > B, ML vs B tetap signifikan.

## Kesimpulan keseluruhan

- Batasnya ada di **metode pencarian** (operator swap + cost WHS X=0, r=8 + penerimaan greedy),
  bukan di daya komputasi. Menaikkan anggaran atau memindahkan ke mesin lebih kuat (direncanakan:
  Arch Linux, 32 GB RAM, RTX 5070) tidak akan mengubah hasil dengan setup ini.
- Kode Mode 2 murni CPU (numpy + scikit-learn); GPU tidak terpakai tanpa porting (mis. CuPy/PyTorch).
- Klaim utama README tetap berlaku di semua anggaran: ML-guided (C) > hill-climbing tanpa ML (B),
  dan ablasi heuristik satu fitur (D) menyamai ML.

## Ide lanjutan (belum dicoba)

1. **Restart/perturbasi saat stagnan** — beberapa swap acak setelah N iterasi tanpa perbaikan
   (perlu perubahan di `ml_permutation.py`).
2. **Parameter cost lain** — X > 0 (mis. 16 atau 32, seperti di literatur WHS); studi parameter
   sebelumnya hanya memvariasikan r (3, 4, 6, 8) dengan X = 0.
3. **Pencarian panjang dengan pembaruan cost WHS inkremental** (bukan evaluasi penuh tiap langkah)
   → jutaan swap; di sini mesin multi-core/GPU berguna. Ini eksperimen berbeda dari perbandingan
   anggaran-sama.

## Lokasi file (belum di-commit)

| Path | Isi |
|---|---|
| `results/` | hasil resmi yang dibaca aplikasi (anggaran 6.000) — **tidak diubah** |
| `results_b4000/`, `results_b6000/`, `results_b10000/` | Percobaan 1 (`mode2_results.json`, `best_sbox_mode2.json`) |
| `results_b4000_T0.001/`, `results_b4000_T0.003/`, `results_b4000_T0.01/` | Percobaan 2 |
| `exp_b4000.log`, `exp_b10000.log`, `exp_b4000_T*.log` | log konsol tiap run |
