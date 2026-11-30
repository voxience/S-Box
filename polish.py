"""
polish.py
Tahap pemolesan (post-processing) S-box Mode 2 yang sudah mencapai NL komponen 104.

Ini BUKAN bagian dari perbandingan anggaran-sama A/B/C/D: anggarannya terpisah dan inputnya adalah
S-box terbaik hasil Mode 2. Tidak memakai invers GF(2^8), matriks affine, maupun S-box AES —
operatornya tetap swap dua nilai output (selalu bijektif).

Syarat keras: NL komponen (min atas 255 fungsi komponen) >= nl_min (default 104).
Tujuan leksikografis (kecil = baik), lihat polish_key():
  1. DU                          differential uniformity
  2. #entri DDT bernilai DU      memberi "gradien" menuju DU lebih rendah
  3. max|W| (LAP = max|W|/512)   dan
  4. #entri |W| = max|W|
  5. max|W| 8 koordinat          (NL per-bit, definisi paper)
  6. max|W| 28 pasangan bit      (BIC-NL)
  7. fixed point + opposite fixed point
  8. #entri |W| = max di 8 koordinat, 9. ... di 28 pasangan (gradien untuk 5 & 6)
 10. |SAC−0,5| + |BIC-SAC−0,5|, 11. SAC max deviasi
Fixed point sengaja ditaruh sebelum SAC: SAC bernilai kontinu sehingga hampir tidak pernah seri,
dan bila fixed point ditaruh sesudahnya, fixed point praktis tidak pernah dioptimasi.

Cara kerja tiap langkah (iterated local search): hitung kunci BARU untuk SELURUH 32.640 swap secara
inkremental dan EXACT (delta DDT, delta entri Walsh di sekitar puncak, delta SAC/BIC-SAC, fixed point)
-> buang yang melanggar syarat keras / menaikkan DU -> ambil swap terbaik bila memperbaiki, lalu
verifikasi dengan evaluasi penuh (DDT & spektrum Walsh dihitung ulang dari nol) sebelum diterima.
Bila tidak ada swap yang memperbaiki, S-box adalah optimum lokal (pasti, karena semua tetangga diperiksa):
dengan peluang p_side diambil langkah menyamping (tier 1–4 sama), selain itu kembali ke best lalu
perturbasi 1..kick swap acak yang tetap menjaga NL >= nl_min.
Perturbasi BOLEH menaikkan DU sementara: pada S-box DU 6 hasil pemolesan awal, tidak ada satu pun dari
32.640 swap yang menjaga DU <= 6 dan NL >= 104 sekaligus, jadi satu-satunya jalan ke basin DU 6 lain
yang lebih baik adalah naik dulu lalu turun lagi. Best selalu dicatat terpisah.

Tanpa surrogate ML: kunci kandidat sudah dihitung exact dan murah (±0,4 s untuk 32.640 swap), jadi
prediksi surrogate tidak diperlukan — sejalan dengan temuan ablasi D di Mode 2.
"""
from __future__ import annotations

import time

import numpy as np

import sbox_core as sc

KEY_NAMES = ["DU", "#DDT=DU", "max|W|", "#|W|=max", "max|W| koordinat", "max|W| pasangan",
             "fixed+opposite", "#|W|=max koordinat", "#|W|=max pasangan", "|SAC-.5|+|BIC-SAC-.5|",
             "SAC maxdev"]
N_PRIMARY = 4                       # tier utama untuk langkah menyamping
DX = np.arange(1, 256)
X256 = np.arange(256)
# PAIRPAR[v] = jumlah paritas (pm & v) atas 28 mask pasangan -> kontribusi BIC-SAC satu selisih output
PAIRPAR = sc.PARITY[sc.PAIR_MASKS].sum(axis=0).astype(np.int64)


# ----------------------------------------------------------------------------
# Kunci penuh (dari nol) — dipakai untuk verifikasi exact
# ----------------------------------------------------------------------------
def _max_count(A: np.ndarray) -> tuple[int, int]:
    m = A.max()
    return int(m), int((A == m).sum())


def full_state(sbox: np.ndarray) -> dict:
    """Semua besaran yang dibutuhkan kunci, dihitung dari nol."""
    s = np.asarray(sbox, dtype=np.int64)
    W = sc.walsh_spectrum_all(s)
    D = sc.ddt(s)
    diff = s[None, :] ^ s[X256[None, :] ^ sc.COORD_MASKS[:, None]]           # (8, 256)
    return {"s": s, "W": W, "D": D,
            "sac_cnt": sc.BITS[diff].sum(axis=1).astype(np.int64),           # (8 input, 8 output)
            "bic_sum": int(PAIRPAR[diff].sum())}


def polish_key(st: dict) -> tuple:
    s, W, D = st["s"], st["W"], st["D"]
    A = np.abs(W[1:])
    du, ndu = _max_count(D[1:])
    mall, nall = _max_count(A)
    mc, nc = _max_count(A[sc.COORD_MASKS - 1])
    mp, npair = _max_count(A[sc.PAIR_MASKS - 1])
    fp = int((s == X256).sum() + (s == (X256 ^ 0xFF)).sum())
    M = st["sac_cnt"] / 256
    sac = M.mean()
    bic = st["bic_sum"] / (28 * 8 * 256)
    return (du, ndu, mall, nall, mc, mp, fp, nc, npair,
            round(abs(sac - 0.5) + abs(bic - 0.5), 12), round(float(np.abs(M - 0.5).max()), 12))


# ----------------------------------------------------------------------------
# Kunci inkremental untuk banyak kandidat swap sekaligus (exact)
# ----------------------------------------------------------------------------
class Incremental:
    """Prakomputasi dari S-box saat ini untuk menghitung kunci kandidat swap tanpa evaluasi penuh."""

    def __init__(self, st: dict, nl_min: int) -> None:
        self.st = st
        self.wmax_allowed = 2 * (128 - nl_min)                     # NL >= nl_min  <=>  max|W| <= ini
        A = np.abs(st["W"][1:])
        self.groups = []                                           # (b, a, W) entri di sekitar puncak
        for rows in (np.arange(1, 256), sc.COORD_MASKS, sc.PAIR_MASKS):
            sub = A[rows - 1]
            m = sub.max()
            r_, a_ = np.nonzero(sub >= m - 8)                      # entri < m-8 tak mungkin mencapai m-4
            b = rows[r_]
            self.groups.append((b, a_, st["W"][b, a_].astype(np.float32), m))
        D = st["D"]
        self.du = int(D[1:].max())
        self.ndu = int((D[1:] == self.du).sum())
        self.base = polish_key(st)

    def _walsh_group(self, g, x1, x2, y1, d):
        b, a, w, m = g
        coef = sc.PARITY[b][:, d].astype(np.float32) * (1 - 2 * sc.PARITY[b][:, y1].astype(np.float32))
        newA = np.abs(w[:, None] - 2 * coef * (sc.HAD[a][:, x1] - sc.HAD[a][:, x2]))   # (K, N)
        mx = newA.max(axis=0)
        return mx, (newA == mx[None]).sum(axis=0)

    def nl_ok(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        """Mask kandidat yang menjaga NL komponen >= nl_min (DU boleh naik; dipakai untuk perturbasi)."""
        s = self.st["s"]
        mx, _ = self._walsh_group(self.groups[0], x1, x2, s[x1], s[x1] ^ s[x2])
        return mx <= self.wmax_allowed

    def keys(self, x1: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Kunci baru (N, 11) dan mask kelayakan (NL >= nl_min dan DU tidak naik).
        Baris yang tidak layak berisi +inf (kunci tidak dihitung)."""
        K = np.full((len(x1), 11), np.inf)
        ok = np.zeros(len(x1), dtype=bool)
        s = self.st["s"]
        # --- syarat keras NL dulu (murah): hanya entri Walsh di sekitar puncak
        mx, cnt = self._walsh_group(self.groups[0], x1, x2, s[x1], s[x1] ^ s[x2])
        keep = np.nonzero(mx <= self.wmax_allowed)[0]
        if len(keep):
            Ks, oks = self._keys_rest(x1[keep], x2[keep])
            Ks[:, 2], Ks[:, 3] = mx[keep], cnt[keep]
            K[keep], ok[keep] = Ks, oks
            K[~ok] = np.inf
        return K, ok

    def _keys_rest(self, x1: np.ndarray, x2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        st = self.st
        s, D = st["s"], st["D"]
        y1, y2 = s[x1], s[x2]
        d = y1 ^ y2
        N = len(x1)
        K = np.empty((N, 11), dtype=np.float64)

        # --- DDT: untuk tiap dx, pasangan {x1, x1^dx} & {x2, x2^dx} berubah (kecuali dx = x1^x2):
        # posisi a, b berkurang 2; posisi c, e bertambah 2 (bisa saling berimpit)
        p1 = x1[:, None] ^ DX[None]                                # (N, 255)
        p2 = x2[:, None] ^ DX[None]
        sp1, sp2 = s[p1], s[p2]
        a, b = y1[:, None] ^ sp1, y2[:, None] ^ sp2
        c, e = y2[:, None] ^ sp1, y1[:, None] ^ sp2
        valid = DX[None] != (x1 ^ x2)[:, None]
        row = DX[None, :]
        Da, Db, Dc, De = D[row, a], D[row, b], D[row, c], D[row, e]
        ab, ac, ae, bc, be, ce = a == b, a == c, a == e, b == c, b == e, c == e
        # nilai baru di tiap posisi = lama + total delta semua update yang jatuh di posisi itu
        na = Da - 2 - 2 * ab + 2 * ac + 2 * ae
        nb = Db - 2 - 2 * ab + 2 * bc + 2 * be
        nc = Dc + 2 + 2 * ce - 2 * ac - 2 * bc
        ne = De + 2 + 2 * ce - 2 * ae - 2 * be
        du = self.du
        # hitung tiap posisi sekali saja (kemunculan pertama dalam urutan a, b, c, e)
        fb, fc, fe = ~ab, ~(ac | bc), ~(ae | be | ce)
        du_up = (((nc > du) & fc) | ((ne > du) & fe) | (na > du) | ((nb > du) & fb)) & valid
        dcount = ((na == du).astype(np.int64) - (Da == du)
                  + ((nb == du).astype(np.int64) - (Db == du)) * fb
                  + ((nc == du).astype(np.int64) - (Dc == du)) * fc
                  + ((ne == du).astype(np.int64) - (De == du)) * fe) * valid
        ndu_new = self.ndu + dcount.sum(axis=1)
        du_up = du_up.any(axis=1)
        K[:, 0] = np.where(ndu_new == 0, du - 2, du)              # DU turun -> diurutkan paling depan
        K[:, 1] = np.where(ndu_new == 0, 0, ndu_new)

        # --- Walsh: 8 koordinat (NL per-bit) & 28 pasangan (BIC-NL)
        for col, ccol, g in ((4, 7, self.groups[1]), (5, 8, self.groups[2])):
            mx, cnt = self._walsh_group(g, x1, x2, y1, d)
            K[:, col], K[:, ccol] = mx, cnt
        ok = ~du_up

        # --- fixed point & opposite fixed point
        fp0 = self.base[6]
        K[:, 6] = fp0 - ((y1 == x1).astype(int) + (y2 == x2) + (y1 == (x1 ^ 255)) + (y2 == (x2 ^ 255))) \
            + ((y2 == x1).astype(int) + (y1 == x2) + (y2 == (x1 ^ 255)) + (y1 == (x2 ^ 255)))

        # --- SAC & BIC-SAC inkremental (pasangan (x, x^e_i) untuk x = x1, x2)
        e = sc.COORD_MASKS[None, :]
        q1, q2 = x1[:, None] ^ e, x2[:, None] ^ e                  # (N, 8)
        vq = (q1 != x2[:, None]).astype(np.int64)                  # pasangan (x1,x2) tidak berubah
        sq1, sq2 = s[q1], s[q2]
        o1, n1 = y1[:, None] ^ sq1, y2[:, None] ^ sq1
        o2, n2 = y2[:, None] ^ sq2, y1[:, None] ^ sq2
        B = sc.BITS
        dsac = (B[n1].astype(np.int64) - B[o1] + B[n2] - B[o2]) * vq[:, :, None]   # (N, 8, 8)
        Mn = (st["sac_cnt"][None] + 2 * dsac) / 256
        bic = (st["bic_sum"] + 2 * ((PAIRPAR[n1] - PAIRPAR[o1] + PAIRPAR[n2] - PAIRPAR[o2]) * vq).sum(1)) \
            / (28 * 8 * 256)
        K[:, 9] = np.round(np.abs(Mn.mean(axis=(1, 2)) - 0.5) + np.abs(bic - 0.5), 12)
        K[:, 10] = np.round(np.abs(Mn - 0.5).max(axis=(1, 2)), 12)
        return K, ok


def _lexmin(K: np.ndarray, idx: np.ndarray) -> int:
    """Indeks (dari idx) dengan kunci leksikografis terkecil."""
    order = np.lexsort(K[idx].T[::-1])
    return int(idx[order[0]])


ALL_X1, ALL_X2 = np.triu_indices(256, 1)          # seluruh 32.640 swap
CHUNK = 4096


def neighborhood(st: dict, nl_min: int) -> tuple[Incremental, np.ndarray, np.ndarray]:
    """Kunci exact untuk SELURUH 32.640 swap dari S-box saat ini (dipotong per CHUNK agar hemat RAM)."""
    inc = Incremental(st, nl_min)
    parts = [inc.keys(ALL_X1[i:i + CHUNK], ALL_X2[i:i + CHUNK]) for i in range(0, len(ALL_X1), CHUNK)]
    return inc, np.vstack([k for k, _ in parts]), np.concatenate([o for _, o in parts])


def _nl_feasible_all(st: dict, nl_min: int) -> np.ndarray:
    inc = Incremental(st, nl_min)
    return np.concatenate([inc.nl_ok(ALL_X1[i:i + CHUNK], ALL_X2[i:i + CHUNK])
                           for i in range(0, len(ALL_X1), CHUNK)])


def _swap(s: np.ndarray, j: int) -> np.ndarray:
    t = s.copy()
    a, b = ALL_X1[j], ALL_X2[j]
    t[a], t[b] = t[b], t[a]
    return t


# ----------------------------------------------------------------------------
# Loop pemolesan (iterated local search, best-improvement pada seluruh tetangga swap)
# ----------------------------------------------------------------------------
def polish_sbox(sbox: np.ndarray, seed: int = 0, steps: int = 3000, nl_min: int = 104, kick: int = 3,
                p_side: float = 0.2, time_limit: float | None = None, progress=None) -> dict:
    """Poles satu S-box.

    Tiap langkah = 1 pemindaian seluruh 32.640 swap (kunci dihitung inkremental & exact), lalu:
      - ada swap layak yang memperbaiki -> ambil yang terbaik (best-improvement), verifikasi evaluasi penuh;
      - tidak ada -> optimum lokal (pasti, bukan perkiraan). Dengan peluang p_side ambil langkah menyamping
        (tier 1–4 sama); selain itu kembali ke best dan perturbasi 1..kick swap acak yang menjaga NL >= nl_min.
    """
    rng = np.random.default_rng(seed)
    s = np.asarray(sbox, dtype=np.int64).copy()
    assert sc.is_bijective(s)
    st = full_state(s)
    cur_key = polish_key(st)
    assert cur_key[2] <= 2 * (128 - nl_min), "input sudah di bawah nl_min"
    best_s, best_key, start_key = s.copy(), cur_key, cur_key
    history = [{"step": 0, "t": 0.0, "key": list(start_key)}]
    n_full, n_impr, n_side, n_kick, n_lo = 1, 0, 0, 0, 0
    t0 = time.perf_counter()
    step = 0
    for step in range(1, steps + 1):
        if time_limit and time.perf_counter() - t0 > time_limit:
            step -= 1
            break
        inc, K, ok = neighborhood(st, nl_min)
        feas = np.nonzero(ok)[0]
        j = _lexmin(K, feas) if len(feas) else None
        if j is not None and tuple(K[j]) < cur_key:
            cand = _swap(s, j)
            cst = full_state(cand)                               # verifikasi exact (dari nol)
            ckey = polish_key(cst)
            n_full += 1
            if ckey[0] > inc.du or ckey[2] > inc.wmax_allowed or not ckey < cur_key:
                raise AssertionError("kunci inkremental tidak konsisten dengan evaluasi penuh")
            s, st, cur_key = cand, cst, ckey
            if ckey < best_key:
                best_s, best_key = s.copy(), ckey
                n_impr += 1
                history.append({"step": step, "t": round(time.perf_counter() - t0, 2), "key": list(ckey)})
        else:
            n_lo += 1                                            # optimum lokal exact
            same = feas[(K[feas, :N_PRIMARY] == np.array(cur_key[:N_PRIMARY])).all(1)] if len(feas) else feas
            if len(same) and rng.random() < p_side:
                s = _swap(s, int(rng.choice(same)))
                st = full_state(s)
                n_full += 1
                n_side += 1
            else:
                s = best_s.copy()
                st = full_state(s)
                for _ in range(int(rng.integers(1, kick + 1))):
                    nl_ok = np.nonzero(_nl_feasible_all(st, nl_min))[0]   # DU boleh naik sementara
                    if not len(nl_ok):
                        break
                    s = _swap(s, int(rng.choice(nl_ok)))
                    st = full_state(s)
                    n_full += 1
                n_kick += 1
            cur_key = polish_key(st)
            if cur_key[2] > 2 * (128 - nl_min):
                raise AssertionError("perturbasi melanggar syarat NL")
        if progress and step % 20 == 0:
            frac = step / steps if not time_limit else max(step / steps, (time.perf_counter() - t0) / time_limit)
            progress(min(1.0, frac), f"langkah {step}: best DU={best_key[0]} #DU={best_key[1]} max|W|={best_key[2]}")
    elapsed = time.perf_counter() - t0
    assert sc.is_bijective(best_s)
    assert polish_key(full_state(best_s)) == best_key
    return {"start_key": list(start_key), "best_key": list(best_key), "best_sbox": best_s.astype(int).tolist(),
            "steps": step, "full_evals": n_full, "improvements": n_impr, "local_optima": n_lo,
            "sideways": n_side, "kicks": n_kick, "elapsed_s": elapsed, "history": history}


# ----------------------------------------------------------------------------
# Metrik lengkap (sebelum vs sesudah)
# ----------------------------------------------------------------------------
def algebraic_degrees(sbox: np.ndarray) -> np.ndarray:
    """Derajat aljabar 255 fungsi komponen b·S(x) lewat transformasi Möbius (ANF)."""
    s = np.asarray(sbox, dtype=np.int64)
    f = sc.PARITY[1:][:, s].astype(np.uint8)                       # (255, 256) truth table
    h = 1
    while h < 256:
        f = f.reshape(255, -1, 2 * h)
        f[:, :, h:] ^= f[:, :, :h]
        f = f.reshape(255, 256)
        h *= 2
    deg = np.where(f.astype(bool), sc.POPCOUNT[None, :], 0).max(axis=1)
    return deg


def full_metrics(sbox: np.ndarray) -> dict:
    s = np.asarray(sbox, dtype=np.int64)
    e = sc.evaluate_full(s)
    deg = algebraic_degrees(s)
    out = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in e.items() if not k.startswith("_")}
    out.update({
        "NL_per_bit": [int(v) for v in sc._nl_of_bool(sc.BITS[s].T)],
        "alg_degree_min_component": int(deg.min()),
        "alg_degree_coord": [int(v) for v in deg[sc.COORD_MASKS - 1]],
        "n_DDT_eq_DU": int((sc.ddt(s)[1:] == e["DU"]).sum()),
        "n_W_eq_max": int((np.abs(sc.walsh_spectrum_all(s)[1:]) == 2 * (128 - e["NL_comp"])).sum()),
    })
    return {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, np.integer) else v)
            for k, v in out.items()}


# ----------------------------------------------------------------------------
# Tahap akhir: hapus fixed point dengan translasi output S'(x) = S(x) ⊕ c
# ----------------------------------------------------------------------------
def remove_fixed_points(sbox: np.ndarray) -> tuple[np.ndarray, int]:
    """Pilih c sehingga fixed point + opposite fixed point dari S(x) ⊕ c minimum (c terkecil bila seri).

    Translasi output hanya XOR dengan konstanta, jadi DDT, |W| (NL komponen & per-bit, LAP), BIC-NL, SAC,
    BIC-SAC, dan derajat aljabar TIDAK berubah; yang berubah hanya fixed point. S(x) ⊕ c = x  <=>  S(x) ⊕ x = c.
    """
    s = np.asarray(sbox, dtype=np.int64)
    cnt = np.bincount(s ^ X256, minlength=256)
    score = cnt + cnt[X256 ^ 0xFF]                     # fixed + opposite fixed untuk tiap c
    c = int(np.argmin(score))                          # argmin mengambil c terkecil bila seri
    if score[0] == score[c]:
        c = 0
    return s ^ c, c
