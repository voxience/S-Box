"""
sbox_cipher.py
SPN-Sbox — cipher blok DEMONSTRASI berbasis S-box usulan (Mode 2). BUKAN cipher standar dan TIDAK untuk
dipakai di produksi; tujuannya hanya menguji perilaku S-box di dalam cipher yang strukturnya identik.

Tidak ada aritmetika GF(2^8) / polinomial irreducible di modul ini (termasuk tanpa MixColumns AES).
Semua operasi: substitusi tabel (S-box yang diberikan), XOR, rotasi bit, dan permutasi posisi byte.

Struktur (blok 128 bit, kunci 128 bit, default 10 ronde):
  ronde r = 1..R :  AddRoundKey(K_r) -> SubBytes(S) -> ShiftRows -> Difusi   (ronde R tanpa Difusi)
  akhir          :  AddRoundKey(K_{R+1})
State = 16 byte, dibaca sebagai matriks 4x4 per kolom (byte ke-(r + 4c) = baris r, kolom c).

Difusi (per kolom 4 byte b0..b3, indeks mod 4):  b_i' = b_i ⊕ rotl8(b_{i+1}, 1) ⊕ rotl8(b_{i+2}, 3)
  Linear atas GF(2) (hanya XOR & rotasi). Matriks binernya 32x32 berank 32 (invertible); inversnya
  dihitung dengan eliminasi Gauss biner. Branch number per byte = 4 (diuji di tests/).
  Implementasi cepat: 4 tabel 256-entri (uint32) berisi citra tiap byte di bawah peta linear itu,
  hasil kolom = XOR keempat entri. Tabel invers dibangun dengan cara yang sama dari matriks invers.

Key schedule (tanpa GF(2^8)): 44 word 32-bit, w[i] = w[i-4] ⊕ t, dengan t = w[i-1], dan setiap i % 4 == 0:
  t = SubWord(RotWord(t)) ⊕ (i/4 di byte pertama)   — konstanta ronde = penghitung biasa.

Semua fungsi inti tervektorisasi untuk "lane" (L, dimensi pertama) yang masing-masing boleh punya S-box,
kunci, dan IV berbeda — dipakai untuk membandingkan banyak S-box / banyak percobaan sekaligus.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

BLOCK = 16
ROT = (1, 3)                   # konstanta rotasi difusi (k1, k2)
NAME = "SPN-Sbox (cipher demo berbasis S-box usulan)"

# ShiftRows: baris r digeser kiri r posisi -> new[r + 4c] = old[r + 4((c + r) % 4)]
SHIFT = np.empty(16, dtype=np.int64)
for _c in range(4):
    for _r in range(4):
        SHIFT[_r + 4 * _c] = _r + 4 * ((_c + _r) % 4)
INV_SHIFT = np.argsort(SHIFT)


# ----------------------------------------------------------------------------
# Lapisan difusi linear atas GF(2): matriks, invers, tabel
# ----------------------------------------------------------------------------
def rotl8(v, k: int):
    return ((v << k) | (v >> (8 - k))) & 0xFF if k % 8 else v


def diffusion_matrix(rot: tuple[int, int] = ROT) -> np.ndarray:
    """Matriks biner 32x32: bit (8*i + j) = bit j dari byte i dalam satu kolom."""
    M = np.zeros((32, 32), dtype=np.uint8)
    for i in range(4):
        for bit in range(8):
            M[8 * i + bit, 8 * i + bit] ^= 1
            for off, k in zip((1, 2), rot):
                src = (i + off) % 4
                M[8 * i + bit, 8 * src + (bit - k) % 8] ^= 1     # rotl: bit keluaran j <- bit masukan j-k
    return M


def gf2_rank(M: np.ndarray) -> int:
    A = M.copy() % 2
    r = 0
    for c in range(A.shape[1]):
        piv = next((i for i in range(r, A.shape[0]) if A[i, c]), None)
        if piv is None:
            continue
        A[[r, piv]] = A[[piv, r]]
        for i in range(A.shape[0]):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        r += 1
    return r


def gf2_inverse(M: np.ndarray) -> np.ndarray:
    """Invers matriks biner (eliminasi Gauss-Jordan atas GF(2) = hanya XOR baris)."""
    n = M.shape[0]
    A = np.concatenate([M % 2, np.eye(n, dtype=np.uint8)], axis=1)
    for c in range(n):
        piv = next((i for i in range(c, n) if A[i, c]), None)
        if piv is None:
            raise ValueError("matriks tidak invertible")
        A[[c, piv]] = A[[piv, c]]
        for i in range(n):
            if i != c and A[i, c]:
                A[i] ^= A[c]
    return A[:, n:].copy()


def _tables(M: np.ndarray) -> np.ndarray:
    """T[i, v] = citra (uint32) kolom yang hanya byte ke-i bernilai v."""
    T = np.zeros((4, 256), dtype=np.uint32)
    v = np.arange(256)
    vbits = (v[:, None] >> np.arange(8)) & 1                       # (256, 8)
    w = (1 << np.arange(32, dtype=np.uint64)).astype(np.uint64)
    for i in range(4):
        X = np.zeros((256, 32), dtype=np.int64)
        X[:, 8 * i:8 * i + 8] = vbits
        Y = (X @ M.T.astype(np.int64)) % 2
        T[i] = (Y.astype(np.uint64) * w).sum(axis=1).astype(np.uint32)
    return T


DIFF_M = diffusion_matrix()
DIFF_MINV = gf2_inverse(DIFF_M)
T_FWD = _tables(DIFF_M)
T_INV = _tables(DIFF_MINV)


def _linear(state: np.ndarray, T: np.ndarray) -> np.ndarray:
    """Terapkan peta linear per kolom ke state (..., 16)."""
    cols = state.reshape(*state.shape[:-1], 4, 4)                  # (..., kolom, baris)
    out = T[0][cols[..., 0]] ^ T[1][cols[..., 1]] ^ T[2][cols[..., 2]] ^ T[3][cols[..., 3]]
    res = (out[..., None] >> np.array([0, 8, 16, 24], dtype=np.uint32)) & 0xFF
    return res.astype(np.uint8).reshape(state.shape)


def diffuse(state: np.ndarray) -> np.ndarray:
    return _linear(state, T_FWD)


def inv_diffuse(state: np.ndarray) -> np.ndarray:
    return _linear(state, T_INV)


def diffuse_reference(col: list[int]) -> list[int]:
    """Definisi langsung b_i' = b_i ⊕ rotl(b_{i+1}, k1) ⊕ rotl(b_{i+2}, k2) (untuk test)."""
    k1, k2 = ROT
    return [col[i] ^ rotl8(col[(i + 1) % 4], k1) ^ rotl8(col[(i + 2) % 4], k2) for i in range(4)]


# ----------------------------------------------------------------------------
# S-box & key schedule
# ----------------------------------------------------------------------------
def check_sbox(sbox) -> np.ndarray:
    s = np.asarray(sbox, dtype=np.int64)
    if s.shape != (256,) or len(np.unique(s)) != 256 or s.min() < 0 or s.max() > 255:
        raise ValueError("S-box harus permutasi 256 nilai 0..255 (bijektif)")
    return s.astype(np.uint8)


def inverse_sbox(sbox) -> np.ndarray:
    s = check_sbox(sbox)
    inv = np.empty(256, dtype=np.uint8)
    inv[s] = np.arange(256, dtype=np.uint8)
    return inv


def expand_keys(sboxes: np.ndarray, keys: np.ndarray, rounds: int = 10) -> np.ndarray:
    """sboxes (L, 256), keys (L, 16) -> round keys (L, rounds+1, 16)."""
    L = keys.shape[0]
    nw = 4 * (rounds + 1)
    w = np.zeros((L, nw, 4), dtype=np.uint8)
    w[:, :4] = keys.reshape(L, 4, 4)
    lane = np.arange(L)[:, None]
    for i in range(4, nw):
        t = w[:, i - 1].copy()
        if i % 4 == 0:
            t = sboxes[lane, np.roll(t, -1, axis=1)]                  # SubWord(RotWord(t))
            t[:, 0] ^= np.uint8((i // 4) & 0xFF)                       # konstanta ronde = penghitung
        w[:, i] = w[:, i - 4] ^ t
    return w.reshape(L, rounds + 1, 16)


# ----------------------------------------------------------------------------
# Enkripsi / dekripsi blok (tervektorisasi atas lane & blok)
# ----------------------------------------------------------------------------
def _sub(state: np.ndarray, tables: np.ndarray) -> np.ndarray:
    """SubBytes per lane: state (L, ..., 16), tables (L, 256)."""
    L = state.shape[0]
    flat = state.reshape(L, -1)
    return np.take_along_axis(tables, flat.astype(np.int64), axis=1).astype(np.uint8).reshape(state.shape)


def encrypt_blocks(blocks: np.ndarray, sboxes: np.ndarray, rk: np.ndarray) -> np.ndarray:
    """blocks (L, N, 16) -> (L, N, 16). Jumlah ronde = jumlah round key - 1."""
    R = rk.shape[1] - 1
    s = blocks
    for r in range(R):
        s = s ^ rk[:, None, r]
        s = _sub(s, sboxes)
        s = s[..., SHIFT]
        if r < R - 1:
            s = diffuse(s)
    return s ^ rk[:, None, R]


def decrypt_blocks(blocks: np.ndarray, inv_sboxes: np.ndarray, rk: np.ndarray) -> np.ndarray:
    R = rk.shape[1] - 1
    s = blocks ^ rk[:, None, R]
    for r in range(R - 1, -1, -1):
        if r < R - 1:
            s = inv_diffuse(s)
        s = s[..., INV_SHIFT]
        s = _sub(s, inv_sboxes)
        s = s ^ rk[:, None, r]
    return s


# ----------------------------------------------------------------------------
# Padding & mode operasi
# ----------------------------------------------------------------------------
def pkcs7_pad(data: bytes) -> bytes:
    n = BLOCK - len(data) % BLOCK
    return data + bytes([n]) * n


def pkcs7_unpad(data: bytes) -> bytes:
    if not data or len(data) % BLOCK:
        raise ValueError("panjang data tidak kelipatan 16")
    n = data[-1]
    if not 1 <= n <= BLOCK or data[-n:] != bytes([n]) * n:
        raise ValueError("padding PKCS#7 tidak valid (kunci/S-box salah?)")
    return data[:-n]


def encrypt_many(datas: np.ndarray, sboxes: np.ndarray, keys: np.ndarray, mode: str = "CBC",
                 ivs: np.ndarray | None = None, rounds: int = 10, progress=None) -> np.ndarray:
    """Enkripsi L pesan sama panjang (kelipatan 16, tanpa padding) sekaligus.
    datas (L, nbytes), sboxes (L, 256), keys (L, 16), ivs (L, 16) untuk CBC."""
    L = datas.shape[0]
    sboxes = np.asarray(sboxes, dtype=np.uint8)
    rk = expand_keys(sboxes, np.asarray(keys, dtype=np.uint8), rounds)
    blocks = np.asarray(datas, dtype=np.uint8).reshape(L, -1, BLOCK)
    if mode == "ECB":
        return encrypt_blocks(blocks, sboxes, rk).reshape(L, -1)
    if mode != "CBC":
        raise ValueError(mode)
    out = np.empty_like(blocks)
    prev = np.asarray(ivs, dtype=np.uint8)[:, None]
    n = blocks.shape[1]
    step = max(1, n // 50)
    for i in range(n):                                     # CBC enkripsi berurutan antar blok
        prev = encrypt_blocks(blocks[:, i:i + 1] ^ prev, sboxes, rk)
        out[:, i:i + 1] = prev
        if progress and i % step == 0:
            progress(i / n)
    return out.reshape(L, -1)


def decrypt_many(datas: np.ndarray, sboxes: np.ndarray, keys: np.ndarray, mode: str = "CBC",
                 ivs: np.ndarray | None = None, rounds: int = 10) -> np.ndarray:
    L = datas.shape[0]
    sboxes = np.asarray(sboxes, dtype=np.uint8)
    inv = np.stack([inverse_sbox(s) for s in sboxes])
    rk = expand_keys(sboxes, np.asarray(keys, dtype=np.uint8), rounds)
    blocks = np.asarray(datas, dtype=np.uint8).reshape(L, -1, BLOCK)
    plain = decrypt_blocks(blocks, inv, rk)                # CBC dekripsi paralel antar blok
    if mode == "CBC":
        prev = np.concatenate([np.asarray(ivs, dtype=np.uint8)[:, None], blocks[:, :-1]], axis=1)
        plain = plain ^ prev
    elif mode != "ECB":
        raise ValueError(mode)
    return plain.reshape(L, -1)


def encrypt(plaintext: bytes, sbox, key: bytes, mode: str = "CBC", iv: bytes | None = None,
            rounds: int = 10) -> bytes:
    """Enkripsi satu pesan dengan PKCS#7. Mode CBC: IV acak (os.urandom) bila tidak diberikan;
    hasil = IV || ciphertext."""
    s = check_sbox(sbox)
    if len(key) != 16:
        raise ValueError("kunci harus 16 byte")
    data = np.frombuffer(pkcs7_pad(plaintext), dtype=np.uint8)[None]
    k = np.frombuffer(key, dtype=np.uint8)[None]
    if mode == "CBC":
        iv = os.urandom(16) if iv is None else iv
        ct = encrypt_many(data, s[None], k, "CBC", np.frombuffer(iv, dtype=np.uint8)[None], rounds)
        return iv + ct.tobytes()
    return encrypt_many(data, s[None], k, "ECB", rounds=rounds).tobytes()


def decrypt(ciphertext: bytes, sbox, key: bytes, mode: str = "CBC", rounds: int = 10) -> bytes:
    s = check_sbox(sbox)
    k = np.frombuffer(key, dtype=np.uint8)[None]
    if mode == "CBC":
        iv, ciphertext = ciphertext[:16], ciphertext[16:]
        pt = decrypt_many(np.frombuffer(ciphertext, dtype=np.uint8)[None], s[None], k, "CBC",
                          np.frombuffer(iv, dtype=np.uint8)[None], rounds)
    else:
        pt = decrypt_many(np.frombuffer(ciphertext, dtype=np.uint8)[None], s[None], k, "ECB", rounds=rounds)
    return pkcs7_unpad(pt.tobytes())


def key_from_passphrase(text: str) -> bytes:
    """16 byte pertama SHA-256(passphrase)."""
    return hashlib.sha256(text.encode("utf-8")).digest()[:16]


# ----------------------------------------------------------------------------
# Uji avalanche (dipakai demo)
# ----------------------------------------------------------------------------
def _bitdiff(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.unpackbits(a ^ b, axis=-1).sum(axis=-1)


def avalanche(sbox, trials: int = 200, rounds: int = 10, seed: int = 0) -> dict:
    """Rata-rata % bit ciphertext (1 blok) yang berubah jika 1 bit plaintext / 1 bit kunci dibalik."""
    rng = np.random.default_rng(seed)
    s = check_sbox(sbox)
    keys = rng.integers(0, 256, (trials, 16), dtype=np.uint8)
    pts = rng.integers(0, 256, (trials, 16), dtype=np.uint8)
    bit = rng.integers(0, 128, trials)
    flip = np.zeros((trials, 16), dtype=np.uint8)
    flip[np.arange(trials), bit // 8] = (1 << (bit % 8)).astype(np.uint8)
    S = np.repeat(s[None], trials, axis=0)
    rk = expand_keys(S, keys, rounds)
    rk2 = expand_keys(S, keys ^ flip, rounds)
    c0 = encrypt_blocks(pts[:, None], S, rk)[:, 0]
    c_pt = encrypt_blocks((pts ^ flip)[:, None], S, rk)[:, 0]
    c_key = encrypt_blocks(pts[:, None], S, rk2)[:, 0]
    dp, dk = _bitdiff(c0, c_pt) / 128, _bitdiff(c0, c_key) / 128
    return {"plaintext_mean": float(dp.mean()), "plaintext_std": float(dp.std()),
            "key_mean": float(dk.mean()), "key_std": float(dk.std()), "trials": trials, "rounds": rounds}
