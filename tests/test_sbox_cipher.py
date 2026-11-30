"""Test cipher demo SPN-Sbox: round-trip, lapisan difusi, known-answer test (KAT) internal."""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pytest

import sbox_cipher as C

ROOT = Path(__file__).resolve().parents[1]
KAT_FILE = Path(__file__).with_name("kat_sbox_cipher.json")


def _sboxes() -> dict[str, np.ndarray]:
    import sbox_core as sc  # pembanding berbasis polynomial (hanya di test, bukan di sbox_cipher.py)

    out = {"identitas": np.arange(256), "acak": np.random.default_rng(7).permutation(256),
           "AES (pembanding polynomial)": sc.construct_sbox(sc.rows_to_matrix(sc.K_AES_ROWS)),
           "S-box44 (pembanding polynomial)": sc.construct_sbox(sc.rows_to_matrix(sc.K44_ROWS))}
    for name, f in (("Mode 2 (results/)", ROOT / "results" / "best_sbox_mode2.json"),
                    ("Mode 2 final (results_polish/)", ROOT / "results_polish" / "best_sbox_final.json")):
        if f.exists():
            out[name] = np.array(json.loads(f.read_text())["sbox"])
    return out


SBOXES = _sboxes()


@pytest.mark.parametrize("name", list(SBOXES))
@pytest.mark.parametrize("mode", ["ECB", "CBC"])
def test_roundtrip(name, mode):
    rng = np.random.default_rng(0)
    s = SBOXES[name]
    for n in (0, 1, 15, 16, 17, 31, 32, 100, 1000):
        key = bytes(rng.integers(0, 256, 16, dtype=np.uint8))
        pt = bytes(rng.integers(0, 256, n, dtype=np.uint8))
        ct = C.encrypt(pt, s, key, mode)
        assert len(ct) == (n // 16 + 1) * 16 + (16 if mode == "CBC" else 0)
        assert C.decrypt(ct, s, key, mode) == pt


@pytest.mark.parametrize("rounds", [1, 2, 4, 10])
def test_roundtrip_reduced_rounds(rounds):
    s = SBOXES["acak"]
    pt = b"ronde dikurangi tetap harus bisa didekripsi"
    for mode in ("ECB", "CBC"):
        assert C.decrypt(C.encrypt(pt, s, bytes(range(16)), mode, rounds=rounds), s, bytes(range(16)),
                         mode, rounds=rounds) == pt


def test_batch_matches_single():
    rng = np.random.default_rng(3)
    S = np.stack([SBOXES["acak"], SBOXES["identitas"]]).astype(np.uint8)
    data = rng.integers(0, 256, (2, 64), dtype=np.uint8)
    keys = rng.integers(0, 256, (2, 16), dtype=np.uint8)
    ivs = rng.integers(0, 256, (2, 16), dtype=np.uint8)
    ct = C.encrypt_many(data, S, keys, "CBC", ivs)
    for i in range(2):
        single = C.encrypt(data[i].tobytes(), S[i], keys[i].tobytes(), "CBC", iv=ivs[i].tobytes())
        assert single[16:16 + 64] == ct[i].tobytes()
    assert np.array_equal(C.decrypt_many(ct, S, keys, "CBC", ivs), data)


def test_wrong_key_fails_or_differs():
    s = SBOXES["acak"]
    ct = C.encrypt(b"rahasia", s, bytes(16), "ECB")
    try:
        assert C.decrypt(ct, s, bytes([1] + [0] * 15), "ECB") != b"rahasia"
    except ValueError:
        pass                                               # padding tidak valid juga hasil yang benar


def test_invalid_sbox_rejected():
    with pytest.raises(ValueError):
        C.encrypt(b"x", np.zeros(256, dtype=int), bytes(16))


# ----------------------------------------------------------------------------
# Lapisan difusi
# ----------------------------------------------------------------------------
def test_diffusion_invertible_rank32():
    assert C.gf2_rank(C.DIFF_M) == 32
    eye = (C.DIFF_M.astype(np.int64) @ C.DIFF_MINV.astype(np.int64)) % 2
    assert np.array_equal(eye, np.eye(32, dtype=np.int64))


def test_diffusion_tables_match_definition():
    rng = np.random.default_rng(0)
    st = rng.integers(0, 256, (500, 16), dtype=np.uint8)
    d = C.diffuse(st)
    for row, out in zip(st, d):
        for c in range(4):
            assert C.diffuse_reference([int(v) for v in row[4 * c:4 * c + 4]]) == [int(v) for v in out[4 * c:4 * c + 4]]
    assert np.array_equal(C.inv_diffuse(d), st)
    assert np.array_equal(C.diffuse(C.inv_diffuse(st)), st)


def _active(v):  # jumlah byte aktif per kolom 32-bit (bit vector)
    return v.reshape(-1, 4, 8).any(axis=2).sum(axis=1)


def test_diffusion_branch_number_is_4():
    """Branch number diferensial per byte = min(wt(x) + wt(Mx)), x != 0. Semua x dengan <= 2 byte aktif
    (untuk M dan M^-1) cukup untuk membuktikan nilai <= 5."""
    vals = np.arange(1, 256)
    vb = (vals[:, None] >> np.arange(8)) & 1
    X = []
    for i in range(4):
        v = np.zeros((255, 32), dtype=np.int64)
        v[:, 8 * i:8 * i + 8] = vb
        X.append(v)
    for i, j in itertools.combinations(range(4), 2):
        a, b = np.meshgrid(np.arange(255), np.arange(255))
        v = np.zeros((255 * 255, 32), dtype=np.int64)
        v[:, 8 * i:8 * i + 8] = vb[a.ravel()]
        v[:, 8 * j:8 * j + 8] = vb[b.ravel()]
        X.append(v)
    X = np.vstack(X)
    bn = min(int((_active(X) + _active((X @ M.T.astype(np.int64)) % 2)).min()) for M in (C.DIFF_M, C.DIFF_MINV))
    assert bn == 4


def test_shiftrows_is_permutation():
    assert sorted(C.SHIFT.tolist()) == list(range(16))
    assert np.array_equal(C.SHIFT[C.INV_SHIFT], np.arange(16))


# ----------------------------------------------------------------------------
# Known-answer test internal (mendeteksi perubahan tak sengaja pada cipher)
# ----------------------------------------------------------------------------
@pytest.mark.skipif(not KAT_FILE.exists(), reason="KAT belum dibuat (python tests/make_kat.py)")
def test_known_answers():
    kat = json.loads(KAT_FILE.read_text())
    s = np.array(kat["sbox"])
    for v in kat["vectors"]:
        key, pt = bytes.fromhex(v["key"]), bytes.fromhex(v["plaintext"])
        iv = bytes.fromhex(v["iv"]) if v["iv"] else None
        ct = C.encrypt(pt, s, key, v["mode"], iv=iv, rounds=v["rounds"])
        assert ct.hex() == v["ciphertext"], v
        assert C.decrypt(ct, s, key, v["mode"], rounds=v["rounds"]) == pt


def test_avalanche_full_rounds_near_half():
    r = C.avalanche(SBOXES["acak"], trials=300, rounds=10)
    assert 0.47 < r["plaintext_mean"] < 0.53 and 0.47 < r["key_mean"] < 0.53
