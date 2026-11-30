"""
Test anti-polynomial: jalur KONSTRUKSI S-box usulan (Mode 2 + pemolesan) dan cipher demo SPN-Sbox tidak boleh
memakai aritmetika GF(2^8) / polinomial irreducible.

Cakupan:
  - ml_permutation.py, run_experiment.py tidak dipindai token karena run_experiment.py sengaja membangun S-box
    AES & S-box44 sebagai PEMBANDING (berlabel "berbasis polynomial"), bukan sebagai bagian metode usulan.
    Sebagai gantinya, jalur konstruksinya diuji secara perilaku (test_construction_runs_without_gf).
  - sbox_core.py dikecualikan: modul ini memang berisi GF(2^8) untuk Mode 1 (reproduksi paper) dan pembanding.
  - aes_custom.py tidak ada: sesuai revisi spesifikasi, cipher demo memakai SPN-Sbox (sbox_cipher.py) tanpa
    MixColumns AES.
"""
from __future__ import annotations

import io
import tokenize
from pathlib import Path

import numpy as np
import pytest

import sbox_core as sc

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ["ml_permutation.py", "polish.py", "run_polish.py", "sbox_cipher.py"]
FORBIDDEN_NAMES = {"gf_mul", "gf_inverse_table", "INV_TABLE", "IRREDUCIBLE_POLY", "xtime", "mix_columns",
                   "MixColumns", "mixcolumns", "inv_mix_columns", "construct_sbox", "K_AES_ROWS", "K44_ROWS"}
FORBIDDEN_HEX = {0x11B, 0x1B}            # polinomial AES (dan bentuk tereduksinya) sebagai literal heksadesimal


def _code_tokens(path: Path):
    """Token NAME & NUMBER saja (komentar & docstring tidak ikut diperiksa)."""
    for tok in tokenize.generate_tokens(io.StringIO(path.read_text()).readline):
        if tok.type in (tokenize.NAME, tokenize.NUMBER):
            yield tok


@pytest.mark.parametrize("fname", SCANNED)
def test_no_gf_identifiers(fname):
    bad = [(t.string, t.start[0]) for t in _code_tokens(ROOT / fname)
           if t.type == tokenize.NAME and t.string in FORBIDDEN_NAMES]
    assert not bad, f"{fname} memakai identifier GF(2^8)/AES terlarang: {bad}"


@pytest.mark.parametrize("fname", SCANNED)
def test_no_polynomial_literals(fname):
    bad = []
    for t in _code_tokens(ROOT / fname):
        if t.type == tokenize.NUMBER and t.string.lower().startswith("0x") and int(t.string, 16) in FORBIDDEN_HEX:
            bad.append((t.string, t.start[0]))
    assert not bad, f"{fname} memuat literal polinomial: {bad}"


def test_no_aes_custom_module():
    assert not (ROOT / "aes_custom.py").exists(), "cipher demo harus SPN-Sbox, bukan AES dengan MixColumns"


class _Forbidden:
    def __getitem__(self, _):
        raise AssertionError("INV_TABLE GF(2^8) dipakai di jalur konstruksi!")

    def __array__(self, *a, **k):
        raise AssertionError("INV_TABLE GF(2^8) dipakai di jalur konstruksi!")


def _boom(*_a, **_k):
    raise AssertionError("fungsi GF(2^8)/affine dipakai di jalur konstruksi!")


@pytest.fixture
def no_gf(monkeypatch):
    monkeypatch.setattr(sc, "gf_mul", _boom)
    monkeypatch.setattr(sc, "gf_inverse_table", _boom)
    monkeypatch.setattr(sc, "construct_sbox", _boom)
    monkeypatch.setattr(sc, "INV_TABLE", _Forbidden())


def test_construction_runs_without_gf(no_gf):
    """Mode 2 (hill-climbing + ML) & pemolesan tetap jalan walau semua fungsi GF(2^8) dimatikan."""
    import ml_permutation as mp
    import polish

    res = mp.run_hill_climb(budget=250, seed=0, guide="ml", model_name="Ridge Regression", warmup=50,
                            n_cand=200)
    s = np.array(res["best_sbox"])
    assert sc.is_bijective(s)
    # pemolesan butuh input NL >= nl_min; pakai syarat longgar agar bisa diuji dari S-box hasil singkat ini
    nl = sc.evaluate_full(s)["NL_comp"]
    out = polish.polish_sbox(s, seed=0, steps=2, nl_min=nl)
    assert sc.is_bijective(np.array(out["best_sbox"]))


def test_cipher_runs_without_gf(no_gf):
    import sbox_cipher as C

    s = np.random.default_rng(1).permutation(256)
    ct = C.encrypt(b"tanpa GF(2^8)", s, bytes(16), "CBC")
    assert C.decrypt(ct, s, bytes(16), "CBC") == b"tanpa GF(2^8)"
