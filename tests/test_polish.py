"""Test pemolesan: kunci inkremental = evaluasi penuh, syarat keras NL dijaga, S-box tetap bijektif."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import polish as P
import sbox_core as sc

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "best_sbox_mode2.json"
pytestmark = pytest.mark.skipif(not SRC.exists(), reason="results/best_sbox_mode2.json tidak ada")


def _start():
    return np.array(json.loads(SRC.read_text())["sbox"])


def test_incremental_keys_exact():
    s0 = _start()
    st = P.full_state(s0)
    inc = P.Incremental(st, 104)
    rng = np.random.default_rng(0)
    x1 = rng.integers(0, 256, 1500)
    x2 = (x1 + rng.integers(1, 256, 1500)) % 256
    K, ok = inc.keys(x1, x2)
    for i in range(len(x1)):
        c = s0.copy()
        c[x1[i]], c[x2[i]] = c[x2[i]], c[x1[i]]
        fk = P.polish_key(P.full_state(c))
        assert ok[i] == (fk[2] <= 48 and fk[0] <= inc.du)            # mask kelayakan exact
        if ok[i] and fk[0] == inc.du:
            assert np.allclose(np.array(fk, float), K[i], atol=1e-9)


def test_polish_keeps_constraints():
    out = P.polish_sbox(_start(), seed=0, steps=15)
    s = np.array(out["best_sbox"])
    e = sc.evaluate_full(s)
    assert sc.is_bijective(s) and e["NL_comp"] >= 104
    assert tuple(out["best_key"]) <= tuple(out["start_key"])


def test_final_sbox_if_present():
    f = ROOT / "results_polish" / "best_sbox_final.json"
    if not f.exists():
        pytest.skip("results_polish/ belum ada")
    s = np.array(json.loads(f.read_text())["sbox"])
    e = sc.evaluate_full(s)
    assert sc.is_bijective(s) and e["NL_comp"] >= 104


def test_algebraic_degree_known_values():
    # S-box AES: semua fungsi komponen berderajat 7
    aes = sc.construct_sbox(sc.rows_to_matrix(sc.K_AES_ROWS))
    assert P.algebraic_degrees(aes).min() == 7
    # permutasi affine (identitas): derajat 1
    assert P.algebraic_degrees(np.arange(256)).max() == 1
