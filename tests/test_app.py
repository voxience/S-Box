"""Semua menu aplikasi jalan tanpa error (streamlit.testing.v1.AppTest)."""
from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")
PAGES = [
    "1. Ringkasan & Reproduksi Paper",
    "2. Eksplorasi Affine Sirkulan (metode paper)",
    "3. Konstruksi S-box dengan Machine Learning",
    "4. Uji S-box Sendiri",
    "5. Mode 2 — Konstruksi Permutasi Berpandu ML",
    "6. Demo Teks (SPN-Sbox)",
    "7. Demo Gambar (SPN-Sbox)",
    "Tentang",
]


def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception
    return at


def test_menu_list_matches():
    at = _app()
    assert list(at.sidebar.radio[0].options) == PAGES


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page):
    at = _app()
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception, [e.message for e in at.exception]


@pytest.mark.parametrize("page", ["4. Uji S-box Sendiri", "6. Demo Teks (SPN-Sbox)", "7. Demo Gambar (SPN-Sbox)"])
def test_page_buttons(page):
    at = _app()
    at.sidebar.radio[0].set_value(page).run()
    for b in list(at.button):
        b.click().run()
        assert not at.exception, (b.label, [e.message for e in at.exception])
    assert not at.error, [e.value for e in at.error]
    if page.startswith(("6", "7")):
        assert any("✅" in s.value for s in at.success)
