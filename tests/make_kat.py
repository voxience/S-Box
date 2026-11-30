"""Buat known-answer test (KAT) internal SPN-Sbox dari S-box final Mode 2.

    python tests/make_kat.py            # memakai results_polish/best_sbox_final.json

KAT menyimpan S-box-nya sendiri, jadi tetap valid walau hasil pemolesan diganti nanti. Jalankan ulang
HANYA jika perubahan cipher memang disengaja.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import sbox_cipher as C  # noqa: E402

src = ROOT / "results_polish" / "best_sbox_final.json"
sbox = json.loads(src.read_text())["sbox"]
vectors = []
for mode, rounds, key, iv, pt in [
    ("ECB", 10, "000102030405060708090a0b0c0d0e0f", None, "00112233445566778899aabbccddeeff"),
    ("ECB", 10, "00000000000000000000000000000000", None, "00000000000000000000000000000000"),
    ("ECB", 4, "2b7e151628aed2a6abf7158809cf4f3c", None, "6bc1bee22e409f96e93d7e117393172a"),
    ("CBC", 10, "000102030405060708090a0b0c0d0e0f", "0f0e0d0c0b0a09080706050403020100",
     b"SPN-Sbox: cipher demo berbasis S-box usulan".hex()),
    ("CBC", 10, "ffffffffffffffffffffffffffffffff", "00000000000000000000000000000000", ""),
]:
    ct = C.encrypt(bytes.fromhex(pt), sbox, bytes.fromhex(key), mode,
                   iv=bytes.fromhex(iv) if iv else None, rounds=rounds)
    vectors.append({"mode": mode, "rounds": rounds, "key": key, "iv": iv, "plaintext": pt, "ciphertext": ct.hex()})
out = Path(__file__).with_name("kat_sbox_cipher.json")
out.write_text(json.dumps({"source": str(src.relative_to(ROOT)), "cipher": C.NAME, "sbox": sbox,
                           "vectors": vectors}, indent=1))
print(f"{len(vectors)} vektor -> {out}")
