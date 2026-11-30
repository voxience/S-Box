"""
demo_ui.py
Halaman Streamlit "6. Demo Teks" dan "7. Demo Gambar" — enkripsi dengan SPN-Sbox (sbox_cipher.py),
cipher DEMONSTRASI berbasis S-box usulan. Struktur cipher identik untuk semua S-box; yang berbeda hanya S-box,
sehingga perbedaan hasil benar-benar berasal dari S-box.
"""
from __future__ import annotations

import base64
import io
import json
import time
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageDraw

import ml_permutation as mp
import sbox_cipher as C
import sbox_core as sc

ROOT = Path(__file__).parent
FINAL_FILE = ROOT / "results_polish" / "best_sbox_final.json"
MODE2_FILE = ROOT / "results" / "best_sbox_mode2.json"
RESULTS_FILE = ROOT / "results" / "mode2_results.json"

DISCLAIMER = (f"**{C.NAME}** adalah cipher **demonstrasi** untuk menguji perilaku S-box — bukan cipher standar "
              "dan **tidak untuk dipakai di produksi**. Strukturnya SPN 10 ronde, blok & kunci 128 bit: "
              "AddRoundKey → SubBytes (S-box pilihan) → ShiftRows → difusi linear XOR-rotasi "
              "$b_i' = b_i \\oplus \\mathrm{rotl}(b_{i+1},1) \\oplus \\mathrm{rotl}(b_{i+2},3)$ "
              "(ronde terakhir tanpa difusi). **Tanpa aritmetika GF(2⁸) / polinomial irreducible**, termasuk "
              "tanpa MixColumns AES. Lapisan difusi invertible (rank 32 di GF(2)), branch number per byte = 4.")
POLY_TAG = " — pembanding berbasis polynomial"
INTERPRETATION = (
    "**Cara membaca hasil ini (jujur):** avalanche, entropi, korelasi, NPCR, dan UACI mengukur seberapa baik cipher "
    "*mengacak* data. Pada uji ini semua S-box bijektif yang layak (NL 98–112) memberi angka yang praktis sama, "
    "bahkan pada ronde sedikit — perbedaannya di dalam derau statistik. Yang berbeda jelas hanya S-box identitas "
    "(tanpa substitusi), yang membuat cipher menjadi linear. Keunggulan NL dan DU sebuah S-box berpengaruh pada "
    "ketahanan terhadap **kriptanalisis linear & diferensial** (berapa banyak pasangan plaintext/ciphertext yang "
    "dibutuhkan penyerang), dan itu tidak terlihat dari statistik di atas. Jadi demo ini menunjukkan bahwa S-box "
    "usulan *berfungsi dengan benar* di dalam cipher, bukan bahwa ia lebih kuat dari S-box lain.")


# ----------------------------------------------------------------------------
# Daftar S-box
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _load(path: str, mtime: float) -> dict:
    return json.loads(Path(path).read_text())


def _json(path: Path) -> dict | None:
    return _load(str(path), path.stat().st_mtime) if path.exists() else None


def sbox_catalog() -> dict[str, np.ndarray]:
    """Nama -> S-box. Urutan: usulan, tanpa polynomial lain, pembanding polynomial, kontrol."""
    cat: dict[str, np.ndarray] = {}
    fin = _json(FINAL_FILE)
    if fin:
        cat["S-box final Mode 2 (setelah pemolesan)"] = np.array(fin["sbox"])
    m2 = _json(MODE2_FILE)
    if m2:
        cat["S-box Mode 2 (ML, sebelum pemolesan)"] = np.array(m2["sbox"])
    res = _json(RESULTS_FILE)
    if res:
        for prefix, label in (("A.", "Random search (terbaik)"), ("B.", "Hill-climbing tanpa ML (terbaik)")):
            rs = [r for r in res["runs"] if r["method"].startswith(prefix)]
            if rs:
                cat[label] = np.array(min(rs, key=lambda r: mp.lex_key(r["best"]))["best_sbox"])
    cat["AES" + POLY_TAG] = sc.construct_sbox(sc.rows_to_matrix(sc.K_AES_ROWS)).astype(np.int64)
    cat["S-box44 (paper)" + POLY_TAG] = sc.construct_sbox(sc.rows_to_matrix(sc.K44_ROWS)).astype(np.int64)
    cat["Identitas (kontrol: tanpa substitusi)"] = np.arange(256)
    return cat


@st.cache_data(show_spinner=False)
def _sbox_metrics(sbox_t: tuple) -> dict:
    e = sc.evaluate_full(np.array(sbox_t))
    return {"NL komponen": e["NL_comp"], "DU": e["DU"], "LAP": round(e["LAP"], 4)}


def _key_input(prefix: str) -> bytes | None:
    kind = st.radio("Bentuk kunci", ["Passphrase (di-hash SHA-256 → 16 byte)", "Hex 32 digit", "Teks tepat 16 karakter"],
                    horizontal=True, key=f"{prefix}_kind")
    if kind.startswith("Passphrase"):
        return C.key_from_passphrase(st.text_input("Passphrase", "kunci rahasia demo", key=f"{prefix}_pp"))
    if kind.startswith("Hex"):
        h = st.text_input("Kunci (hex)", "000102030405060708090a0b0c0d0e0f", key=f"{prefix}_hex").strip()
        try:
            k = bytes.fromhex(h)
        except ValueError:
            k = b""
        if len(k) != 16:
            st.error("Kunci hex harus tepat 32 digit heksadesimal (16 byte).")
            return None
        return k
    t = st.text_input("Kunci (16 karakter ASCII)", "KunciDemo16Bytes", key=f"{prefix}_txt")
    k = t.encode("utf-8")
    if len(k) != 16:
        st.error(f"Kunci teks harus tepat 16 byte (sekarang {len(k)}).")
        return None
    return k


# ----------------------------------------------------------------------------
# Avalanche
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def _avalanche_table(names: tuple, sboxes: tuple, trials: int, rounds_list: tuple) -> pd.DataFrame:
    rows = []
    for name, s in zip(names, sboxes):
        for R in rounds_list:
            a = C.avalanche(np.array(s), trials=trials, rounds=R, seed=R)
            rows.append({"S-box": name, "Ronde": R, "Avalanche plaintext": a["plaintext_mean"],
                         "std plaintext": a["plaintext_std"], "Avalanche kunci": a["key_mean"],
                         "std kunci": a["key_std"]})
    return pd.DataFrame(rows)


def _rounds_chart(df: pd.DataFrame, ycol: str, title: str, ideal: float | None = None, fmt: str = ".1%"):
    sel = alt.selection_point(fields=["S-box"], bind="legend")
    base = alt.Chart(df).encode(
        x=alt.X("Ronde:O", title="Jumlah ronde"),
        y=alt.Y(f"{ycol}:Q", title=ycol, axis=alt.Axis(format=fmt)),
        color=alt.Color("S-box:N", legend=alt.Legend(orient="bottom", columns=2, labelLimit=320)),
        opacity=alt.condition(sel, alt.value(1), alt.value(0.15)),
        tooltip=["S-box", "Ronde", alt.Tooltip(f"{ycol}:Q", format=fmt)])
    ch = base.mark_line(point=True).add_params(sel)
    if ideal is not None:
        ch = ch + alt.Chart(pd.DataFrame({"y": [ideal]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
    return ch.properties(height=320, title=title)


# ----------------------------------------------------------------------------
# Demo teks
# ----------------------------------------------------------------------------
def render_text() -> None:
    st.title("Demo Teks — enkripsi dengan S-box usulan")
    st.info(DISCLAIMER)
    cat = sbox_catalog()
    c1, c2, c3 = st.columns([3, 1, 1])
    name = c1.selectbox("S-box", list(cat), key="txt_sbox")
    mode = c2.radio("Mode", ["CBC", "ECB"], key="txt_mode")
    rounds = c3.number_input("Ronde", 1, 10, 10, key="txt_rounds",
                             help="10 = cipher penuh. Ronde sedikit dipakai untuk melihat peran S-box.")
    if POLY_TAG in name:
        st.caption("⚠️ S-box ini dibangun dari invers GF(2⁸) (polinomial irreducible) — hanya sebagai pembanding. "
                   "Cipher-nya sendiri tetap SPN-Sbox tanpa GF(2⁸).")
    m = _sbox_metrics(tuple(int(v) for v in cat[name]))
    st.caption(f"S-box terpilih: NL komponen {m['NL komponen']}, DU {m['DU']}, LAP {m['LAP']}")
    key = _key_input("txt")
    text = st.text_area("Plaintext", "Konstruksi S-box tanpa polinomial irreducible, diuji dalam cipher SPN.",
                        height=100, key="txt_pt")
    if key is not None and st.button("🔒 Enkripsi & dekripsi", type="primary"):
        ct = C.encrypt(text.encode("utf-8"), cat[name], key, mode, rounds=int(rounds))
        pt = C.decrypt(ct, cat[name], key, mode, rounds=int(rounds)).decode("utf-8")
        st.session_state["txt_out"] = (name, mode, int(rounds), key, ct, pt, text)
    out = st.session_state.get("txt_out")
    if out:
        name_o, mode_o, rounds_o, key_o, ct, pt, text_o = out
        st.markdown(f"**Hasil** ({name_o}, {mode_o}, {rounds_o} ronde) · kunci = `{key_o.hex()}`")
        if mode_o == "CBC":
            st.markdown(f"IV (acak, 16 byte pertama keluaran): `{ct[:16].hex()}`")
        st.text_area("Ciphertext (hex)", ct.hex(), height=90, key="txt_ct_hex")
        st.text_area("Ciphertext (base64)", base64.b64encode(ct).decode(), height=70, key="txt_ct_b64")
        st.text_area("Hasil dekripsi", pt, height=70, key="txt_dec")
        (st.success if pt == text_o else st.error)("Dekripsi " + ("cocok dengan plaintext ✅" if pt == text_o
                                                                  else "TIDAK cocok ❌"))

    st.subheader("Uji avalanche — perbandingan antar S-box")
    st.markdown("Balik **1 bit plaintext** atau **1 bit kunci** (posisi acak), hitung % bit ciphertext (1 blok) "
                "yang berubah. Ideal ±50%. Pada 10 ronde semua S-box yang layak terlihat ≈ 50%; perbedaan kualitas "
                "S-box lebih terlihat pada **ronde sedikit**.")
    c1, c2 = st.columns(2)
    trials = c1.slider("Jumlah percobaan acak per titik", 100, 2000, 500, 100, key="av_trials")
    picks = c2.multiselect("S-box yang dibandingkan", list(cat), default=list(cat), key="av_picks")
    if st.button("📈 Jalankan uji avalanche", disabled=not picks):
        t0 = time.time()
        with st.spinner("Menghitung avalanche untuk ronde 1–6 dan 10..."):
            df = _avalanche_table(tuple(picks), tuple(tuple(int(v) for v in cat[p]) for p in picks), int(trials),
                                  (1, 2, 3, 4, 5, 6, 10))
        st.session_state["av_df"] = (df, time.time() - t0)
    if "av_df" in st.session_state:
        df, dt = st.session_state["av_df"]
        full = df[df["Ronde"] == 10].copy()
        show = pd.DataFrame({
            "S-box": full["S-box"],
            "Avalanche plaintext (10 ronde)": [f"{m:.2%} ± {s:.2%}" for m, s in zip(full["Avalanche plaintext"], full["std plaintext"])],
            "Avalanche kunci (10 ronde)": [f"{m:.2%} ± {s:.2%}" for m, s in zip(full["Avalanche kunci"], full["std kunci"])],
            "Plaintext @3 ronde": [f"{v:.2%}" for v in df[df["Ronde"] == 3]["Avalanche plaintext"]],
            "Kunci @2 ronde": [f"{v:.2%}" for v in df[df["Ronde"] == 2]["Avalanche kunci"]],
        })
        st.dataframe(show, hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.altair_chart(_rounds_chart(df, "Avalanche plaintext", "Avalanche 1 bit plaintext vs ronde", 0.5),
                        width="stretch")
        c2.altair_chart(_rounds_chart(df, "Avalanche kunci", "Avalanche 1 bit kunci vs ronde", 0.5),
                        width="stretch")
        st.caption(f"Selesai dalam {dt:.1f} s. Garis putus-putus = ideal 50%. S-box identitas (kontrol) menunjukkan "
                   "apa yang terjadi tanpa substitusi nonlinear: difusi linear saja tidak cukup.")
        st.warning(INTERPRETATION)


# ----------------------------------------------------------------------------
# Demo gambar
# ----------------------------------------------------------------------------
def sample_image(kind: str, size: int = 256) -> Image.Image:
    """Gambar contoh prosedural (tanpa file eksternal)."""
    y, x = np.mgrid[0:size, 0:size] / (size - 1)
    if kind == "Papan catur":
        n = 8
        g = (((x * n).astype(int) + (y * n).astype(int)) % 2) * 200 + 30
        arr = np.stack([g, g, g], -1)
    else:
        r = (255 * x).astype(np.uint8)
        gch = (255 * y).astype(np.uint8)
        b = (255 * (1 - x) * (1 - y)).astype(np.uint8)
        arr = np.stack([r, gch, b], -1)
    img = Image.fromarray(arr.astype(np.uint8), "RGB")
    d = ImageDraw.Draw(img)
    s = size / 256
    if kind != "Papan catur":
        d.ellipse([40 * s, 40 * s, 150 * s, 150 * s], fill=(250, 250, 250))
        d.rectangle([130 * s, 120 * s, 220 * s, 210 * s], fill=(20, 20, 20))
        d.polygon([(30 * s, 230 * s), (110 * s, 160 * s), (120 * s, 240 * s)], fill=(255, 200, 0))
    d.text((60 * s, 100 * s), "S-BOX", fill=(255, 0, 0))
    return img


def _prepare(img: Image.Image, gray: bool, max_side: int = 256) -> np.ndarray:
    img = img.convert("L" if gray else "RGB")
    img.thumbnail((max_side, max_side))
    return np.asarray(img, dtype=np.uint8)


def _pad16(flat: np.ndarray) -> np.ndarray:
    n = (-len(flat)) % 16
    return np.concatenate([flat, np.zeros(n, dtype=np.uint8)]) if n else flat


def entropy(a: np.ndarray) -> float:
    p = np.bincount(a.ravel(), minlength=256) / a.size
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


def correlations(a: np.ndarray) -> dict:
    """Korelasi piksel bertetangga (horizontal, vertikal, diagonal), rata-rata atas kanal."""
    img = a if a.ndim == 3 else a[..., None]
    out = {"H": [], "V": [], "D": []}
    for ch in range(img.shape[2]):
        m = img[..., ch].astype(np.float64)
        for k, (p, q) in {"H": (m[:, :-1], m[:, 1:]), "V": (m[:-1], m[1:]), "D": (m[:-1, :-1], m[1:, 1:])}.items():
            p, q = p.ravel(), q.ravel()
            out[k].append(0.0 if p.std() == 0 or q.std() == 0 else float(np.corrcoef(p, q)[0, 1]))
    return {k: float(np.mean(v)) for k, v in out.items()}


def npcr_uaci(c1: np.ndarray, c2: np.ndarray) -> tuple[float, float]:
    d = c1.astype(np.int64) - c2.astype(np.int64)
    return float((d != 0).mean()), float(np.abs(d).mean() / 255)


def _encrypt_lanes(arrs: list[np.ndarray], sboxes: list[np.ndarray], key: bytes, iv: bytes, mode: str,
                   rounds: int, progress=None) -> list[np.ndarray]:
    """Enkripsi beberapa gambar sama ukuran sekaligus (satu lane per gambar/S-box)."""
    shape, n = arrs[0].shape, arrs[0].size
    data = np.stack([_pad16(a.ravel()) for a in arrs])
    L = len(arrs)
    keys = np.repeat(np.frombuffer(key, dtype=np.uint8)[None], L, 0)
    ivs = np.repeat(np.frombuffer(iv, dtype=np.uint8)[None], L, 0)
    ct = C.encrypt_many(data, np.stack(sboxes).astype(np.uint8), keys, mode, ivs, rounds, progress)
    return [c[:n].reshape(shape) for c in ct]


def _pixel_index(choice: str, shape, seed: int = 0) -> tuple:
    h, w = shape[:2]
    if choice.startswith("Pertama"):
        return (0, 0)
    if choice.startswith("Tengah"):
        return (h // 2, w // 2)
    r = np.random.default_rng(seed)
    return (int(r.integers(h)), int(r.integers(w)))


def _flip_pixel(a: np.ndarray, pos: tuple) -> np.ndarray:
    b = a.copy()
    b[pos] = b[pos] ^ 1                                        # ubah 1 bit pada 1 piksel (semua kanal)
    return b


def _hist_chart(orig: np.ndarray, enc: np.ndarray):
    df = pd.concat([
        pd.DataFrame({"Nilai piksel": np.arange(256), "Jumlah": np.bincount(orig.ravel(), minlength=256), "Gambar": "Asli"}),
        pd.DataFrame({"Nilai piksel": np.arange(256), "Jumlah": np.bincount(enc.ravel(), minlength=256), "Gambar": "Terenkripsi"}),
    ])
    return alt.Chart(df).mark_bar(opacity=0.8).encode(
        x=alt.X("Nilai piksel:Q", bin=alt.Bin(step=4)), y=alt.Y("sum(Jumlah):Q", title="Jumlah"),
        color="Gambar:N", row=alt.Row("Gambar:N", title=None)).properties(height=140)


def render_image() -> None:
    st.title("Demo Gambar — enkripsi citra dengan S-box usulan")
    st.info(DISCLAIMER)
    cat = sbox_catalog()
    c1, c2 = st.columns([2, 3])
    with c1:
        src = st.radio("Sumber gambar", ["Contoh: gradien + bentuk", "Contoh: papan catur", "Unggah"], key="img_src")
        up = st.file_uploader("Gambar (PNG/JPG)", type=["png", "jpg", "jpeg"], key="img_up") if src == "Unggah" else None
        gray = st.toggle("Grayscale (lebih cepat)", True, key="img_gray")
        size = st.select_slider("Ukuran maksimum sisi", [64, 128, 192, 256], 256, key="img_size")
    with c2:
        name = st.selectbox("S-box", list(cat), key="img_sbox")
        rounds = st.number_input("Ronde", 1, 10, 10, key="img_rounds")
        key = _key_input("img")
        pix = st.radio("Piksel yang diubah untuk NPCR/UACI", ["Pertama (0,0)", "Tengah", "Acak"], horizontal=True,
                       key="img_pix", help="Pada CBC perubahan hanya menyebar ke blok SETELAH piksel itu; "
                                           "pada ECB hanya 1 blok yang berubah.")
    if src == "Unggah":
        if up is None:
            st.info("Unggah gambar terlebih dahulu.")
            return
        base_img = Image.open(up)
    else:
        base_img = sample_image("Papan catur" if "catur" in src else "Gradien", 256)
    arr = _prepare(base_img, gray, size)
    if key is None:
        return
    iv = C.key_from_passphrase("iv-demo-" + key.hex())     # IV tetap per kunci agar hasil bisa diulang
    pos = _pixel_index(pix, arr.shape)
    st.caption(f"Ukuran gambar {arr.shape[1]}×{arr.shape[0]}{'' if gray else '×3'} = {arr.size:,} byte "
               f"= {int(np.ceil(arr.size / 16)):,} blok. IV CBC = `{iv.hex()}` (diturunkan dari kunci agar demo bisa "
               "diulang; di praktik IV harus acak).")

    if st.button("🔒 Enkripsi gambar", type="primary"):
        prog = st.progress(0.0, "Enkripsi CBC (berurutan antar blok)...")
        t0 = time.time()
        s = cat[name]
        e_cbc, e_cbc2 = _encrypt_lanes([arr, _flip_pixel(arr, pos)], [s, s], key, iv, "CBC", int(rounds),
                                       lambda p: prog.progress(min(1.0, p), "Enkripsi CBC..."))
        e_ecb, e_ecb2 = _encrypt_lanes([arr, _flip_pixel(arr, pos)], [s, s], key, iv, "ECB", int(rounds))
        n = arr.size
        dec = C.decrypt_many(_pad16(e_cbc.ravel())[None], np.asarray(s, dtype=np.uint8)[None],
                             np.frombuffer(key, dtype=np.uint8)[None], "CBC",
                             np.frombuffer(iv, dtype=np.uint8)[None], int(rounds))
        prog.empty()
        st.session_state["img_out"] = {"arr": arr, "cbc": e_cbc, "cbc2": e_cbc2, "ecb": e_ecb, "ecb2": e_ecb2,
                                       "dec": dec[0, :n].reshape(arr.shape), "name": name, "rounds": int(rounds),
                                       "time": time.time() - t0, "pos": pos}
    out = st.session_state.get("img_out")
    if out and out["arr"].shape == arr.shape:
        cols = st.columns(4)
        for col, (title, im) in zip(cols, [("Asli", out["arr"]), ("ECB", out["ecb"]), ("CBC", out["cbc"]),
                                           ("Dekripsi CBC", out["dec"])]):
            col.image(im, caption=title, width="stretch", clamp=True)
        ok = np.array_equal(out["dec"], out["arr"])
        (st.success if ok else st.error)(f"{out['name']}, {out['rounds']} ronde, {out['time']:.1f} s · dekripsi "
                                         + ("identik dengan gambar asli ✅" if ok else "TIDAK identik ❌"))
        rows = []
        for label, im, im2 in [("Asli", out["arr"], None), ("ECB", out["ecb"], out["ecb2"]),
                               ("CBC", out["cbc"], out["cbc2"])]:
            cr = correlations(im)
            row = {"Gambar": label, "Entropi (ideal 8)": round(entropy(im), 4), "Korelasi H": round(cr["H"], 4),
                   "Korelasi V": round(cr["V"], 4), "Korelasi D": round(cr["D"], 4)}
            if im2 is not None:
                npcr, uaci = npcr_uaci(im, im2)
                row.update({"NPCR (ideal 99,61%)": f"{npcr:.2%}", "UACI (ideal 33,46%)": f"{uaci:.2%}"})
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(f"NPCR/UACI: gambar kedua sama dengan asli kecuali 1 bit pada piksel {out['pos']}. "
                   "ECB mengenkripsi blok secara terpisah sehingga pola gambar bisa tetap terlihat dan perubahan "
                   "1 piksel hanya mengubah 1 blok. CBC menyebarkan perubahan ke semua blok sesudahnya.")
        st.altair_chart(_hist_chart(out["arr"], out["cbc"]), width="stretch")

    st.subheader("Perbandingan antar S-box (struktur cipher identik)")
    st.markdown("Gambar yang sama dienkripsi dengan setiap S-box (mode CBC). Ronde 1–4 ditambahkan karena pada "
                "ronde penuh semua S-box cenderung terlihat sama bagusnya.")
    c1, c2 = st.columns(2)
    picks = c1.multiselect("S-box", list(cat), default=list(cat), key="cmp_picks")
    cmp_size = c2.select_slider("Ukuran gambar untuk perbandingan", [64, 96, 128], 128, key="cmp_size")
    if st.button("📊 Bandingkan S-box", disabled=not picks):
        small = _prepare(base_img, True, cmp_size)
        pos2 = _pixel_index(pix, small.shape)
        small2 = _flip_pixel(small, pos2)
        rows = []
        prog = st.progress(0.0, "Menyiapkan...")
        rlist = [1, 2, 3, 4, 10]
        t0 = time.time()
        for i, R in enumerate(rlist):
            sb = [cat[p] for p in picks]
            enc = _encrypt_lanes([small] * len(picks) + [small2] * len(picks), sb + sb, key, iv, "CBC", R,
                                 lambda p, i=i: prog.progress(min(1.0, (i + p) / len(rlist)),
                                                              f"{R} ronde: enkripsi {len(picks) * 2} lane..."))
            for j, p in enumerate(picks):
                c1_, c2_ = enc[j], enc[j + len(picks)]
                cr = correlations(c1_)
                npcr, uaci = npcr_uaci(c1_, c2_)
                rows.append({"S-box": p, "Ronde": R, "Entropi": entropy(c1_),
                             "|Korelasi| rata-rata": float(np.mean(np.abs([cr["H"], cr["V"], cr["D"]]))),
                             "NPCR": npcr, "UACI": uaci})
        prog.empty()
        st.session_state["cmp_df"] = (pd.DataFrame(rows), time.time() - t0, small.shape, pos2)
    if "cmp_df" in st.session_state:
        df, dt, shp, pos2 = st.session_state["cmp_df"]
        full = df[df["Ronde"] == 10]
        st.dataframe(pd.DataFrame({
            "S-box": full["S-box"], "Entropi (10 ronde)": full["Entropi"].round(4),
            "|Korelasi| (10 ronde)": full["|Korelasi| rata-rata"].round(4),
            "NPCR (10 ronde)": [f"{v:.2%}" for v in full["NPCR"]], "UACI (10 ronde)": [f"{v:.2%}" for v in full["UACI"]],
            "Entropi @1 ronde": df[df["Ronde"] == 1]["Entropi"].round(4).values,
            "|Korelasi| @1 ronde": df[df["Ronde"] == 1]["|Korelasi| rata-rata"].round(4).values,
        }), hide_index=True, width="stretch")
        c1, c2 = st.columns(2)
        c1.altair_chart(_rounds_chart(df, "Entropi", "Entropi ciphertext vs ronde (ideal 8)", 8.0, ".3f"),
                        width="stretch")
        c2.altair_chart(_rounds_chart(df, "|Korelasi| rata-rata", "|Korelasi piksel| vs ronde (ideal 0)", 0.0, ".3f"),
                        width="stretch")
        c1.altair_chart(_rounds_chart(df, "NPCR", "NPCR vs ronde (ideal 99,61%)", 0.9961), width="stretch")
        c2.altair_chart(_rounds_chart(df, "UACI", "UACI vs ronde (ideal 33,46%)", 0.3346), width="stretch")
        st.caption(f"Gambar grayscale {shp[1]}×{shp[0]}, mode CBC, piksel diubah di {pos2}. Selesai dalam {dt:.1f} s.")
        st.warning(INTERPRETATION)
