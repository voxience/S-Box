"""
run_polish.py
Tahap pemolesan (post-processing) S-box Mode 2 NL komponen 104 — anggaran TERPISAH dari perbandingan
anggaran-sama A/B/C/D di run_experiment.py. Angka di sini jangan dicampur dengan tabel A/B/C/D.

Input: S-box terbaik tiap run (best_sbox) dari results/ dan results_b*/ yang NL komponennya >= --nl-min.
  --inputs per-seed  (default) untuk tiap seed, 1 S-box input terbaik (kunci pemolesan) dari seed itu
  --inputs all       semua S-box berbeda yang memenuhi syarat
Tahap akhir (setelah pencarian): translasi output S'(x) = S(x) ⊕ c untuk menghapus fixed point &
opposite fixed point. Hanya XOR konstanta, jadi DDT, |W|, NL, LAP, BIC, SAC, BIC-SAC & derajat aljabar
tidak berubah (diverifikasi di finalize()). --refinalize menerapkan ulang tahap ini pada hasil yang ada.

Hasil:
  <out>/polish_results.json    sebelum vs sesudah untuk tiap input + statistik pencarian
  <out>/best_sbox_final.json   S-box final terbaik + semua metriknya

Contoh:
  python run_polish.py --seeds 0 1 2 3 4 --steps 1800 --jobs 8          # ±22 menit di i7-1360P
  python run_polish.py --seeds 0 --steps 200 --jobs 1 --out /tmp/cek     # cek cepat
  python run_polish.py --refinalize                                      # ulang tahap akhir saja
  python run_polish.py --refinalize --final-seed 1                       # S-box final dari seed 1
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import glob
import json
import platform
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import polish as P
import sbox_core as sc

ROOT = Path(__file__).parent


def collect_inputs(nl_min: int, folders: list[str]) -> list[dict]:
    """Semua S-box berbeda dengan NL komponen >= nl_min dari mode2_results.json di folder-folder ini."""
    seen: dict[tuple, dict] = {}
    for folder in folders:
        f = ROOT / folder / "mode2_results.json"
        if not f.exists():
            continue
        for r in json.loads(f.read_text())["runs"]:
            if r["best"]["NL_comp"] < nl_min:
                continue
            t = tuple(int(v) for v in r["best_sbox"])
            item = seen.setdefault(t, {"sbox": list(t), "sources": []})
            item["sources"].append({"folder": folder, "seed": r["seed"], "method": r["method"]})
    out = list(seen.values())
    for it in out:
        it["key"] = list(P.polish_key(P.full_state(np.array(it["sbox"]))))
    out.sort(key=lambda it: tuple(it["key"]))
    return out


def run_one(job: dict) -> dict:
    res = P.polish_sbox(np.array(job["sbox"]), seed=job["seed"], steps=job["steps"], nl_min=job["nl_min"],
                        kick=job["kick"], p_side=job["p_side"], time_limit=job["time_limit"])
    res["input_id"] = job["input_id"]
    res["seed"] = job["seed"]
    return res


NOTE = ("Post-processing dengan anggaran terpisah; BUKAN bagian perbandingan anggaran-sama A/B/C/D. "
        "Tanpa GF(2^8)/polinomial; operator = swap, tahap akhir = translasi output S(x) xor c.")
INVARIANT = ("NL_comp", "NL_coord", "BIC-NL", "DU", "LAP", "SAC", "BIC-SAC", "SAC_maxdev",
             "alg_degree_min_component", "n_DDT_eq_DU", "n_W_eq_max")


def finalize(entries: list[dict], nl_min: int, final_seed: int | None = None) -> dict:
    """Terapkan translasi output penghapus fixed point ke hasil pencarian tiap entri; kembalikan entri terbaik."""
    for e in entries:
        s_search = np.array(e["sbox_after_search"])
        t, c = P.remove_fixed_points(s_search)
        m_search, m_final = P.full_metrics(s_search), P.full_metrics(t)
        for k in INVARIANT:
            assert m_search[k] == m_final[k], f"translasi mengubah {k}"
        assert m_final["bijective"] and m_final["NL_comp"] >= nl_min
        e.update({"translation_c": c, "sbox_after": t.astype(int).tolist(), "metrics_after": m_final,
                  "metrics_after_search": m_search, "key_after": list(P.polish_key(P.full_state(t)))})
    if final_seed is not None:
        pick = [e for e in entries if e["seed"] == final_seed]
        if not pick:
            raise SystemExit(f"seed {final_seed} tidak ada di hasil pemolesan")
        return pick[0]
    return min(entries, key=lambda e: tuple(e["key_after"]))


def write_outputs(out: Path, res: dict, best: dict) -> None:
    out.mkdir(exist_ok=True)
    (out / "polish_results.json").write_text(json.dumps(res, indent=1))
    (out / "best_sbox_final.json").write_text(json.dumps(
        {"seed": best["seed"], "input_sources": best["input_sources"], "key_names": P.KEY_NAMES,
         "selection": ("dipilih manual (--final-seed)" if res["config"].get("final_seed") is not None
                       else "terbaik leksikografis"),
         "key": best["key_after"], "translation_c": best["translation_c"], "sbox": best["sbox_after"],
         "metrics": best["metrics_after"], "metrics_before_polish": best["metrics_before"]}, indent=1))
    cols = ["NL_comp", "NL_coord", "BIC-NL", "DU", "n_DDT_eq_DU", "LAP", "SAC", "BIC-SAC", "SV", "fixed_points",
            "opposite_fixed_points", "alg_degree_min_component"]
    for e in res["entries"]:
        b, f = e["metrics_before"], e["metrics_after"]
        print(f"  seed {e['seed']}: " + "  ".join(
            f"{c}={b[c]:.4g}→{f[c]:.4g}" if isinstance(b[c], float) else f"{c}={b[c]}→{f[c]}" for c in cols)
            + f"  (c={e['translation_c']})")
    print(f"S-box final: seed {best['seed']} -> NL={best['metrics_after']['NL_comp']}, "
          f"DU={best['metrics_after']['DU']}, LAP={best['metrics_after']['LAP']:.4f}, "
          f"fixed={best['metrics_after']['fixed_points']}/{best['metrics_after']['opposite_fixed_points']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--inputs", choices=["per-seed", "all"], default="per-seed")
    ap.add_argument("--steps", type=int, default=1800, help="langkah per job (1 langkah = pindai 32.640 swap)")
    ap.add_argument("--time-limit", type=float, default=None, help="batas detik per job (opsional)")
    ap.add_argument("--nl-min", type=int, default=104, help="syarat keras NL komponen")
    ap.add_argument("--kick", type=int, default=3, help="maks swap perturbasi saat optimum lokal")
    ap.add_argument("--p-side", type=float, default=0.2, help="peluang langkah menyamping di optimum lokal")
    ap.add_argument("--folders", nargs="+", default=None,
                    help="folder sumber (default: results dan semua results_b*)")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--out", default="results_polish")
    ap.add_argument("--final-seed", type=int, default=None,
                    help="pilih S-box final dari seed ini (default: terbaik leksikografis)")
    ap.add_argument("--refinalize", action="store_true",
                    help="tanpa pencarian: terapkan ulang tahap akhir pada <out>/polish_results.json")
    a = ap.parse_args()

    out = Path(a.out)
    if out.resolve() == (ROOT / "results").resolve():
        raise SystemExit("Jangan menulis ke results/ (hasil resmi). Pakai folder lain.")
    if a.refinalize:
        res = json.loads((out / "polish_results.json").read_text())
        for e in res["entries"]:
            e.setdefault("sbox_after_search", e["sbox_after"])
            e.setdefault("key_after_search", e["key_after"])
        best = finalize(res["entries"], res["config"]["nl_min"], a.final_seed)
        res["config"]["final_seed"] = a.final_seed
        res["meta"]["finalized"] = time.strftime("%Y-%m-%d %H:%M:%S")
        res["meta"]["note"] = NOTE
        write_outputs(out, res, best)
        return
    folders = a.folders or ["results"] + sorted(Path(p).name for p in glob.glob(str(ROOT / "results_b*")))
    inputs = collect_inputs(a.nl_min, folders)
    if not inputs:
        raise SystemExit(f"Tidak ada S-box dengan NL komponen >= {a.nl_min} di {folders}")
    for i, it in enumerate(inputs):
        it["input_id"] = i

    if a.inputs == "all":
        chosen = [(it, a.seeds[i % len(a.seeds)]) for i, it in enumerate(inputs)]
    else:
        chosen = []
        for seed in a.seeds:
            cands = [it for it in inputs if any(src["seed"] == seed for src in it["sources"])]
            if cands:
                chosen.append((cands[0], seed))           # inputs sudah terurut: [0] = kunci terbaik
            else:
                print(f"seed {seed}: tidak ada S-box NL >= {a.nl_min}, dilewati")
    jobs = [{"sbox": it["sbox"], "input_id": it["input_id"], "seed": seed, "steps": a.steps,
             "nl_min": a.nl_min, "kick": a.kick, "p_side": a.p_side, "time_limit": a.time_limit}
            for it, seed in chosen]
    print(f"{len(inputs)} S-box NL >= {a.nl_min} tersedia dari {folders}; {len(jobs)} job, "
          f"{a.steps} langkah/job, {a.jobs} proses paralel")

    t0 = time.time()
    results = []
    with ProcessPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(run_one, j) for j in jobs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            k0, k1 = r["start_key"], r["best_key"]
            print(f"[{len(results)}/{len(jobs)}] seed {r['seed']} input #{r['input_id']}: "
                  f"DU {k0[0]}→{k1[0]} (#DU {k0[1]}→{k1[1]}), max|W| {k0[2]}→{k1[2]}, "
                  f"fixed {k0[6]}→{k1[6]} · {r['steps']} langkah, {r['local_optima']} optimum lokal, "
                  f"{r['elapsed_s']:.0f}s", flush=True)
    results.sort(key=lambda r: r["seed"])

    by_id = {it["input_id"]: it for it in inputs}
    entries = []
    for r in results:
        src = by_id[r["input_id"]]
        entries.append({
            "seed": r["seed"], "input_id": r["input_id"], "input_sources": src["sources"],
            "sbox_before": src["sbox"], "sbox_after_search": r["best_sbox"],
            "metrics_before": P.full_metrics(np.array(src["sbox"])),
            "key_names": P.KEY_NAMES, "key_before": r["start_key"], "key_after_search": r["best_key"],
            "search": {k: r[k] for k in ("steps", "full_evals", "improvements", "local_optima", "sideways",
                                         "kicks", "elapsed_s")},
            "history": r["history"],
        })
    best = finalize(entries, a.nl_min, a.final_seed)
    meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": time.time() - t0,
            "python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
            "jobs": a.jobs, "note": NOTE}
    print(f"\nSelesai dalam {time.time() - t0:.0f}s.")
    write_outputs(out, {"meta": meta, "config": {**vars(a), "folders": folders}, "n_inputs_available": len(inputs),
                        "entries": entries}, best)


if __name__ == "__main__":
    main()
