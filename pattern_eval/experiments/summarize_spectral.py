#!/usr/bin/env python3
"""
spectral_discovery v2 JSONs -> two small CSVs in ~/results_summary. Stdlib
only (no torch/numpy), so it's safe to run directly on the login node.

  spectral_discovery_summary.csv    -- the handful of methods worth comparing
  spectral_discovery_ablations.csv  -- window-size sweep + lap heuristics

Both: macro means (mean of per-piece values) of mir_eval Est/Occ/3L P/R/F1,
plus mean patterns found per piece.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import csv, json, os

ROOT = _os.path.join(_P.ANALYSIS_OUT, "pattern_recognition/spectral_discovery/v2")
OUT = _P.RESULTS_SUMMARY
DATASETS = {"urpattern": "URPattern-26", "bps": "BPS-32"}
CKPTS = ("tismir", "weighted_padcrop")
LAP_EIG = "lag3|knn10|keig|minlen3"
LAP_K8 = "lag3|knn5|k8|minlen3"

MAIN = [  # (label, mode, key suffix)
    ("Fixed 5-note windows, Otsu + average linkage (baseline)", "combo", "5note|otsu"),
    ("Fixed 5-note windows, spectral (eigengap K)",             "win",   "5note|knn20|keig"),
    ("lap, eigengap K (fully unsupervised)",                    "combo", f"lap|{LAP_EIG}|none"),
    ("lap, K=8 (best setting on URPattern)",                    "combo", f"lap|{LAP_K8}|none"),
    ("lap, eigengap K + all heuristics",                        "combo", f"lap|{LAP_EIG}|all"),
    ("Union: 5-note baseline + lap (eigengap K)",               "combo", f"union|5note+{LAP_EIG}|none"),
    ("Union: 5-note baseline + lap (eigengap K, all heuristics)", "combo", f"union|5note+{LAP_EIG}|all"),
]
HEUR_LABELS = {
    "none": "none", "split": "split long runs", "droplargest": "drop largest cluster",
    "top3": "keep 3 most coherent", "top5": "keep 5 most coherent",
    "recur3": "need >=3 occurrences", "all": "split + drop largest + keep 5",
}
ABLATIONS = (
    [(f"Fixed {n}-note windows, Otsu", "win", f"{n}note|otsu") for n in (3, 4, 5, 6, 8, 10)]
    + [(f"Fixed {n}-note windows, spectral (eigengap K)", "win", f"{n}note|knn20|keig") for n in (3, 4, 5, 6, 8, 10)]
    + [(f"lap {name} | heuristic: {HEUR_LABELS[h]}", "combo", f"lap|{cfg}|{h}")
       for name, cfg in (("eigengap K", LAP_EIG), ("K=8", LAP_K8)) for h in HEUR_LABELS]
)
HEADER = ["Dataset", "Checkpoint", "Method",
          "Est P", "Est R", "Est F1", "Occ P", "Occ R", "Occ F1", "3L P", "3L R", "3L F1",
          "Patterns/piece", "Pieces"]
COLS = ["est_p", "est_r", "est_f", "occ_p", "occ_r", "occ_f", "tl_p", "tl_r", "tl_f"]


def load(ds, ck, mode):
    p = os.path.join(ROOT, f"{ds}_{ck}_{mode}", "spectral_discovery.json")
    return json.load(open(p)) if os.path.exists(p) else None


def write(path, rows_spec):
    n = 0
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        for ds, ds_name in DATASETS.items():
            for ck in CKPTS:
                cache = {m: load(ds, ck, m) for m in ("win", "combo")}
                for label, mode, suffix in rows_spec:
                    r = (cache[mode] or {}).get(f"{ck}|{mode}|{suffix}")
                    if r is None:
                        continue
                    w.writerow([ds_name, ck, label] + [f"{r[c]:.3f}" for c in COLS]
                               + [f"{r['n_patterns']:.1f}", r["n"]])
                    n += 1
    print(f"wrote {path} ({n} rows)")


if __name__ == "__main__":
    write(os.path.join(OUT, "spectral_discovery_summary.csv"), MAIN)
    write(os.path.join(OUT, "spectral_discovery_ablations.csv"), ABLATIONS)
