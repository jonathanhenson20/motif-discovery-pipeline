#!/usr/bin/env python3
"""
The report-style 26-piece battery (ARI / pairwise F1 / Gap / macro F1 +
Est/Occ/3L, via run_window_level, concatenated voice handling) for the
TISMIR-era checkpoints: tismir (no CL) | v24 (window CL) | v25 (+ note loss).

Same methodology as fixed_window_compare.py, which produced the numbers in
REU_report_v2's aggregate tables -- but at BOTH 1-beat (comparable to every
table in the report) and 5-note (the best window size found since; the report's
1-beat numbers are the worst-case setting, Occ 0.118 vs 0.344).

Writes per-piece reports, then aggregates them into one summary table.
"""
import sys, os, re, glob
import numpy as np
import torch
# same catastrophic thread-sync overhead as train_contrastive.py/novelty_curve_compare.py
# on small per-piece workloads at PyTorch's CPU default (one thread per core) --
# measured 2650x slowdown on a 64-core machine. Never set here before; the
# 0-reports-in-12-minutes stall on 2026-08-31 matches this exact bug.
torch.set_num_threads(int(os.environ.get("WL_NUM_THREADS", "1")))

sys.path.insert(0, "/home/jhenson3/transformations/pitch_transformations")
from urpattern_eval import load_model, load_pool
from urpattern_eval_concatenated import run_window_level
from qualifying_pieces import QUALIFYING_26

TISMIR_CFG = "/scratch/jhenson3/runs/4bar-2beat-rhythm-pitch-top20/config.yaml"
CKPTS = {
    "tismir": "/scratch/jhenson3/runs/4bar-2beat-rhythm-pitch-top20/epoch37-step357826-val_loss3.4517.ckpt",
    "v24":    "/home/jhenson3/contrastive/runs/40songs_1bar_v24_tismir_cpu/backbone_finetuned.ckpt",
    "v25":    "/home/jhenson3/contrastive/runs/40songs_1bar_v25_noteloss_cpu/backbone_finetuned.ckpt",
    "v26":    "/home/jhenson3/contrastive/runs/v26/backbone_finetuned.ckpt",  # note-unit windows + new augmentation pool
    "v27":    "/home/jhenson3/contrastive/runs/v27/backbone_finetuned.ckpt",  # 1-bar windows + new augmentation pool (vs v25)
}
OUT = os.environ.get("WL_OUT_DIR", os.getcwd())
WINDOWS = os.environ.get("WL_WINDOWS", "5note,1beat").split(",")
if os.environ.get("WL_CKPTS"):
    CKPTS = {k: CKPTS[k] for k in os.environ["WL_CKPTS"].split(",")}


def agg(pat):
    rows = {}
    for f in glob.glob(pat):
        t = open(f).read()
        g = lambda rx: (lambda m: float(m.group(1)) if m else None)(re.search(rx, t))
        rows[f] = dict(ari=g(r"ARI \(clusters vs true motifs\):\s*([+-][\d.]+)"),
                       map_=g(r"mAP \(embedding ranking, ARI replacement\):\s*([\d.]+)"),
                       mrr=g(r"MRR \(embedding ranking, ARI replacement\):\s*([\d.]+)"),
                       pw=g(r"Pairwise precision=[\d.]+ recall=[\d.]+ F1=([\d.]+)"),
                       gap=g(r"Gap:\s*([+-][\d.]+)"),
                       est=g(r"Establishment:.*?F=([\d.]+)"),
                       occ=g(r"Occurrence:.*?F=([\d.]+)"),
                       tl=g(r"Three-layer:.*?F=([\d.]+)"))
    return rows


def main():
    for name, ck in CKPTS.items():
        model = load_model(ck, TISMIR_CFG)
        pool = load_pool(ck)
        label = name + ("+attnpool" if pool is not None else "")
        for win in WINDOWS:
            d = os.path.join(OUT, f"{name}_{win}")
            os.makedirs(d, exist_ok=True)
            if win.endswith("note"):
                kw = dict(n_notes=int(win[:-4]))
            elif win.endswith("bar"):
                kw = dict(bar_len=int(win[:-3]))
            else:
                kw = dict(beat_len=float(win[:-4]))
            for piece in QUALIFYING_26:
                rp = os.path.join(d, f"{piece}_report.txt")
                if os.path.exists(rp):
                    continue                     # resumable
                try:
                    run_window_level(model, pool, piece, ckpt_label=label,
                                     report_path=rp, **kw)
                except Exception as e:
                    print(f"  !!! {piece} [{name}/{win}]: {type(e).__name__}: {e}", flush=True)
        del model

    print("\n" + "=" * 96)
    print("SUMMARY -- 26-piece means, concatenated voice handling")
    print("  (report-era reference, OLD backbone at 1-beat: pretrain ARI 0.28 / Occ 0.118)")
    print("=" * 96)
    print(f"{'ckpt':8} {'window':7} {'ARI':>7} {'mAP':>7} {'MRR':>7} {'pwF1':>7} {'Gap':>7} "
          f"{'Est':>7} {'Occ':>7} {'3L':>7} {'Occ>0':>7}")
    for name in CKPTS:
        for win in WINDOWS:
            rows = agg(os.path.join(OUT, f"{name}_{win}", "*_report.txt"))
            if not rows:
                continue
            def m(k):
                v = [r[k] for r in rows.values() if r[k] is not None]
                return float(np.mean(v)) if v else float("nan")
            occs = [r["occ"] for r in rows.values() if r["occ"] is not None]
            nz = sum(1 for x in occs if x > 0)
            print(f"{name:8} {win:7} {m('ari'):7.3f} {m('map_'):7.3f} {m('mrr'):7.3f} {m('pw'):7.3f} "
                  f"{m('gap'):+7.3f} {m('est'):7.3f} {m('occ'):7.3f} {m('tl'):7.3f}  {nz:3d}/{len(occs)}")


if __name__ == "__main__":
    main()
