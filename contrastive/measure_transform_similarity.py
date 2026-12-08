#!/usr/bin/env python3
"""
measure_transform_similarity.py

Measures, for a given PRETRAINED (not contrastively fine-tuned) PatternGraph
backbone, the mean anchor-vs-positive cosine similarity produced by EACH
named transform in dataset.TRANSFORMS, over a sample of real training
windows. Output: a {transform_name: mean_cosine_sim} JSON table.

Why: flat InfoNCE (the current recipe) treats every transform's positive as
equally-must-be-pulled-together, but the pretrained backbone's embedding
space already treats transforms very differently (e.g. identity/retrograde-
family transforms land close; rt_aug/rt_dim/elaboration land far). Forcing
full invariance onto transforms the backbone (and arguably the music) treats
as genuinely different may be fighting useful existing structure rather than
sharpening it -- this table is the first step toward a transform-aware
("hierarchical") loss weight instead of one flat target for everything (see
--transform-weight-table in train_contrastive.py / TRANSFORM_CL_WEIGHT in
dataset.py).

Usage:
    python measure_transform_similarity.py \
        --pretrain-dir /gpfs/fs2/scratch/jhenson3/local_eval_bundle/checkpoints/RL_h10v10 \
        --out weights_rl_h10v10.json
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

# train_contrastive MUST be imported before dataset: dataset.py inserts
# PITCH_CODE at sys.path[0] as a side effect of its own import, and that
# directory happens to contain an unrelated stale train_contrastive.py from
# a different project -- importing train_contrastive first (while sys.path
# still has this script's own directory ahead of PITCH_CODE) resolves the
# real ~/contrastive/train_contrastive.py instead (confirmed: job 31542543
# loaded /home/jhenson3/transformations/pitch_transformations/
# pitch_transformations/train_contrastive.py by accident with the other order).
from train_contrastive import load_backbone, resolve_jsonl, DATASETS
import dataset as D


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pretrain-dir", type=Path, default=None,
                    help="see train_contrastive.py's load_backbone -- None = hardcoded tismir default.")
    ap.add_argument("--edge-k-top-override", type=int, default=None)
    ap.add_argument("--datasets", type=str, default=",".join(DATASETS),
                    help="comma-separated dataset names to sample windows from.")
    ap.add_argument("--max-songs-per-dataset", type=int, default=15)
    ap.add_argument("--n-notes-choices", type=str, default="3,4,5,6,7")
    ap.add_argument("--n-windows", type=int, default=400,
                    help="total windows sampled (across all datasets) that every transform is tried on.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    n_notes_choices = tuple(int(x) for x in args.n_notes_choices.split(","))

    backbone = load_backbone(pretrain_dir=args.pretrain_dir,
                             edge_k_top_override=args.edge_k_top_override)
    backbone.eval()

    windows = []
    for ds_idx, ds in enumerate(args.datasets.split(",")):
        path = resolve_jsonl(ds)
        if not path.exists():
            print(f"[warn] {path} not found, skipping {ds}")
            continue
        wins = D.extract_note_windows(path, n_notes_choices=n_notes_choices,
                                      dataset_name=ds, max_songs=args.max_songs_per_dataset,
                                      seed=args.seed + ds_idx)
        windows.extend(wins)
        print(f"  {ds}: {len(wins)} windows")
    rng = random.Random(args.seed)
    rng.shuffle(windows)
    windows = windows[:args.n_windows]
    print(f"[measure] sampling {len(windows)} windows, {len(D.TRANSFORMS)} transforms each")

    def embed(pattern, bar_beats):
        data = D.pattern_to_data(pattern, part=0, bar_beats=bar_beats)
        batch = Batch.from_data_list([data])
        with torch.no_grad():
            h = backbone._shared_step(batch, infer=True)["h"]
        return F.normalize(h.mean(dim=0), dim=-1)

    sims = {name: [] for name in D.TRANSFORM_NAMES}
    for i, (pat, pad_notes, bar_beats, key_sig, song_id, core_parts) in enumerate(windows):
        try:
            a_emb = embed(pat, bar_beats)
        except Exception as e:
            print(f"[skip window {i}] anchor embed failed: {e}")
            continue
        for tname, fn in D.TRANSFORMS.items():
            seed = (hash((song_id, tname)) ^ args.seed) & 0x7FFFFFFF
            try:
                pos = fn(pat, seed, key_sig=key_sig, ts=None, bar_beats=bar_beats)
            except Exception:
                pos = None
            if not pos:
                continue
            try:
                p_emb = embed(pos, bar_beats)
            except Exception:
                continue
            sims[tname].append(float((a_emb * p_emb).sum().item()))
        if (i + 1) % 50 == 0:
            print(f"  ...{i + 1}/{len(windows)} windows done")

    table = {}
    print("\n=== mean anchor/positive cosine similarity per transform ===")
    for tname in D.TRANSFORM_NAMES:
        vals = sims[tname]
        if not vals:
            print(f"  {tname:16s}  NO SUCCESSFUL DRAWS")
            continue
        mean = sum(vals) / len(vals)
        table[tname] = mean
        print(f"  {tname:16s}  {mean:.4f}  (n={len(vals)})")

    args.out.write_text(json.dumps(table, indent=2))
    print(f"\n[done] wrote {args.out}")


if __name__ == "__main__":
    main()
