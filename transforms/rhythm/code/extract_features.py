#!/usr/bin/env python3
"""Extract PatternGraph embeddings for reference patterns and their rhythm
transformations, for tSNE/UMAP visualization.

Pipeline per sampled snippet (1-bar, 2-bar, or 4-bar window):
  ref + {RT-aug, RT-dim, RA, SR, RA-Off, F} -> Data graphs -> GraphFrontend ->
  EdgePredictor (top-k) -> DeepGCN -> mean-pool node embeddings -> 128-d vector.

Outputs (under --out-dir / <dataset>_<chunk>bar/):
  embeddings.npy      float32 [M, 128]   mean-pooled pattern embeddings
  meta.tsv            one row per embedding: pattern_id, transform, dataset,
                      piece_name, song_index, measure_index, key_signature,
                      mode, n_notes, chunk_bars
  node_embs.npz       (if --save-node-embs) per-note embeddings for the first
                      --node-emb-patterns reference patterns (before mean-pool)

Usage:
  python extract_features.py --dataset cocopops --num 200 --chunk-bars 2 --device cpu
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

import rhythm_transform as R
from pattern_graph import pattern_to_data

BASE = Path(_os.path.join(_P.CONNOR_SCRATCH, "URPattern-Dataset"))
DATASETS = ("cocopops", "essen", "nottingham")
CKPT_DIR = BASE / "checkpoints" / "model_ckpt"

RT_AUG_ALPHA = 2.0
RT_DIM_ALPHA = 0.5

TRANSFORMS = {
    "ref":    lambda ref, seed: ref,
    "rt_aug": lambda ref, seed: R.rt(ref, alpha=RT_AUG_ALPHA),
    "rt_dim": lambda ref, seed: R.rt(ref, alpha=RT_DIM_ALPHA),
    "ra":     lambda ref, seed: R.ra(ref, seed=seed),
    # "sr" excluded: identity transform (cos(ref,sr)==1.0), no information, inflates
    # the preservation average. Function kept in rhythm_transform.py.
    # "sr":     lambda ref, seed: R.sr(ref),
    "raoff":  lambda ref, seed: R.ra_off(ref, seed=seed),
    # "frag" excluded from the rhythm-only stage: fragmentation is a COMPOUND
    # transform (drops whole notes = pitch + rhythm together), to be reinstated
    # at the pitch+rhythm integration stage. R.frag() itself is kept.
    # "frag":   lambda ref, seed: R.frag(ref, seed=seed),
}


def load_model(device, weights=None):
    """Instantiate the PatternGraph module and load weights.

    By default loads the pretrained checkpoint in ``CKPT_DIR``. Pass ``weights``
    (a path to a fine-tuned ``state_dict``, e.g. ``encoder_finetuned.pt`` from
    train_contrastive.py) to evaluate a fine-tuned encoder instead.
    """
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    cfg = OmegaConf.load(CKPT_DIR / "config.yaml")
    model = instantiate(cfg.model)
    ckpts = sorted(CKPT_DIR.glob("*.ckpt"))
    if not ckpts:
        raise FileNotFoundError(f"no .ckpt in {CKPT_DIR}")
    ckpt = torch.load(ckpts[0], map_location="cpu")
    state_dict = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[load] {ckpts[0].name}  missing={len(missing)} unexpected={len(unexpected)}")
    if weights is not None:
        ft = torch.load(weights, map_location="cpu")
        ft = ft.get("state_dict", ft)
        m2, u2 = model.load_state_dict(ft, strict=False)
        print(f"[load] fine-tuned {Path(weights).name}  missing={len(m2)} unexpected={len(u2)}")
    model.to(device).eval()
    return model


def iter_candidates(jsonl_path, min_notes, chunk_bars=1):
    """Yield multi-bar windows. Note starts are made absolute (piece-relative beats)
    and then shifted so the earliest onset in the window = 0."""
    with jsonl_path.open() as f:
        for song_index, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            song = json.loads(line)
            piece = song.get("metadata", {}).get("piece_name", f"song{song_index}")
            measures = song.get("measures", [])
            # Slide a window of chunk_bars consecutive measures.
            for start_m in range(len(measures) - chunk_bars + 1):
                window = measures[start_m:start_m + chunk_bars]
                # Combine notes, making starts absolute (m["start"] is piece-beat offset).
                combined = []
                key_sig = window[0].get("key_signature")
                mode = window[0].get("mode")
                for m in window:
                    m_start = float(m["start"])
                    for n in m.get("notes", []):
                        combined.append({
                            **n,
                            "start": m_start + float(n["start"]),
                        })
                if len(combined) < min_notes:
                    continue
                # Shift so earliest onset = 0 (rhythm_transform convention).
                base = min(n["start"] for n in combined)
                for n in combined:
                    n["start"] = n["start"] - base
                yield {
                    "song_index": song_index,
                    "piece_name": piece,
                    "measure_index": start_m,
                    "key_signature": key_sig,
                    "mode": mode,
                    "notes": combined,
                }


@torch.no_grad()
def embed_batch(model, datas, device):
    """Mean-pooled node embeddings -> [len(datas), 128]."""
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_mean_pool

    batch = Batch.from_data_list(datas).to(device)
    h = model._shared_step(batch, infer=True)["h"]
    pooled = global_mean_pool(h, batch.batch)
    return pooled.detach().cpu().numpy()


@torch.no_grad()
def embed_batch_nodes(model, datas, device):
    """Return per-node embeddings and graph sizes: (h [N_total,128], sizes [B])."""
    from torch_geometric.data import Batch

    batch = Batch.from_data_list(datas).to(device)
    h = model._shared_step(batch, infer=True)["h"]
    sizes = torch.bincount(batch.batch, minlength=len(datas))
    return h.detach().cpu().numpy(), sizes.cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--num", type=int, default=200, help="reference windows to sample")
    parser.add_argument("--min-notes", type=int, default=3)
    parser.add_argument("--chunk-bars", type=int, default=1, choices=[1, 2, 4, 8],
                        help="how many consecutive bars per snippet")
    parser.add_argument("--bar-beats", type=float, default=4.0,
                        help="bar length in beats for multi-bar position encoding "
                             "(4.0 = 4/4); 0 = legacy single-bar (clamped at beat 6)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--chunk", type=int, default=256, help="graphs per forward pass")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--jsonl-dir", type=Path, default=BASE / "compiled_jsonl")
    parser.add_argument("--out-dir", type=Path, default=BASE / "features")
    parser.add_argument("--save-node-embs", action="store_true",
                        help="also save per-node embeddings for the ref patterns")
    parser.add_argument("--node-emb-patterns", type=int, default=30,
                        help="how many ref patterns to save node embeddings for")
    args = parser.parse_args()

    jsonl_path = args.jsonl_dir / f"{args.dataset}_processed.jsonl"
    if not jsonl_path.exists():
        raise FileNotFoundError(jsonl_path)

    candidates = list(iter_candidates(jsonl_path, args.min_notes, args.chunk_bars))
    if not candidates:
        print(f"[{args.dataset}] no {args.chunk_bars}-bar windows with >= {args.min_notes} notes")
        return
    rng = random.Random(args.seed)
    chosen = rng.sample(candidates, min(args.num, len(candidates)))

    model = load_model(args.device)

    metas, datas = [], []
    for i, cand in enumerate(chosen):
        ref = R.notes_to_pattern(cand["notes"])
        if not ref:
            continue
        for tname, fn in TRANSFORMS.items():
            try:
                pat = fn(ref, args.seed + i)
                if not pat:
                    continue
                data = pattern_to_data(pat, bar_beats=args.bar_beats)
            except Exception as e:
                print(f"  skip {cand['piece_name']} m{cand['measure_index']} {tname}: {e}")
                continue
            metas.append({
                "pattern_id": f"pattern_{i:05d}",
                "transform": tname,
                "dataset": args.dataset,
                "piece_name": cand["piece_name"],
                "song_index": cand["song_index"],
                "measure_index": cand["measure_index"],
                "key_signature": cand["key_signature"],
                "mode": cand["mode"],
                "n_notes": len(pat),
                "chunk_bars": args.chunk_bars,
            })
            datas.append(data)

    embeddings = []
    for s in range(0, len(datas), args.chunk):
        embeddings.append(embed_batch(model, datas[s:s + args.chunk], args.device))
        print(f"  embedded {min(s + args.chunk, len(datas))}/{len(datas)}")
    embeddings = np.concatenate(embeddings, axis=0).astype(np.float32)

    # Output dir encodes chunk size so multiple runs don't collide.
    out_root = args.out_dir / f"{args.dataset}_{args.chunk_bars}bar"
    out_root.mkdir(parents=True, exist_ok=True)
    np.save(out_root / "embeddings.npy", embeddings)

    cols = ["pattern_id", "transform", "dataset", "piece_name", "song_index",
            "measure_index", "key_signature", "mode", "n_notes", "chunk_bars"]
    with (out_root / "meta.tsv").open("w") as f:
        f.write("\t".join(cols) + "\n")
        for m in metas:
            f.write("\t".join(str(m[c]) for c in cols) + "\n")

    # Per-node embeddings for the first N ref patterns (for distribution analysis).
    if args.save_node_embs:
        ref_indices = [j for j, m in enumerate(metas)
                       if m["transform"] == "ref"][:args.node_emb_patterns]
        if ref_indices:
            node_datas = [datas[j] for j in ref_indices]
            node_metas = [metas[j] for j in ref_indices]
            all_node_h, all_sizes = [], []
            for s in range(0, len(node_datas), args.chunk):
                h, sz = embed_batch_nodes(model, node_datas[s:s + args.chunk], args.device)
                all_node_h.append(h)
                all_sizes.append(sz)
            all_node_h = np.concatenate(all_node_h, axis=0)
            all_sizes = np.concatenate(all_sizes, axis=0)
            # pattern_id for each node row
            node_pattern_ids = np.repeat(
                np.array([m["pattern_id"] for m in node_metas]), all_sizes
            )
            node_piece_names = np.repeat(
                np.array([m["piece_name"] for m in node_metas]), all_sizes
            )
            np.savez(
                out_root / "node_embs.npz",
                h=all_node_h.astype(np.float32),
                pattern_id=node_pattern_ids,
                piece_name=node_piece_names,
                sizes=all_sizes,
            )
            print(f"  node_embs: {all_node_h.shape} nodes from {len(ref_indices)} patterns")

    print(f"[{args.dataset} {args.chunk_bars}bar] embeddings={embeddings.shape} -> {out_root}")


if __name__ == "__main__":
    main()
