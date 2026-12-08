#!/usr/bin/env python3
"""SimCLR fine-tuning of the PatternGraph ENCODER (no projection head).

New pipeline (replaces the old frozen-encoder + projection-head setup):

  1. Feed the FULL melody of a piece through the PatternGraph encoder as ONE
     graph, so every note's embedding is contextualized by the whole piece.
  2. Slide N-bar windows over the resulting per-note embeddings
     ((1,2,3,4) -> (2,3,4,5) -> ...), mean-pooling the nodes in each window into
     a window embedding. Window membership is fixed by measure, so it is the same
     across augmentations.
  3. SimCLR / NT-Xent: two independent rhythm augmentations of the melody give
     two views; the SAME (piece, window) across the two views is a positive pair,
     every other window in the batch is a negative.

The pretrained encoder is fine-tuned directly (no projection head, per PI). The
fine-tuned weights are saved as ``encoder_finetuned.pt`` for the reference probe
(``extract_annotated_embeddings.py --weights ... `` then ``eval.py``).

Usage:
  python train_contrastive.py --dataset cocopops --chunk-bars 4 --epochs 10
  python train_contrastive.py --dataset cocopops --chunk-bars 2 --epochs 10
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

import torch
import torch.nn.functional as F

import rhythm_transform as R
from pattern_graph import pattern_to_data
from extract_features import load_model

BASE = Path(_os.path.join(_P.CONNOR_SCRATCH, "URPattern-Dataset"))

# One random rhythm transform per view. "sr" (identity) is the safety fallback
# only; "frag" is a compound transform, excluded from the rhythm-only stage.
AUG_CHOICES = ("rt", "ra")


def augment(pattern, rng):
    choice = rng.choice(AUG_CHOICES)
    seed = rng.randint(0, 2**31 - 1)
    if choice == "rt":
        return R.rt(pattern, alpha=rng.uniform(0.5, 2.0))
    if choice == "ra":
        return R.ra(pattern, seed=seed)
    return list(pattern)


def safe_augment(pattern, rng):
    """Augment, guaranteeing a same-length, index-aligned, non-empty pattern.

    All AUG_CHOICES preserve note count and (because ``pattern`` is pre-sorted by
    (onset, pitch), matching the transforms' internal sort) index alignment, so
    node i of the augmented graph is still the same note i -- which is what lets
    the precomputed per-window node indices stay valid across views.
    """
    for _ in range(4):
        try:
            out = augment(pattern, rng)
            if out and len(out) == len(pattern):
                return out
        except Exception:
            pass
    return list(pattern)


def info_nce(q, k, tau=0.1):
    q = F.normalize(q, dim=-1)
    k = F.normalize(k, dim=-1)
    logits = (q @ k.T) / tau
    labels = torch.arange(q.size(0), device=q.device)
    return F.cross_entropy(logits, labels)


# -------------------------------------------------------------------------
# Data: one entry per piece, with pre-sorted notes and per-window node indices.
# -------------------------------------------------------------------------

def build_pieces(jsonl_path, chunk_bars, min_notes):
    """Load pieces from a per-dataset JSONL (from build_dataset.py, in jsonl/).

    Each piece stores its full note stream as a Pattern pre-sorted by
    (onset, pitch), plus, for every sliding N-bar window, the indices of the
    notes it contains (into that sorted stream)."""
    pieces = []
    with Path(jsonl_path).open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            song = json.loads(line)
            measures = song.get("measures", [])
            if len(measures) < chunk_bars:
                continue
            # (pitch, absolute_onset, dur, bar_index) for every note.
            tagged = []
            for bi, m in enumerate(measures):
                m_start = float(m["start"])
                for n in m.get("notes", []):
                    tagged.append((int(n["pitch"]), m_start + float(n["start"]),
                                   float(n["dur"]), bi))
            if len(tagged) < min_notes:
                continue
            tagged.sort(key=lambda t: (t[1], t[0]))          # onset, then pitch
            pattern = [(p, o, d) for p, o, d, _ in tagged]
            bars = [t[3] for t in tagged]

            win_idx = []
            for w in range(len(measures) - chunk_bars + 1):
                idx = [i for i, b in enumerate(bars) if w <= b < w + chunk_bars]
                if len(idx) >= min_notes:
                    win_idx.append(torch.tensor(idx, dtype=torch.long))
            if not win_idx:
                continue
            pieces.append({
                "name": song.get("metadata", {}).get("piece_name", "?"),
                "pattern": pattern,
                "win_idx": win_idx,
            })
    return pieces


def _split_offsets(batch_vec, n):
    sizes = torch.bincount(batch_vec, minlength=n)
    offs = torch.zeros(n, dtype=torch.long, device=batch_vec.device)
    offs[1:] = torch.cumsum(sizes, 0)[:-1]
    return offs, sizes


def encode_and_pool(model, pieces, patterns, bar_beats, device):
    """Encode one augmented view of each piece and pool its sliding windows.

    Returns a single [total_windows, D] tensor: all windows of all pieces,
    concatenated in (piece, window) order -- the SAME order for any set of
    ``patterns``, so two calls give aligned positive pairs."""
    from torch_geometric.data import Batch

    datas = [pattern_to_data(pat, bar_beats=bar_beats) for pat in patterns]
    batch = Batch.from_data_list(datas).to(device)
    h = model._shared_step(batch, infer=True)["h"]          # [sum_nodes, D]
    offs, sizes = _split_offsets(batch.batch, len(datas))

    outs = []
    for i, pc in enumerate(pieces):
        h_i = h[offs[i]: offs[i] + sizes[i]]                # nodes of piece i
        for idx in pc["win_idx"]:
            outs.append(h_i[idx.to(device)].mean(dim=0))
    return torch.stack(outs)


def train(model, pieces, args, device):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = random.Random(args.seed)
    order = list(range(len(pieces)))

    loss_history = []
    for epoch in range(args.epochs):
        rng.shuffle(order)
        model.train()
        epoch_loss, nb = 0.0, 0
        for s in range(0, len(order), args.pieces_per_batch):
            batch_pieces = [pieces[i] for i in order[s:s + args.pieces_per_batch]]
            if len(batch_pieces) < 2:
                continue
            v1 = [safe_augment(pc["pattern"], rng) for pc in batch_pieces]
            v2 = [safe_augment(pc["pattern"], rng) for pc in batch_pieces]
            z1 = encode_and_pool(model, batch_pieces, v1, args.bar_beats, device)
            z2 = encode_and_pool(model, batch_pieces, v2, args.bar_beats, device)
            if z1.size(0) < 2:
                continue
            loss = 0.5 * (info_nce(z1, z2, args.tau) + info_nce(z2, z1, args.tau))
            opt.zero_grad()
            loss.backward()
            opt.step()
            epoch_loss += loss.item()
            nb += 1
        mean_loss = epoch_loss / max(nb, 1)
        loss_history.append((epoch + 1, mean_loss))
        print(f"  epoch {epoch+1:02d}/{args.epochs}  loss={mean_loss:.4f}  ({nb} steps)")
    return loss_history


@torch.no_grad()
def evaluate(model, pieces, args, device, n_views=2):
    """Window-retrieval R@1/R@5: can an augmented window find its own window?

    Gallery = identity (SR) window embeddings; queries = augmented window
    embeddings whose true match is the same window in the gallery."""
    model.eval()
    rng = random.Random(args.seed + 1)
    # Cap pieces so the gallery is a sane size for the full pairwise sim.
    ev = pieces[: args.eval_pieces]
    gallery = F.normalize(
        encode_and_pool(model, ev, [list(pc["pattern"]) for pc in ev],
                        args.bar_beats, device), dim=-1)
    gids = torch.arange(gallery.size(0), device=device)

    queries, qsrc = [], []
    for _ in range(n_views):
        pats = [safe_augment(pc["pattern"], rng) for pc in ev]
        queries.append(F.normalize(
            encode_and_pool(model, ev, pats, args.bar_beats, device), dim=-1))
        qsrc.append(gids)
    Q = torch.cat(queries, 0)
    qsrc = torch.cat(qsrc, 0)

    sims = Q @ gallery.T
    top5 = sims.topk(min(5, gallery.size(0)), dim=1).indices
    r1 = (top5[:, 0] == qsrc).float().mean().item()
    r5 = (top5 == qsrc.unsqueeze(1)).any(dim=1).float().mean().item()
    model.train()
    return {"recall@1": r1, "recall@5": r5, "n_windows": int(gallery.size(0))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cocopops")
    p.add_argument("--task", default="simclr",
                   help="label for the output dir (augmentation-SimCLR)")
    p.add_argument("--chunk-bars", type=int, default=4, choices=[1, 2, 4, 8],
                   help="bars per sliding window (run 4 and 2 for the two tracks)")
    p.add_argument("--bar-beats", type=float, default=4.0,
                   help="bar length in beats for the graph position encoding")
    p.add_argument("--num-train", type=int, default=800, help="max train PIECES")
    p.add_argument("--num-test", type=int, default=200, help="max held-out PIECES")
    p.add_argument("--eval-pieces", type=int, default=120,
                   help="pieces used for the retrieval metric (gallery size)")
    p.add_argument("--min-notes", type=int, default=3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--pieces-per-batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--tau", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--jsonl-dir", type=Path, default=BASE / "jsonl")
    p.add_argument("--out-dir", type=Path, default=BASE / "contrastive")
    args = p.parse_args()

    print(f"device={args.device}  task={args.task}  chunk_bars={args.chunk_bars}")
    jsonl_path = args.jsonl_dir / f"{args.dataset}.jsonl"
    pieces = build_pieces(jsonl_path, args.chunk_bars, args.min_notes)
    rng = random.Random(args.seed)
    rng.shuffle(pieces)
    n_test = min(args.num_test, len(pieces) // 4)
    test_pieces = pieces[:n_test]
    train_pieces = pieces[n_test:n_test + args.num_train]
    n_win = sum(len(pc["win_idx"]) for pc in train_pieces)
    print(f"train_pieces={len(train_pieces)} ({n_win} windows)  test_pieces={len(test_pieces)}")

    model = load_model(args.device)

    before = evaluate(model, test_pieces, args, args.device)
    print(f"  [before] R@1={before['recall@1']:.3f} R@5={before['recall@5']:.3f} "
          f"(n_windows={before['n_windows']})")
    loss_history = train(model, train_pieces, args, args.device)
    after = evaluate(model, test_pieces, args, args.device)
    print(f"  [after ] R@1={after['recall@1']:.3f} R@5={after['recall@5']:.3f}")

    out_root = args.out_dir / f"{args.dataset}_{args.chunk_bars}bar_{args.task}"
    out_root.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_root / "encoder_finetuned.pt")
    with (out_root / "train_log.csv").open("w") as f:
        f.write("epoch,loss\n")
        for ep, ls in loss_history:
            f.write(f"{ep},{ls:.6f}\n")
    with (out_root / "metrics.json").open("w") as f:
        json.dump({"args": {k: str(v) for k, v in vars(args).items()},
                   "retrieval_before": before, "retrieval_after": after,
                   "n_train_pieces": len(train_pieces),
                   "n_test_pieces": len(test_pieces)}, f, indent=2)
    print(f"\nsaved encoder_finetuned.pt, metrics.json, train_log.csv -> {out_root}")


if __name__ == "__main__":
    main()
