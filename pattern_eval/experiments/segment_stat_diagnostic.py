#!/usr/bin/env python3
"""
Extends duration_vs_motif_diagnostic.py's question -- "does similarity track
a surface shortcut instead of true motif identity?" -- to the shortcuts that
are actually WINDOW/SEGMENT-level, not per-note: n_notes and note_density
(notes per unit time). These are NOT the same thing as per-note duration
(tested by duration_vs_motif_diagnostic.py) -- a note's own duration is a
property of that note; n_notes/note_density are properties of a SPAN of
notes, correlated with duration in practice (denser passages are usually
made of shorter notes) but independently learnable.

This is the exact stat vector already named in dataset.py's
_window_stat_vector() docstring: "the surface stats the stat-correlation
analysis found most strongly (and most consistently) encoded in the
embeddings: n_notes, pitch_mean, note_density, dur_mean" -- that sampler was
built to fight this shortcut via hard negatives during TRAINING; this script
checks whether it still shows up in EVAL-time whole-piece embeddings, using
real annotated motif OCCURRENCES (load_annotation_occurrences) rather than
training windows, so it's checking the actual eval-time failure mode
directly, not a training-time proxy for it.

Method: for every pair of TRUE annotated motif occurrences in a piece,
compute cosine similarity between their pooled (mean) note embeddings, then
correlate that similarity against:
  - same true motif label (binary; the "good" signal)
  - -|delta n_notes|      (continuous; higher = more similar-length spans)
  - -|delta note_density| (continuous; higher = more similar rhythmic texture)
  - -|delta dur_mean|     (continuous; same axis duration_vs_motif tested,
                            but averaged over an occurrence instead of a
                            single note -- included for direct comparability)
  - -|delta pitch_mean|   (continuous; absolute REGISTER, not contour/interval
                            content -- a different question than duration:
                            pitch transforms like sp_pt have been in the
                            augmentation pool since the start and the v27
                            comment block notes transposition-invariance was
                            already ~0.88-0.97 (near ceiling) even pre-v27, so
                            this one leaking would be more surprising than
                            dur_mean/note_density leaking)
Negated so "more similar on this stat" and "higher predicted similarity"
point the same direction, matching the same-motif=1 convention.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, itertools
import numpy as np

EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
# (repo code folders are on sys.path via paths.add_code_paths())
# (repo code folders are on sys.path via paths.add_code_paths())
import torch
torch.set_num_threads(int(os.environ.get("SSD_NUM_THREADS", "1")))

from urpattern_eval import load_model, load_piece, load_annotation_occurrences
from dp_boundary_discovery import note_embeddings as _dp_note_embeddings, _KNOWN as DP_KNOWN
from qualifying_pieces import QUALIFYING_26

CKPTS = [(n, *DP_KNOWN[n]) for n in os.environ.get("SSD_CKPTS", "tismir").split(",")]
MIN_OCC_NOTES = int(os.environ.get("SSD_MIN_OCC_NOTES", "2"))  # need >=2 for a span/density to exist
MAX_PAIRS = int(os.environ.get("SSD_MAX_PAIRS", "200000"))


def occurrence_stats(model, piece_dict, piece_name):
    """Returns a list of dicts, one per TRUE annotated motif occurrence (one
    per row of the raw _ann.tsv, via load_annotation_occurrences -- NOT
    load_annotations, which flattens occurrences into a single midi_idx->
    label dict and loses which notes came from the same occurrence):
      {label, embedding (pooled, unit-norm), n_notes, note_density, dur_mean,
       pitch_mean}
    Skips occurrences with fewer than MIN_OCC_NOTES notes actually present in
    the model's own note ordering (e.g. grace notes stripped by load_piece).
    """
    H, ids, lookup, part_of = _dp_note_embeddings(model, piece_dict)
    if H is None:
        return []
    id_to_row = {m: r for r, m in enumerate(ids)}

    dur_lookup = {}
    for m in piece_dict["measures"]:
        for n in m["notes"]:
            dur_lookup[n["midi_idx"]] = float(n.get("dur", 1.0))

    occs = []
    for label, midi_ids in load_annotation_occurrences(piece_name):
        rows = [id_to_row[m] for m in midi_ids if m in id_to_row]
        present = [m for m in midi_ids if m in id_to_row]
        if len(rows) < MIN_OCC_NOTES:
            continue
        onsets = sorted(lookup[m][0] for m in present)
        span = onsets[-1] - onsets[0]
        if span <= 0:
            continue
        emb = H[rows].mean(axis=0)
        nrm = np.linalg.norm(emb)
        if nrm == 0:
            continue
        emb = emb / nrm
        durs = [dur_lookup.get(m, 1.0) for m in present]
        pitches = [lookup[m][1] for m in present]
        occs.append({
            "label": label,
            "emb": emb,
            "n_notes": len(present),
            "note_density": len(present) / span,
            "dur_mean": float(np.mean(durs)),
            "pitch_mean": float(np.mean(pitches)),
        })
    return occs


def point_biserial_or_pearson(x, y):
    if len(set(np.round(x, 6))) < 2:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# {ck_name}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)

        sims, same_motif, d_nnotes, d_density, d_durmean, d_pitchmean = [], [], [], [], [], []

        for p in pieces:
            try:
                piece_dict = load_piece(p)
                occs = occurrence_stats(model, piece_dict, p)
                if len(occs) < 3:
                    continue
                idxs = list(range(len(occs)))
                pairs = list(itertools.combinations(idxs, 2))
                if len(pairs) > MAX_PAIRS:
                    rng = np.random.default_rng(42)
                    sel = rng.choice(len(pairs), MAX_PAIRS, replace=False)
                    pairs = [pairs[i] for i in sel]
                for i, j in pairs:
                    a, b = occs[i], occs[j]
                    sims.append(float(a["emb"] @ b["emb"]))
                    same_motif.append(int(a["label"] == b["label"]))
                    d_nnotes.append(-abs(a["n_notes"] - b["n_notes"]))
                    d_density.append(-abs(a["note_density"] - b["note_density"]))
                    d_durmean.append(-abs(a["dur_mean"] - b["dur_mean"]))
                    d_pitchmean.append(-abs(a["pitch_mean"] - b["pitch_mean"]))
                print(f"    {p}: {len(occs)} occurrences, {len(pairs)} pairs", flush=True)
            except Exception as e:
                print(f"    !!! {p}: {type(e).__name__}: {e}", flush=True)

        if not sims:
            print("  no usable occurrence pairs found"); continue

        sims = np.array(sims)
        results = {
            "same_motif (true label)":        point_biserial_or_pearson(np.array(same_motif), sims),
            "-|delta n_notes|":                point_biserial_or_pearson(np.array(d_nnotes), sims),
            "-|delta note_density|":           point_biserial_or_pearson(np.array(d_density), sims),
            "-|delta dur_mean| (occ-level)":   point_biserial_or_pearson(np.array(d_durmean), sims),
            "-|delta pitch_mean|":             point_biserial_or_pearson(np.array(d_pitchmean), sims),
        }

        print(f"\n{'='*78}\n{ck_name}: what does occurrence-pair similarity actually track?\n{'='*78}")
        print(f"total occurrence pairs: {len(sims)}")
        # mean/std of the raw similarity distribution itself -- if this shrinks
        # in roughly the same proportion as every predictor's |r| does across
        # checkpoints, that's the signature of general representation
        # "flattening" (fine-tuning making the whole space less sharply
        # organized along ANY axis, good or bad) rather than a targeted fix.
        print(f"raw similarity distribution: mean={sims.mean():+.4f}  std={sims.std():.4f}\n")
        ranked = sorted(results.items(), key=lambda kv: -abs(kv[1]))
        for name, r in ranked:
            flag = "  <-- TRUE SIGNAL" if name.startswith("same_motif") else ""
            print(f"  r = {r:+.4f}   {name}{flag}")

        top = ranked[0][0]
        if top.startswith("same_motif"):
            verdict = "true motif membership is the STRONGEST predictor -- healthy at the occurrence level."
        else:
            verdict = f"'{top}' out-predicts true motif membership -- a surface-stat shortcut, not motivic content."
        print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()
