#!/usr/bin/env python3
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
"""
BASELINE: MoEmb (Wang, Lin & Su, TASLP 2026) -- "Learning Motif-centric
Representations for Motive Discovery and Structure Similarity in Symbolic
Music Data." Three M2BERT-based models chained: MNID (per-note motif/filler
classification) -> boundary detection (per-note start/end classification,
reconstructing occurrence extents from the runs between them) -> MoEmb
(per-note 64-d motif embedding). All three are SUPERVISED on BPS-motif;
this is not a self-supervised comparison, just a fifth external baseline.

Fold-0 checkpoints only (of their released 5-fold CV) -- same simplification
as the M2BERT baseline's single checkpoint, disclosed rather than hidden.

Discovery method: after MNID filters filler notes and boundary detection
reconstructs occurrence spans, MoEmb's per-note embeddings are pooled per
occurrence and clustered with OUR OWN Otsu-threshold + average-linkage
pipeline -- the same discovery algorithm applied to every other checkpoint in
this project. This isolates "their upstream representation vs ours" using an
identical downstream discovery method, rather than reproducing their own
motif_discovery_MoEmb.py (itself hardcoded to BPS's file layout, same class of
issue as their inference scripts).

Numbers to beat: ours 5-note windows Occ 0.344 (24/26) | SIATEC-BB 0.296 |
M2BERT 0.108 | VMO 0.136 | SW-intervals 0.095.
"""
import sys, os, json, time
from collections import defaultdict
import numpy as np

MOEMB_DIR = os.path.join(EVAL_ROOT, "moemb/MoEmb-main")
CKPT_DIR  = os.path.join(EVAL_ROOT, "moemb/moemb_ckpt")
DICT      = MOEMB_DIR + "/data_creation/prepare_data/dict/CP.pkl"

sys.path.insert(0, MOEMB_DIR)
# (repo code folders are on sys.path via paths.add_code_paths())
import torch
torch.set_num_threads(int(os.environ.get("MOEMB_NUM_THREADS", "1")))  # CPU thread-contention fix (from the pitch_transformations copy)
from transformers import AutoConfig
from data_creation.prepare_data.model import CP
from M2BERT.model import MidiModernBERT
from M2BERT.finetune_model import TokenClassification

from urpattern_eval import (
    load_piece, _note_lookup, true_patterns_for_mir_eval,
    auto_threshold, cluster_windows, pick_threshold,
)
from urpattern_eval_concatenated import concatenate_parts
from moemb_convert import piece_to_moemb_csv
from qualifying_pieces import QUALIFYING_26
from pattern_dump import PatternDump
import mir_eval.pattern as mp

MAX_LEN = 1024
# MOEMB_ALL_PIECES=1: score pieces over MAX_LEN notes too, by flattening every
# MAX_LEN-token chunk instead of skipping them (default keeps the original
# behaviour so published numbers stay reproducible; only 19/26 pieces fit).
ALL_PIECES = os.environ.get('MOEMB_ALL_PIECES', '0') == '1'


def build_config():
    c = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    c.vocab_size = 10
    c.max_position_embeddings = MAX_LEN
    c.num_hidden_layers = 12
    c.attention_dropout = 0.1
    c.mlp_dropout = 0.1
    c.pad_token_id = -1
    return c


def load_stage(cp, ckpt_name, n_classes, finetuned_backbone=None):
    m = TokenClassification(MidiModernBERT(bertConfig=build_config(),
                                           e2w=cp.event2word, w2e=cp.word2event),
                            n_classes, 768)
    ckpt = torch.load(os.path.join(CKPT_DIR, ckpt_name), map_location="cpu", weights_only=False)
    m.load_state_dict(ckpt["state_dict"], strict=True)
    if finetuned_backbone:
        # Our own contrastive fine-tuning only ever touches model.backbone
        # (the bare MidiModernBERT, saved with its own unprefixed keys --
        # see train_contrastive_moemb.py) and uses a throwaway projection
        # head for the InfoNCE loss, never MoEmb's real 64-d embedding head.
        # So we keep the classifier/embedding head from contrast_0.ckpt
        # above and only swap in the fine-tuned backbone weights.
        bb_ckpt = torch.load(finetuned_backbone, map_location="cpu", weights_only=False)
        m.midibert.load_state_dict(bb_ckpt["state_dict"], strict=True)
        print(f"  [moemb] swapped in fine-tuned backbone from {finetuned_backbone}", flush=True)
    m.eval()
    return m


def forward(model, tokens, n_out):
    t = torch.from_numpy(tokens)
    attn = (t[:, :, 0] < 2).float()
    with torch.no_grad():
        pred = model.forward(t, attn, -1)
    if ALL_PIECES:
        return pred.reshape(-1, pred.shape[-1])   # every chunk, in order
    return pred[0]                      # (max_len, n_out)


def run_piece(cp, models, note_csv, dbeat_csv, n_notes):
    events, tokens, raw = cp.prepare_data_from_csv(note_csv, dbeat_csv, MAX_LEN)

    # --- MNID: per-note motif/filler classification (class 2 = motif) ---
    mnid_logits = forward(models["mnid"], tokens, 3)
    mnid_pred = mnid_logits[:n_notes].argmax(dim=-1).numpy()
    is_motif = mnid_pred == 2

    # --- boundary: per-note start/end classification on the SAME input
    # (their scripts re-run it on MNID's filtered output; since MNID doesn't
    # change note count here, just re-use the same tokens) ---
    b_logits = forward(models["boundary"], tokens, 6)[:n_notes].reshape(-1, 3, 2)
    b_logits[:, 0, :] -= 100.0          # suppress padding class, per their inference()
    b_pred = b_logits.argmax(dim=1).numpy()   # (n_notes, 2): [onset_class, offset_class]
    is_start = b_pred[:, 0] == 2
    is_end = b_pred[:, 1] == 2

    # --- MoEmb: per-note 64-d embedding ---
    emb_logits = forward(models["moemb"], tokens, 64)[:n_notes].numpy()

    # reconstruct occurrence spans: runs between a start-flagged note and the
    # next end-flagged note, restricted to MNID-positive notes (their own
    # post_processing marks start&end/start/end/interior per note; the
    # simplest faithful reconstruction is "open a span at a start, close at
    # the next end")
    spans = []
    open_start = None
    for i in range(n_notes):
        if not is_motif[i]:
            continue
        if open_start is None and is_start[i]:
            open_start = i
        if open_start is not None and is_end[i]:
            spans.append((open_start, i))
            open_start = None
    if open_start is not None:
        spans.append((open_start, n_notes - 1))

    return spans, emb_logits, is_motif


# ---- MoEmb's own grouping step (merged 2026-12-08 from the pitch_transformations copy;
# imported by their_discovery_on_ours.py) ----
from sklearn.cluster import AgglomerativeClustering

THEIR_THRESHOLDS = [float(x) for x in os.environ.get("MOEMB_THEIR_THRESH", "0.3,0.4,0.5,0.6,0.7").split(",")]
THEIR_N_CONTEXT = float(os.environ.get("MOEMB_THEIR_N_CONTEXT", "12.001"))
THEIR_MIN_NOTES = int(os.environ.get("MOEMB_THEIR_MIN_NOTES", "4"))
THEIR_MIN_CLUSTER = int(os.environ.get("MOEMB_THEIR_MIN_CLUSTER", "2"))


def their_discovery(is_motif, is_start, is_end, emb, onsets, ordered_ids, lookup,
                     threshold, n_context=THEIR_N_CONTEXT, min_notes=THEIR_MIN_NOTES,
                     min_cluster_num=THEIR_MIN_CLUSTER):
    """Reimplementation of MoEmb's OWN published motif-grouping step
    (motif_discovery/motif_discovery_MoEmb.py's find_motives_sim), adapted to
    our note representation since their script is hardcoded to BPS-motif's
    CSV/MIDI file layout. Two real differences from our own discovery
    (cluster_windows-based, used elsewhere in this file):
      1. Candidate spans are EVERY onset-flagged-note -> offset-flagged-note
         pairing within a context window (not just "next end after each
         start" -- their candidate set is much larger/overlapping).
      2. Clustering is sklearn AgglomerativeClustering (cosine metric,
         average linkage, a FIXED distance threshold) rather than our
         Otsu-cut approach.
    Their own threshold is chosen via 5-fold CV on BPS-motif, picking
    whichever threshold makes predicted-vs-true motif COUNT closest on the
    training folds -- mildly supervised, and tied to BPS's own fold
    structure, so not replicated here. Instead we sweep threshold directly
    on our 26 pieces and report the best, same convention as every other
    baseline in this project (SIATEC's variants, VMO's thresholds,
    local-alignment's gap/min-score).
    """
    n = len(is_motif)
    onset_idx = [i for i in range(n) if is_motif[i] and is_start[i]]
    offset_idx = [i for i in range(n) if is_motif[i] and is_end[i]]
    if not onset_idx or not offset_idx:
        return []

    candidates, feats = [], []
    max_candidates = int(os.environ.get("MOEMB_MAX_CANDIDATES", "4000"))
    for i in onset_idx:
        for j in offset_idx:
            if onsets[i] + n_context >= onsets[j] and onsets[i] < onsets[j] and (j + 1 - i) >= min_notes:
                candidates.append((i, j + 1))
                feats.append(emb[i:j + 1].mean(axis=0))
                if len(candidates) > max_candidates:
                    # AgglomerativeClustering builds a full O(n^2) pairwise distance
                    # matrix -- at max_candidates=4000 that's already 4000^2 * 8B =
                    # 128MB, and it grows quadratically. Without MoEmb's own MNID/
                    # boundary filtering to restrict onset_idx/offset_idx (e.g. when
                    # every note is treated as a candidate, as in
                    # their_discovery_on_ours.py), a long/dense piece can generate
                    # tens of thousands of candidates and blow up to multiple GB for
                    # a SINGLE piece -- confirmed 2026-09-01 (99% RAM, 0% CPU, stuck
                    # swapping). Bail out rather than let that happen silently.
                    print(f"    !!! candidate count exceeded {max_candidates} "
                          f"(n_context={n_context}, min_notes={min_notes}) -- "
                          f"skipping this piece/threshold to avoid an O(n^2) memory blowup "
                          f"in AgglomerativeClustering; raise MOEMB_MAX_CANDIDATES to override",
                          flush=True)
                    return []
    if len(candidates) < 2:
        return []
    feats = np.array(feats)

    clustering = AgglomerativeClustering(n_clusters=None, metric="cosine", linkage="average",
                                          distance_threshold=1.0 - threshold).fit(feats)
    labels = clustering.labels_

    by_cluster = defaultdict(list)
    for (a, b), c in zip(candidates, labels):
        by_cluster[int(c)].append((a, b))

    patterns = []
    for c, spans_ in by_cluster.items():
        if len(spans_) < min_cluster_num:
            continue
        occs = []
        for a, b in spans_:
            occ = sorted(lookup[ordered_ids[t]] for t in range(a, b))
            if occ:
                occs.append(occ)
        if len(occs) >= min_cluster_num:
            patterns.append(occs)
    return patterns


def score(ref, est):
    if not ref or not est:
        return None
    est_f, est_p, est_r = mp.establishment_FPR(ref, est)
    occ_f, occ_p, occ_r = mp.occurrence_FPR(ref, est)
    tl_f, tl_p, tl_r = mp.three_layer_FPR(ref, est)
    # F1s first (unchanged positions, matches every existing a[0]/a[1]/a[2]
    # reader below), P/R appended -- 2026-11-03, for the results-summary P/R
    # backfill.
    return (est_f, occ_f, tl_f, est_p, est_r, occ_p, occ_r, tl_p, tl_r)


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    cp = CP(DICT)
    finetuned_backbone = os.environ.get("MOEMB_FINETUNED_BACKBONE")
    models = dict(
        mnid=load_stage(cp, "mnid_0.ckpt", 3),
        boundary=load_stage(cp, "boundary_0.ckpt", 6),
        moemb=load_stage(cp, "contrast_0.ckpt", 64, finetuned_backbone=finetuned_backbone),
    )
    print("all three fold-0 models loaded" +
          (" (moemb backbone fine-tuned)" if finetuned_backbone else ""), flush=True)

    tmp_dir = os.environ.get("MOEMB_TMP_DIR", "/tmp/moemb_csv")
    os.makedirs(tmp_dir, exist_ok=True)

    acc, npat, nspans = [], [], []
    dump = PatternDump(os.environ.get('MOEMB_OUT_DIR'), os.environ.get('MOEMB_LABEL', 'moemb'))
    for p in pieces:
        t0 = time.time()
        try:
            piece_dict = load_piece(p)
            lookup = _note_lookup(piece_dict)
            concat, *_ = concatenate_parts(piece_dict)
            note_csv = f"{tmp_dir}/{p}_notes.csv"
            dbeat_csv = f"{tmp_dir}/{p}_dbeats.csv"
            n = piece_to_moemb_csv(p, note_csv, dbeat_csv)
            if n < 10 or (n > MAX_LEN and not ALL_PIECES):
                print(f"  skip {p}: n_notes={n} (need 10..{MAX_LEN})", flush=True)
                continue

            # SAME note ordering as the converter's CSV writer -- must match EXACTLY,
            # tie-break included, since `spans` are index ranges into the model's
            # sequence and this list maps those indices back to real notes. Confirmed
            # bug (fixed here): this used to tie-break by midi_idx while
            # piece_to_moemb_csv's rows.sort() tie-breaks by (pitch, dur, measure) --
            # for any simultaneous-onset notes (a chord, or several voices attacking
            # together -- common in this dataset), the model's index and this list
            # could point to two different physical notes, silently swapping pitches
            # in every reconstructed occurrence that touched one.
            rows = []
            for m in concat["measures"]:
                for nn in m["notes"]:
                    idx = nn.get("midi_idx")
                    if idx not in lookup:
                        continue
                    onset, pitch = lookup[idx][0], lookup[idx][1]
                    dur = nn.get("dur", 1.0)
                    rows.append(((onset, int(pitch), dur, m.get("num", 0)), idx))
            rows.sort(key=lambda r: r[0])
            ordered_ids = [idx for _, idx in rows]

            spans, emb, is_motif = run_piece(cp, models, note_csv, dbeat_csv, n)
            nspans.append(len(spans))
            if len(spans) < 2:
                continue

            # pool each span's notes -> one embedding per occurrence, then
            # cluster occurrences with OUR OWN discovery algorithm
            pooled = np.stack([emb[a:b + 1].mean(axis=0) for a, b in spans])
            pooled = pooled - pooled.mean(axis=0, keepdims=True)
            nr = np.linalg.norm(pooled, axis=1, keepdims=True); nr[nr == 0] = 1.0
            pooled = pooled / nr
            sim = pooled @ pooled.T
            labels = cluster_windows(sim, pick_threshold(sim))

            by = defaultdict(list)
            for (a, b), c in zip(spans, labels):
                occ = sorted(lookup[ordered_ids[t]] for t in range(a, b + 1))
                if occ:
                    by[int(c)].append(occ)
            est = [v for v in by.values() if len(v) >= 2]
            npat.append(len(est))
            dump.add(p, est)
            s = score(true_patterns_for_mir_eval(piece_dict, p), est)
            if s:
                acc.append(s)
            print(f"  {p:32s} n={n:5d} spans={len(spans):4d} pats={len(est):3d}"
                  f"  Est={s[0] if s else 0:.3f} Occ={s[1] if s else 0:.3f} 3L={s[2] if s else 0:.3f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"  !!! {p}: {type(e).__name__}: {e}", flush=True)

    dump.save()
    print("\n" + "=" * 84)
    print("MOEMB BASELINE  (ours 0.344 | SIATEC-BB 0.296 | M2BERT 0.108 | VMO 0.136 | SW 0.095)")
    print("=" * 84)
    if acc:
        a = np.mean(acc, axis=0)
        nz = sum(1 for x in acc if x[1] > 0)
        print(f"  Est={a[0]:.3f}  Occ={a[1]:.3f}  3L={a[2]:.3f}   Occ>0 {nz}/{len(acc)}"
              f"   mean_spans/piece={np.mean(nspans):.0f}  mean_pats/piece={np.mean(npat):.0f}")
        print(f"    Est P={a[3]:.3f} R={a[4]:.3f}  Occ P={a[5]:.3f} R={a[6]:.3f}  "
              f"3L P={a[7]:.3f} R={a[8]:.3f}")
        os.makedirs(os.environ.get("MOEMB_OUT_DIR", os.getcwd()), exist_ok=True)
        out = os.path.join(os.environ.get("MOEMB_OUT_DIR", os.getcwd()), "baseline_moemb.json")
        json.dump(dict(est=a[0], occ=a[1], tl=a[2],
                       est_p=float(a[3]), est_r=float(a[4]),
                       occ_p=float(a[5]), occ_r=float(a[6]),
                       tl_p=float(a[7]), tl_r=float(a[8]),
                       nonzero=nz, n=len(acc),
                       mean_spans=float(np.mean(nspans)), mean_patterns=float(np.mean(npat))),
                  open(out, "w"), indent=2)
        print(f"\nwrote {out}")
    else:
        print("  no pieces produced a usable score")


if __name__ == "__main__":
    main()
