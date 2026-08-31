#!/usr/bin/env python3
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
import torch
# same catastrophic thread-sync overhead on small per-piece workloads as
# every other torch-based eval script in this project at PyTorch's CPU
# default (one thread per core) -- see train_contrastive.py.
torch.set_num_threads(int(os.environ.get("MOEMB_NUM_THREADS", "1")))

MOEMB_DIR = "/scratch/jhenson3/baselines/MoEmb-main"
CKPT_DIR  = "/scratch/jhenson3/baselines/moemb_ckpt"
DICT      = MOEMB_DIR + "/data_creation/prepare_data/dict/CP.pkl"

sys.path.insert(0, MOEMB_DIR)
sys.path.insert(0, "/home/jhenson3/transformations/pitch_transformations")

import torch
from transformers import AutoConfig
from data_creation.prepare_data.model import CP
from M2BERT.model import MidiModernBERT
from M2BERT.finetune_model import TokenClassification

from urpattern_eval import (
    load_piece, _note_lookup, true_patterns_for_mir_eval,
    auto_threshold, cluster_windows, load_annotations,
)
from urpattern_eval_concatenated import concatenate_parts, score as retrieval_score, print_retrieval_metrics
from moemb_convert import piece_to_moemb_csv
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

MAX_LEN = 1024
MIN_FRACTION = float(os.environ.get("MOEMB_MIN_FRACTION", "0.3"))  # matches run_window_level's default


def true_labels_for_spans(spans, ordered_ids, note_to_motif, min_fraction=MIN_FRACTION):
    """Majority-vote true motif label per reconstructed occurrence span --
    same convention as baseline_m2bert.py's true_labels_for_windows and
    run_window_level (urpattern_eval_concatenated.py)."""
    labels = []
    for a, b in spans:
        counts, total = {}, 0
        for t in range(a, b + 1):
            total += 1
            for m in note_to_motif.get(ordered_ids[t], []):
                counts[m] = counts.get(m, 0) + 1
        best = None
        if counts and total > 0:
            cand = max(counts, key=counts.get)
            if counts[cand] / total >= min_fraction:
                best = cand
        labels.append(best)
    return labels


def build_config():
    c = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    c.vocab_size = 10
    c.max_position_embeddings = MAX_LEN
    c.num_hidden_layers = 12
    c.attention_dropout = 0.1
    c.mlp_dropout = 0.1
    c.pad_token_id = -1
    return c


def load_stage(cp, ckpt_name, n_classes):
    m = TokenClassification(MidiModernBERT(bertConfig=build_config(),
                                           e2w=cp.event2word, w2e=cp.word2event),
                            n_classes, 768)
    ckpt = torch.load(os.path.join(CKPT_DIR, ckpt_name), map_location="cpu", weights_only=False)
    m.load_state_dict(ckpt["state_dict"], strict=True)
    m.eval()
    return m


def forward(model, tokens, n_out):
    t = torch.from_numpy(tokens)
    attn = (t[:, :, 0] < 2).float()
    with torch.no_grad():
        pred = model.forward(t, attn, -1)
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


def score(ref, est):
    if not ref or not est:
        return None
    return (mp.establishment_FPR(ref, est)[0],
            mp.occurrence_FPR(ref, est)[0],
            mp.three_layer_FPR(ref, est)[0])


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    cp = CP(DICT)
    models = dict(
        mnid=load_stage(cp, "mnid_0.ckpt", 3),
        boundary=load_stage(cp, "boundary_0.ckpt", 6),
        moemb=load_stage(cp, "contrast_0.ckpt", 64),
    )
    print("all three fold-0 models loaded", flush=True)

    tmp_dir = os.environ.get("MOEMB_TMP_DIR", "/tmp/moemb_csv")
    os.makedirs(tmp_dir, exist_ok=True)

    acc, npat, nspans = [], [], []
    retr_acc = []
    for p in pieces:
        t0 = time.time()
        try:
            piece_dict = load_piece(p)
            lookup = _note_lookup(piece_dict)
            concat, *_ = concatenate_parts(piece_dict)
            note_csv = f"{tmp_dir}/{p}_notes.csv"
            dbeat_csv = f"{tmp_dir}/{p}_dbeats.csv"
            n = piece_to_moemb_csv(p, note_csv, dbeat_csv)
            if n < 10 or n > MAX_LEN:
                print(f"  skip {p}: n_notes={n} (need 10..{MAX_LEN})", flush=True)
                continue

            # SAME note ordering as the converter -> aligns with `ids` below
            ordered_ids = []
            for m in concat["measures"]:
                for nn in m["notes"]:
                    if nn.get("midi_idx") in lookup:
                        ordered_ids.append(nn["midi_idx"])
            ordered_ids = [i for o, i in sorted(zip(
                [lookup[i][0] for i in ordered_ids], ordered_ids))]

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
            labels = cluster_windows(sim, auto_threshold(sim))

            note_to_motif = load_annotations(p)
            true_labels = true_labels_for_spans(spans, ordered_ids, note_to_motif)
            n_labeled = sum(1 for l in true_labels if l is not None)
            if n_labeled >= 3:
                labeled_idx = [i for i, l in enumerate(true_labels) if l is not None]
                tl_sub = [true_labels[i] for i in labeled_idx]
                cl_sub = [labels[i] for i in labeled_idx]
                ari, pw, macro, topk = retrieval_score(tl_sub, cl_sub, f"moemb {p}")
                rr = print_retrieval_metrics(true_labels, sim, f"moemb {p}")
                if rr is not None:
                    retr_acc.append((ari, pw["f1"], rr["map"], rr["mrr"]))

            by = defaultdict(list)
            for (a, b), c in zip(spans, labels):
                occ = sorted(lookup[ordered_ids[t]] for t in range(a, b + 1))
                if occ:
                    by[int(c)].append(occ)
            est = [v for v in by.values() if len(v) >= 2]
            npat.append(len(est))
            s = score(true_patterns_for_mir_eval(piece_dict, p), est)
            if s:
                acc.append(s)
            print(f"  {p:32s} n={n:5d} spans={len(spans):4d} pats={len(est):3d}"
                  f"  Est={s[0] if s else 0:.3f} Occ={s[1] if s else 0:.3f} 3L={s[2] if s else 0:.3f}"
                  f"  ({time.time()-t0:.0f}s)", flush=True)
        except Exception as e:
            print(f"  !!! {p}: {type(e).__name__}: {e}", flush=True)

    print("\n" + "=" * 84)
    print("MOEMB BASELINE  (ours 0.344 | SIATEC-BB 0.296 | M2BERT 0.108 | VMO 0.136 | SW 0.095)")
    print("=" * 84)
    result = {}
    if acc:
        a = np.mean(acc, axis=0)
        nz = sum(1 for x in acc if x[1] > 0)
        print(f"  Est={a[0]:.3f}  Occ={a[1]:.3f}  3L={a[2]:.3f}   Occ>0 {nz}/{len(acc)}"
              f"   mean_spans/piece={np.mean(nspans):.0f}  mean_pats/piece={np.mean(npat):.0f}")
        result.update(est=a[0], occ=a[1], tl=a[2], nonzero=nz, n=len(acc),
                      mean_spans=float(np.mean(nspans)), mean_patterns=float(np.mean(npat)))
    if retr_acc:
        r = np.mean(retr_acc, axis=0)
        print(f"  [retrieval, {len(retr_acc)}/{len(acc) or len(retr_acc)} pieces had >=3 labeled spans]"
              f"  ARI={r[0]:+.4f}  Pairwise F1={r[1]:.4f}  mAP={r[2]:.4f}  MRR={r[3]:.4f}")
        result.update(ari=float(r[0]), pw_f1=float(r[1]), map_=float(r[2]), mrr=float(r[3]),
                      n_retrieval=len(retr_acc))
    if result:
        out = os.path.join(os.environ.get("MOEMB_OUT_DIR", os.getcwd()), "baseline_moemb.json")
        json.dump(result, open(out, "w"), indent=2)
        print(f"\nwrote {out}")
    else:
        print("  no pieces produced a usable score")


if __name__ == "__main__":
    main()
