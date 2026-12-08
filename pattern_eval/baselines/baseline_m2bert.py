#!/usr/bin/env python3
"""
BASELINE: M2BERT (Wang & Su, ISMIR 2025) -- "Modern MidiBERT", a transformer
pretrained on symbolic MIDI with token-denoising + pianoroll-prediction
objectives. Not motif-specific and not contrastive.

The point of this baseline: swap ONLY the encoder. M2BERT's per-note embeddings
are fed through the SAME downstream pipeline as ours -- 5-note windows, mean
pool, mean-centred cosine, Otsu threshold, average-linkage clustering,
mir_eval.pattern scoring -- so any difference is attributable to the
representation rather than to the discovery method.

Note alignment: M2BERT reads the .mid while our pipeline reads the mxl-corrected
.json, and the two orderings disagree when notes share an onset. We keep
M2BERT's own sequence order and sort only WITHIN simultaneous runs by pitch,
which recovers ~100% pitch agreement on polyphonic pieces (Bach-Invention1,
haydn, Mozart-K465, Josquin all 100%; Bach-wtc2f16 99.8%). Debussy-Syrinx sits
at 87.7% because load_piece applies mxl timing correction and grace-note
filtering the raw MIDI never saw -- per-piece agreement is reported so a poorly
aligned piece can be discounted rather than silently trusted.

Numbers to beat (26-piece qualifying set, Occ-F is the only trustworthy metric):
  ours 5-note windows      Est 0.776 / Occ 0.344 / 3L 0.354, 24/26
  SIATECCompress-BB        Est 0.502 / Occ 0.296 / 3L 0.227, 22/26
  VMO                      Est 0.510 / Occ 0.136 / 3L 0.133, 21/26
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys, os, json, time
import numpy as np
import torch as _torch_early
_torch_early.set_num_threads(int(os.environ.get("M2B_NUM_THREADS", "1")))  # see train_contrastive.py

# Portable paths (laptop bundle): override with M2B_DIR / M2B_CKPT / M2B_DICT / URPATTERN_BASE.
# Point M2B_CKPT at backbone_finetuned.ckpt to score the contrastively fine-tuned model.
M2BERT_DIR = os.environ.get("M2B_DIR", _os.path.join(_P.BASELINES_DIR, "M2BERT-main"))
CKPT       = os.environ.get("M2B_CKPT", _os.path.join(_P.BASELINES_DIR, "m2bert_ckpt/model_best.ckpt"))
DICT       = os.environ.get("M2B_DICT", M2BERT_DIR + "/data_creation/prepare_data/dict/CP.pkl")
URP        = os.environ.get("URPATTERN_BASE", _os.path.join(_P.DATA_ROOT, "URPattern-Dataset/Annotated"))

sys.path.insert(0, M2BERT_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from urpattern_eval import (
    load_piece, _note_lookup, true_patterns_for_mir_eval,
    auto_threshold, cluster_windows, pick_threshold, load_annotations,
)
from urpattern_eval_concatenated import (
    score as retrieval_score, print_retrieval_metrics, concatenate_parts, make_windows,
)
from qualifying_pieces import QUALIFYING_26
from pattern_dump import PatternDump
import mir_eval.pattern as mp

MIN_FRACTION = float(os.environ.get("M2B_MIN_FRACTION", "0.3"))  # matches run_window_level's default


def true_labels_for_windows(wins, ids, note_to_motif, min_fraction=MIN_FRACTION):
    """Majority-vote true motif label per window -- same convention as
    run_window_level (urpattern_eval_concatenated.py): a window's label is
    whichever motif covers >= min_fraction of its notes, else None (unlabeled,
    excluded from retrieval/ARI scoring but still gets an embedding)."""
    labels = []
    for a, b in wins:
        counts, total = {}, 0
        for t in range(a, b):
            total += 1
            for m in note_to_motif.get(ids[t], []):
                counts[m] = counts.get(m, 0) + 1
        best = None
        if counts and total > 0:
            cand = max(counts, key=counts.get)
            if counts[cand] / total >= min_fraction:
                best = cand
        labels.append(best)
    return labels

LAYER    = int(os.environ.get("M2B_LAYER", "-1"))     # -1 = last hidden layer
N_NOTES  = int(os.environ.get("M2B_NOTES", "5"))      # 2026-12-08: back to 5, matching discover_ours.py (1-note default since 08-31 made M2BERT Occ-F 0 by construction)
MAX_LEN  = 1024
WINDOW_UNIT = os.environ.get("M2B_WINDOW_UNIT", "notes")  # "notes" or "bar"
BAR_LEN  = int(os.environ.get("M2B_BAR_LEN", "1"))
MIN_AGREE = float(os.environ.get("M2B_MIN_AGREE", "0.0"))


def bar_windows_for_ids(piece_dict, ids):
    """Group ids (midi_idx values, in the SAME time order as H's rows) into
    BAR_LEN-measure windows, using the same make_windows(bar_len=...) our own
    pipeline uses everywhere else -- so M2BERT's 1-bar comparison is measured
    against the identical bar boundaries, not just an equal-note-count proxy.
    Returns (start_idx, end_idx) index ranges into `ids`, in order. Notes
    whose midi_idx isn't found in any bar window (shouldn't normally happen)
    are dropped, same convention as everywhere else -- a partial match is
    better than crashing on an edge case."""
    concat_dict, *_ = concatenate_parts(piece_dict)
    windows = make_windows(concat_dict, bar_len=BAR_LEN)
    midi_to_window = {}
    for w, (tag, snippet) in enumerate(windows):
        for m in snippet["measures"]:
            for n in m["notes"]:
                midi_to_window[n["midi_idx"]] = w

    id_to_idx = {mid: t for t, mid in enumerate(ids)}
    by_window = {}
    for mid, w in midi_to_window.items():
        if mid in id_to_idx:
            by_window.setdefault(w, []).append(id_to_idx[mid])

    wins = []
    for w in sorted(by_window):
        idxs = sorted(by_window[w])
        # contiguous in `ids`'s time order by construction (bar windows don't
        # interleave), so (min, max+1) is a safe, simple span
        wins.append((idxs[0], idxs[-1] + 1))
    return wins


def build_model(cp):
    from M2BERT.model import MidiModernBERT
    from transformers import AutoConfig
    # local config path avoids the HF hub-cache symlink/offline issues hit in
    # train_contrastive_m2bert.py (2026-08-31) -- falls back to the hub name
    # when no local path is given, unchanged cluster behavior.
    c = AutoConfig.from_pretrained(os.environ.get("M2B_MODERNBERT_CONFIG") or "answerdotai/ModernBERT-base")
    c.vocab_size = 10
    c.max_position_embeddings = MAX_LEN
    c.num_hidden_layers = 12
    c.attention_dropout = 0.1
    c.mlp_dropout = 0.1
    c.pad_token_id = -1
    m = MidiModernBERT(bertConfig=c, e2w=cp.event2word, w2e=cp.word2event)
    m.load_state_dict(torch.load(CKPT, map_location="cpu")["state_dict"])
    m.eval()
    return m


def note_order(ev):
    """M2BERT's own order, with simultaneous runs sorted by pitch to match ours."""
    keys, bar = [], -1
    for e in ev:
        if str(e[0].value) == "New":
            bar += 1
        keys.append((bar, str(e[1].value)))
    out, i = [], 0
    while i < len(ev):
        j = i
        while j + 1 < len(ev) and keys[j + 1] == keys[i]:
            j += 1
        out.extend(sorted(range(i, j + 1), key=lambda k: int(ev[k][2].value)))
        i = j + 1
    return out


def embed_piece(model, cp, midi_path):
    """-> (n_notes, hidden) per-note embeddings in M2BERT's event order."""
    ev = cp.extract_events_stretch_to_4_4(midi_path)
    if not ev:
        return None, None
    words = [[cp.event2word[e.name]["{} {}".format(e.name, e.value)] for e in tup] for tup in ev]
    n = len(words)
    chunks = []
    for i in range(0, n, MAX_LEN):
        c = words[i:i + MAX_LEN]
        if len(c) < MAX_LEN:
            c = c + [cp.pad_word] * (MAX_LEN - len(c))
        chunks.append(c)
    feats = []
    with torch.no_grad():
        for c in chunks:
            ids = torch.tensor(np.array([c], dtype=np.int64))
            hs = model(ids, output_hidden_states=True)["hidden_states"]
            feats.append(hs[LAYER][0].cpu().numpy())      # (MAX_LEN, hidden)
    return np.concatenate(feats, axis=0)[:n], ev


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
    from data_creation.prepare_data.model import CP
    pieces = sys.argv[1:] or QUALIFYING_26
    cp = CP(DICT)
    model = build_model(cp)
    print("model loaded", flush=True)

    acc, agrees, npat = [], [], []
    dump = PatternDump(os.environ.get('M2B_OUT_DIR'), os.environ.get('M2B_LABEL', 'm2bert'))
    retr_acc = []   # (ari, pwF1, mAP, MRR) per piece, labeled-window subset only
    for p in pieces:
        t0 = time.time()
        try:
            midi = os.path.join(URP, p, p + ".mid")
            if not os.path.exists(midi):
                print("  !!! %s: no .mid" % p, flush=True); continue
            H, ev = embed_piece(model, cp, midi)
            if H is None:
                continue
            order = note_order(ev)
            H = H[order]
            m_pitch = [int(ev[k][2].value) for k in order]

            piece_dict = load_piece(p)
            lookup = _note_lookup(piece_dict)
            ours = sorted(lookup.items(), key=lambda kv: kv[1])   # (id,(onset,pitch)) time order
            ids = [k for k, _ in ours]
            o_pitch = [int(v[1]) for _, v in ours]

            n = min(len(m_pitch), len(o_pitch))
            agree = sum(1 for a, b in zip(m_pitch[:n], o_pitch[:n]) if a == b) / max(n, 1)
            agrees.append(agree)
            if agree < MIN_AGREE:
                print("  skip %s (alignment %.1f%% below threshold)" % (p, agree * 100), flush=True)
                continue
            H, ids = H[:n], ids[:n]

            # SAME downstream pipeline as ours: n-note windows, mean pool, cluster
            if WINDOW_UNIT == "bar":
                wins = bar_windows_for_ids(piece_dict, ids)
            else:
                wins = [(s, min(s + N_NOTES, n)) for s in range(0, n - N_NOTES + 1, N_NOTES)]
            if len(wins) < 3:
                continue
            emb = np.stack([H[a:b].mean(axis=0) for a, b in wins])
            emb = emb - emb.mean(axis=0, keepdims=True)
            nr = np.linalg.norm(emb, axis=1, keepdims=True); nr[nr == 0] = 1.0
            emb = emb / nr
            sim = emb @ emb.T
            labels = cluster_windows(sim, pick_threshold(sim))

            # retrieval metrics: same true-label convention and same score()/
            # print_retrieval_metrics() functions the PatternGraph pipeline uses,
            # so these numbers sit directly beside the ones in window_level_26avg.py.
            note_to_motif = load_annotations(p)
            true_labels = true_labels_for_windows(wins, ids, note_to_motif)
            n_labeled = sum(1 for l in true_labels if l is not None)
            if n_labeled >= 3:
                labeled_idx = [i for i, l in enumerate(true_labels) if l is not None]
                tl_sub = [true_labels[i] for i in labeled_idx]
                cl_sub = [labels[i] for i in labeled_idx]
                ari, pw, macro, topk = retrieval_score(tl_sub, cl_sub, f"m2bert {p}")
                rr = print_retrieval_metrics(true_labels, sim, f"m2bert {p}")
                if rr is not None:
                    retr_acc.append((ari, pw["f1"], rr["map"], rr["mrr"]))

            by = {}
            for (a, b), c in zip(wins, labels):
                occ = sorted(lookup[ids[t]] for t in range(a, b))
                if occ:
                    by.setdefault(int(c), []).append(occ)
            est = [v for v in by.values() if len(v) >= 2]
            npat.append(len(est))
            dump.add(p, est)
            s = score(true_patterns_for_mir_eval(piece_dict, p), est)
            if s:
                acc.append(s)
            print("  %-30s n=%5d align=%5.1f%% pats=%3d  Est=%.3f Occ=%.3f 3L=%.3f (%.0fs)"
                  % (p, n, agree * 100, len(est), s[0] if s else 0, s[1] if s else 0,
                     s[2] if s else 0, time.time() - t0), flush=True)
        except Exception as e:
            print("  !!! %s: %s: %s" % (p, type(e).__name__, e), flush=True)

    dump.save()
    print("\n" + "=" * 84)
    print("M2BERT BASELINE  (ours 0.344 | SIATEC-BB 0.296 | VMO 0.136)")
    print("=" * 84)
    result = {}
    if acc:
        a = np.mean(acc, axis=0)
        nz = sum(1 for x in acc if x[1] > 0)
        print("  Est=%.3f  Occ=%.3f  3L=%.3f   Occ>0 %d/%d   pats/piece=%.0f"
              % (a[0], a[1], a[2], nz, len(acc), np.mean(npat)))
        print("    Est P=%.3f R=%.3f  Occ P=%.3f R=%.3f  3L P=%.3f R=%.3f"
              % (a[3], a[4], a[5], a[6], a[7], a[8]))
        print("  mean note-alignment with our pipeline: %.1f%%" % (100 * np.mean(agrees)))
        result.update(est=a[0], occ=a[1], tl=a[2],
                      est_p=float(a[3]), est_r=float(a[4]),
                      occ_p=float(a[5]), occ_r=float(a[6]),
                      tl_p=float(a[7]), tl_r=float(a[8]),
                      nonzero=nz, n=len(acc),
                      mean_patterns=float(np.mean(npat)),
                      mean_alignment=float(np.mean(agrees)))
    if retr_acc:
        r = np.mean(retr_acc, axis=0)
        print("  [retrieval, %d/%d pieces had >=3 labeled windows]  ARI=%+.4f  Pairwise F1=%.4f  mAP=%.4f  MRR=%.4f"
              % (len(retr_acc), len(acc) or len(retr_acc), r[0], r[1], r[2], r[3]))
        result.update(ari=float(r[0]), pw_f1=float(r[1]), map_=float(r[2]), mrr=float(r[3]),
                      n_retrieval=len(retr_acc))
    if result:
        os.makedirs(os.environ.get("M2B_OUT_DIR", os.getcwd()), exist_ok=True)
        out = os.path.join(os.environ.get("M2B_OUT_DIR", os.getcwd()), "baseline_m2bert.json")
        json.dump(result, open(out, "w"), indent=2)
        print("\nwrote " + out)


if __name__ == "__main__":
    main()
