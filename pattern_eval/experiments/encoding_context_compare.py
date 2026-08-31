#!/usr/bin/env python3
"""
Does encoding CONTEXT change Est/Occ/3L, and does merging still help at a
sensible window size?

Three encodings, each producing one embedding per window, differing ONLY in
what surrounding material the encoder could see when computing a note's
representation. Pooling is identical across all three (load_pool's attention
gate when the checkpoint has one), so the comparison isolates context:

  per_window     each window encoded alone -- current pipeline, the baseline
  whole_piece    entire piece encoded as ONE graph, then per-window rows pooled
  padded         each window encoded with +/-4 beats of context, pad discarded

crossed with two window sizes and three occurrence-formatting rules:

  1bar / 5note              (1-beat is excluded -- Occ-F 0.118 vs 0.338 at 1bar)
  per_window / merge_runs / merge_gap1

Why re-test whole_piece: it was previously rejected for diluting Intra-motif
similarity on v8, but that is a window-level metric we now know is measuring
something else (ARI is scored only on labelled windows; Est-F is beaten by a
trivial baseline on 26/26 pieces). Whole-piece encoding was motivated by
boundary PHASE alignment, and extent is exactly what Occ-F is sensitive to,
so it has never been tested against the metric that matters.
"""
import sys, os, json, time
from collections import defaultdict
import numpy as np

sys.path.insert(0, "/home/jhenson3/transformations/pitch_transformations")

import torch
from torch_geometric.data import Batch

from urpattern_eval import (
    load_model, load_pool, pool_embedding,
    get_embeddings_whole_piece, get_embeddings_padded_context,
    load_piece, load_annotations, est_occ_thr_metrics,
    true_patterns_for_mir_eval, _note_lookup,
    make_windows, make_note_count_windows,
    auto_threshold, cluster_windows, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

PRETRAIN = "/home/jhenson3/runs/graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt"
V19      = "/home/jhenson3/contrastive/runs/40songs_1bar_v19/backbone_finetuned.ckpt"
CFG      = "/home/jhenson3/runs/graph_edge_pretrain_dpitch_fixed/config.yaml"

# The 2026-08-22 TISMIR backbone. Its config drops is_vertical/drum_pair and adds
# edge_kind, so it needs RAModel on the ismir2026 branch -- on which PRETRAIN and
# V19 above will NOT load, since build_candidates no longer produces the edge
# fields their configs declare. Pick one era per run.
TISMIR     = "/scratch/jhenson3/runs/4bar-2beat-rhythm-pitch-top20/epoch37-step357826-val_loss3.4517.ckpt"
TISMIR_CFG = "/scratch/jhenson3/runs/4bar-2beat-rhythm-pitch-top20/config.yaml"

V24 = "/home/jhenson3/contrastive/runs/40songs_1bar_v24_tismir_cpu/backbone_finetuned.ckpt"
V25 = "/home/jhenson3/contrastive/runs/40songs_1bar_v25_noteloss_cpu/backbone_finetuned.ckpt"
V26 = "/home/jhenson3/contrastive/runs/v26/backbone_finetuned.ckpt"       # note-count windows (3-7 notes), new augmentation pool
V27 = "/home/jhenson3/contrastive/runs/v27/backbone_finetuned.ckpt"       # 1-bar windows (v25 recipe), new augmentation pool
_KNOWN = {
    "pretrain": (PRETRAIN, CFG),
    "v19":      (V19, CFG),
    "tismir":   (TISMIR, TISMIR_CFG),   # tismir backbone, no CL
    "v24":      (V24, TISMIR_CFG),      # tismir + window-level CL (control)
    "v25":      (V25, TISMIR_CFG),      # tismir + window CL + note-correspondence loss (Stage B)
    "v26":      (V26, TISMIR_CFG),      # note-unit windows + new augmentation pool
    "v27":      (V27, TISMIR_CFG),      # 1-bar windows + new augmentation pool (vs v25)
}
# Default is the current backbone. "pretrain"/"v19" are the pre-ismir2026 era and
# will NOT load while RAModel is on that branch -- kept only for the record.
CKPTS = [(n, *_KNOWN[n]) for n in os.environ.get("ENC_CKPTS", "tismir").split(",")]

def _parse_window(name):
    """'5note' -> n_notes=5 ; '1bar' -> bar_len=1"""
    if name.endswith("note"):
        return dict(n_notes=int(name[:-4]))
    if name.endswith("bar"):
        return dict(bar_len=int(name[:-3]))
    raise ValueError(f"unrecognised window spec: {name!r} (expected e.g. '5note' or '1bar')")


# all overridable from the environment, comma-separated
ENCODINGS = os.environ.get("ENC_ENCODINGS", "per_window,whole_piece,padded").split(",")
FORMATS   = os.environ.get("ENC_FORMATS", "per_window,merge_runs,merge_gap1").split(",")
WINDOWS   = [(w, _parse_window(w))
             for w in os.environ.get("ENC_WINDOWS", "1bar,5note").split(",")]
# blended      -- all voices in one graph, windows span simultaneous notes
# concatenated -- voices re-timed to play sequentially, then windowed (default)
# split        -- each voice windowed separately, all windows clustered together
VOICES = os.environ.get("ENC_VOICES", "concatenated").split(",")


def voice_variants(piece_dict, voicing):
    """-> list of piece-dicts to window. `split` yields one per part."""
    if voicing == "blended":
        return [piece_dict]
    if voicing == "concatenated":
        return [concatenate_parts(piece_dict)[0]]
    if voicing == "split":
        parts = sorted({n.get("part", 0) for m in piece_dict["measures"] for n in m["notes"]})
        out = []
        for pid in parts:
            ms = []
            for m in piece_dict["measures"]:
                notes = [n for n in m["notes"] if n.get("part", 0) == pid]
                if notes:
                    ms.append({**m, "notes": notes})
            if ms:
                out.append({**piece_dict, "measures": ms})
        return out or [piece_dict]
    raise ValueError(f"unknown voice handling: {voicing!r}")


def make_win(concat_dict, bar_len=None, n_notes=None):
    if n_notes is not None:
        return make_note_count_windows(concat_dict, n_notes=n_notes)
    return make_windows(concat_dict, bar_len=bar_len)


def embed(model, pool, concat_dict, windows, encoding):
    """-> list of (embedding or None), aligned with `windows`."""
    if encoding == "whole_piece":
        return [e for _, e in get_embeddings_whole_piece(model, concat_dict, windows, pool=pool)]
    if encoding == "padded":
        return [e for _, e in get_embeddings_padded_context(model, concat_dict, windows,
                                                             pad_beats=4.0, pool=pool)]
    out = []
    for _tag, snippet in windows:                       # per_window: current pipeline
        data = build_graph(snippet)
        if data is None:
            out.append(None); continue
        batch = Batch.from_data_list([data]).to(DEVICE)
        with torch.no_grad():
            h = model._shared_step(batch, infer=True)["h"]
        out.append(pool_embedding(h, pool).cpu().numpy())
    return out


def cluster(embs):
    emb = np.stack(embs)
    emb_c = emb - emb.mean(axis=0, keepdims=True)
    n = np.linalg.norm(emb_c, axis=1, keepdims=True); n[n == 0] = 1.0
    emb_n = emb_c / n
    sim = emb_n @ emb_n.T
    return cluster_windows(sim, auto_threshold(sim))


def patterns(piece_dict, snippets, labels, mode):
    """Occurrence formatting -- identical logic to merge_occurrences_test.py."""
    lookup = _note_lookup(piece_dict)
    by_cluster = defaultdict(list)
    n = len(snippets)

    def emit(cid, snips):
        idx = {x["midi_idx"] for s in snips for m in s["measures"] for x in m["notes"]}
        occ = sorted(lookup[i] for i in idx if i in lookup)
        if occ:
            by_cluster[cid].append(occ)

    if mode == "per_window":
        for s, c in zip(snippets, labels):
            emit(c, [s])
        return list(by_cluster.values())

    i = 0
    while i < n:
        j = i
        while j + 1 < n:
            if labels[j + 1] == labels[i]:
                j += 1
            elif mode == "merge_gap1" and j + 2 < n and labels[j + 2] == labels[i]:
                j += 2
            else:
                break
        emit(labels[i], snippets[i:j + 1])
        i = j + 1
    return list(by_cluster.values())


def score(ref, est):
    if not ref or not est:
        return None
    return (mp.establishment_FPR(ref, est)[0],
            mp.occurrence_FPR(ref, est)[0],
            mp.three_layer_FPR(ref, est)[0])


def main():
    pieces = sys.argv[1:] or QUALIFYING_26
    results = {}

    for ck_name, ck, ck_cfg in CKPTS:
        print(f"\n{'#'*72}\n# checkpoint: {ck_name}\n{'#'*72}", flush=True)
        model = load_model(ck, ck_cfg)
        pool = load_pool(ck)
        for voicing in VOICES:
          for win_name, win_kw in WINDOWS:
            for enc in ENCODINGS:
                key = f"{ck_name}|{voicing}|{win_name}|{enc}"
                acc = {f: [] for f in FORMATS}
                t0 = time.time()
                for p in pieces:
                    try:
                        piece_dict = load_piece(p)
                        snippets, embs = [], []
                        # `split` embeds each voice separately but clusters all
                        # of its windows together, so cross-voice recurrence is
                        # still discoverable.
                        for sub in voice_variants(piece_dict, voicing):
                            w = make_win(sub, **win_kw)
                            if not w:
                                continue
                            e = embed(model, pool, sub, w, enc)
                            for (_, sn), em in zip(w, e):
                                if em is not None:
                                    snippets.append(sn); embs.append(em)
                        if len(embs) < 3:
                            continue
                        labels = cluster(embs)
                        ref = true_patterns_for_mir_eval(piece_dict, p)
                        for f in FORMATS:
                            s = score(ref, patterns(piece_dict, snippets, list(labels), f))
                            if s:
                                acc[f].append(s)
                    except Exception as e:
                        print(f"    !!! {p} [{key}]: {type(e).__name__}: {e}", flush=True)
                results[key] = {f: (list(np.mean(v, axis=0)) + [sum(1 for x in v if x[1] > 0), len(v)])
                                for f, v in acc.items() if v}
                print(f"\n  {key}   ({time.time()-t0:.0f}s)", flush=True)
                for f in FORMATS:
                    r = results[key].get(f)
                    if r:
                        print(f"    {f:12s} Est={r[0]:.3f}  Occ={r[1]:.3f}  3L={r[2]:.3f}"
                              f"   Occ>0 {int(r[3])}/{int(r[4])}", flush=True)
        del model

    print(f"\n{'='*80}\nSUMMARY  (report baseline, 1-beat per_window: Est 0.470 Occ 0.118)\n{'='*80}")
    print(f"{'config':38s} {'Est':>6} {'Occ':>6} {'3L':>6}  {'Occ>0':>7}")
    for key in sorted(results):
        for f in FORMATS:
            r = results[key].get(f)
            if r:
                print(f"{key+'|'+f:38s} {r[0]:6.3f} {r[1]:6.3f} {r[2]:6.3f}  {int(r[3]):3d}/{int(r[4]):-3d}")

    out = os.path.join(os.environ.get("ENC_OUT_DIR", os.getcwd()), "encoding_context_compare.json")
    json.dump(results, open(out, "w"), indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
