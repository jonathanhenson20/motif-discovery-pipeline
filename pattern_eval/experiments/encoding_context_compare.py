#!/usr/bin/env python3
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import os
EVAL_ROOT = _P.EVAL_ROOT  # dataset/, checkpoints/, moemb/ -- see paths.py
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

# (repo code folders are on sys.path via paths.add_code_paths())
import torch
from torch_geometric.data import Batch

from urpattern_eval import (
    load_model, load_pool, pool_embedding,
    get_embeddings_whole_piece, get_embeddings_padded_context,
    load_piece, load_annotations, est_occ_thr_metrics,
    true_patterns_for_mir_eval, _note_lookup,
    make_windows, make_note_count_windows,
    auto_threshold, cluster_windows, pick_threshold, DEVICE,
)
from urpattern_eval_concatenated import concatenate_parts, build_graph
from qualifying_pieces import QUALIFYING_26
import mir_eval.pattern as mp

PRETRAIN = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt")
V19      = _P.run_path("40songs_1bar_v19/backbone_finetuned.ckpt")
CFG      = _os.path.join(_P.PRETRAIN_HOME, "graph_edge_pretrain_dpitch_fixed/config.yaml")

# The 2026-08-22 TISMIR backbone. Its config drops is_vertical/drum_pair and adds
# edge_kind, so it needs RAModel on the ismir2026 branch -- on which PRETRAIN and
# V19 above will NOT load, since build_candidates no longer produces the edge
# fields their configs declare. Pick one era per run.
TISMIR     = os.path.join(EVAL_ROOT, "checkpoints/tismir/epoch37-step357826-val_loss3.4517.ckpt")
TISMIR_CFG = os.path.join(EVAL_ROOT, "checkpoints/tismir/config.yaml")

V24 = os.path.join(EVAL_ROOT, "checkpoints/v24/backbone_finetuned.ckpt")
V25 = os.path.join(EVAL_ROOT, "checkpoints/v25/backbone_finetuned.ckpt")
V26 = os.path.join(EVAL_ROOT, "checkpoints/v26/backbone_finetuned.ckpt")  # note-count windows (3-7 notes), new augmentation pool
V27 = os.path.join(EVAL_ROOT, "checkpoints/v27/backbone_finetuned.ckpt")  # 1-bar windows (v25 recipe), new augmentation pool
V28 = os.path.join(EVAL_ROOT, "checkpoints/v28/backbone_finetuned.ckpt")  # variable TIME-span windows (1 beat .. 2 bars, continuous draw, min 3 notes), new augmentation pool
# 2026-10-13 follow-up runs -- not yet assigned vNN names, point directly at
# the cluster's ~/contrastive/runs/ instead of copying into checkpoints/
# (these paths are valid on bluehive as soon as each training job writes its
# checkpoint, so an sbatch eval job with --dependency=afterok can read them
# immediately with no manual copy step / race condition).
NOTEWIN_V2 = _P.run_path("40songs_notewin_v2/backbone_finetuned.ckpt")  # note-count windows widened 3-7 -> 2-9
TIMEWIN_V2 = _P.run_path("40songs_timewin_v2/backbone_finetuned.ckpt")  # v28's time-window recipe + rest-fraction fix + widened floor/ceiling
PAD1BEAT   = _P.run_path("40songs_pad1beat/backbone_finetuned.ckpt")    # current recipe + pad_beats=1.0
PAD1BAR    = _P.run_path("40songs_pad1bar/backbone_finetuned.ckpt")     # current recipe + pad_bars=1.0
WEIGHTED_NOPAD   = _P.run_path("40songs_weighted_nopad/backbone_finetuned.ckpt")    # note windows, frequency-weighted draw, no padding
WEIGHTED_PADREAL = _P.run_path("40songs_weighted_padreal/backbone_finetuned.ckpt")  # + note-proportional padding, real (untransformed)
WEIGHTED_PADCROP = _P.run_path("40songs_weighted_padcrop/backbone_finetuned.ckpt")  # + note-proportional padding, transform-then-crop
RELEVANT_NOPAD   = _P.run_path("40songs_relevant_nopad/backbone_finetuned.ckpt")    # note windows, flat draw, relevance-filtered datasets, no padding
RELEVANT_PADREAL = _P.run_path("40songs_relevant_padreal/backbone_finetuned.ckpt")  # + note-proportional padding, real (untransformed)
RELEVANT_PADCROP = _P.run_path("40songs_relevant_padcrop/backbone_finetuned.ckpt")  # + note-proportional padding, transform-then-crop
PADCROP_ISOLATED = _P.run_path("40songs_padcrop_isolated/backbone_finetuned.ckpt")  # notewin_v2 recipe + pad_crop fraction=0.5, no second variable
PADCROP_FRAC025  = _P.run_path("40songs_padcrop_frac025/backbone_finetuned.ckpt")   # same, fraction=0.25
# 2026-10-19: timewin_v2's recipe combined with each note-axis lever that
# already helped, tested on the time-window axis for the first time.
TIMEWIN_WEIGHTED = _P.run_path("40songs_timewin_weighted/backbone_finetuned.ckpt")  # + frequency-weighted span draw, widened to 32 beats
TIMEWIN_RELEVANT = _P.run_path("40songs_timewin_relevant/backbone_finetuned.ckpt")  # + dataset-relevance filtering (5 of 9 datasets)
TIMEWIN_PADREAL  = _P.run_path("40songs_timewin_padreal/backbone_finetuned.ckpt")   # + note-proportional padding, real (untransformed)
TIMEWIN_PADCROP  = _P.run_path("40songs_timewin_padcrop/backbone_finetuned.ckpt")   # + note-proportional padding, transform-then-crop
# 2026-10-26/27: mentor-directed architecture change -- weighted_padcrop's
# exact recipe (note-count windows, frequency-weighted draw, 50%-fraction
# transform-crop padding), but polyphonic input (--keep-all-voices, never
# melody-extracted, 5 of 9 datasets confirmed genuinely multi-voice) +
# transforms restricted to the piece's detected key (--diatonic-only:
# sp_pt/ci -> pa_tt/di, off-scale-gated; windows with no detected key
# dropped). Single-variable-at-a-time comparison against weighted_padcrop.
POLY_DIATONIC = _P.run_path("40songs_poly_diatonic/backbone_finetuned.ckpt")
# 2026-10-27 follow-ups to poly_diatonic, which lost on every discovery/
# retrieval metric vs. weighted_padcrop but confounded THREE variables at
# once (voices, diatonic transforms, AND a 9->5 dataset-pool shrink):
ALLVOICES = _P.run_path("40songs_allvoices/backbone_finetuned.ckpt")           # keep-all-voices against the FULL 9-dataset pool (no --diatonic-only), isolating voices alone with no pool-size confound
POLY_DIATONIC_MOREDATA = _P.run_path("40songs_poly_diatonic_moredata/backbone_finetuned.ckpt")  # poly_diatonic's exact recipe, but the 4 small polyphonic datasets maxed to their real sizes (53/44/22/44) and pop909 raised 40->150
WEIGHTED_PADCROP_WHOLEPIECE = _P.run_path("40songs_weighted_padcrop_wholepiece/backbone_finetuned.ckpt")  # weighted_padcrop's exact recipe, but --pad-whole-piece instead of --note-pad-fraction 0.5 (context baked into TRAINING, not just swapped in at eval -- see bps_m2bert_investigation.txt on why eval-only whole-piece encoding alone hurt)
WEIGHTED_PADCROP_WHOLEPIECE_FAST = _P.run_path("10songs_weighted_padcrop_wholepiece_fast/backbone_finetuned.ckpt")  # same as weighted_padcrop_wholepiece but --max-songs-per-dataset 10 --epochs 10 (was 40/25) -- the full-scope run was going to take ~21h against a 12h budget, killed and replaced with this smaller-scope version (~2h)
WEIGHTED_PADCROP_WHOLEPIECE_V2 = _P.run_path("40songs_weighted_padcrop_wholepiece_v2/backbone_finetuned.ckpt")  # same as weighted_padcrop_wholepiece but --max-windows-per-song 10 (full 40-songs-per-dataset diversity kept, unlike _fast which cut songs -- this caps windows/song instead, measured ~4.8h for the full 25 epochs vs ~21h uncapped)
# 2026-11-12: mentor's new RAModel pretrain backbone (not one of our own
# contrastive fine-tunes) -- REINFORCE-trained edge selection (edge_mode=
# reinforce, scorer_arch=role_pair, k_top_horizontal=10, k_top_vertical=10)
# over much narrower candidate windows (1 bar / 12 vertical units, vs
# tismir's 4 bar / 24) than every other checkpoint here. Architecture
# genuinely differs from TISMIR_CFG (new edge_pred fields) -- MUST use its
# own cfg (confirmed via submit_check_rl_h10v10.sh: missing=0 unexpected=0
# only with this cfg, same "wrong-arch-shows-as-missing" failure mode
# load_model's own docstring warns about for the dpitch-fixed backbones).
RL_H10V10     = os.path.join(EVAL_ROOT, "checkpoints/RL_h10v10/epoch67-step695000-val_loss2.1732.ckpt")
RL_H10V10_CFG = os.path.join(EVAL_ROOT, "checkpoints/RL_h10v10/config.yaml")
# 2026-11-12: our own contrastive fine-tunes OF RL_h10v10 (same 5 recipes
# already run on tismir -- v25/note-correspondence, timewin_v2/varied
# windows, weighted_padcrop, poly_diatonic, allvoices -- see each
# submit_contrastive_rl_h10v10_*.sh for the exact flags). Fine-tuning
# preserves the base architecture, so these use RL_H10V10_CFG too, not
# TISMIR_CFG.
RL_H10V10_V25NOTELOSS     = _P.run_path("rl_h10v10_v25noteloss/backbone_finetuned.ckpt")
RL_H10V10_TIMEWIN         = _P.run_path("rl_h10v10_timewin/backbone_finetuned.ckpt")
RL_H10V10_WEIGHTED_PADCROP = _P.run_path("rl_h10v10_weighted_padcrop/backbone_finetuned.ckpt")
RL_H10V10_POLY_DIATONIC   = _P.run_path("rl_h10v10_poly_diatonic/backbone_finetuned.ckpt")
RL_H10V10_ALLVOICES       = _P.run_path("rl_h10v10_allvoices/backbone_finetuned.ckpt")
# weighted_padcrop recipe + hierarchical/soft-target --transform-weight-table
# (2026-11-13, see submit_measure_transform_similarity_rl_h10v10.sh / dataset.
# TRANSFORM_CL_WEIGHT) -- A/B test against flat-InfoNCE rl_h10v10_weighted_padcrop.
RL_H10V10_WEIGHTED_PADCROP_HIER = _P.run_path("rl_h10v10_weighted_padcrop_hier/backbone_finetuned.ckpt")
_KNOWN = {
    "pretrain": (PRETRAIN, CFG),
    "v19":      (V19, CFG),
    "tismir":   (TISMIR, TISMIR_CFG),   # tismir backbone, no CL
    "v24":      (V24, TISMIR_CFG),      # tismir + window-level CL (control)
    "v25":      (V25, TISMIR_CFG),      # tismir + window CL + note-correspondence loss (Stage B)
    "v26":      (V26, TISMIR_CFG),      # note-unit windows + new augmentation pool
    "v27":      (V27, TISMIR_CFG),      # 1-bar windows + new augmentation pool (vs v25)
    "notewin_v2": (NOTEWIN_V2, TISMIR_CFG),
    "timewin_v2": (TIMEWIN_V2, TISMIR_CFG),
    "pad1beat":   (PAD1BEAT, TISMIR_CFG),
    "pad1bar":    (PAD1BAR, TISMIR_CFG),
    "weighted_nopad":   (WEIGHTED_NOPAD, TISMIR_CFG),
    "weighted_padreal": (WEIGHTED_PADREAL, TISMIR_CFG),
    "weighted_padcrop": (WEIGHTED_PADCROP, TISMIR_CFG),
    "relevant_nopad":   (RELEVANT_NOPAD, TISMIR_CFG),
    "relevant_padreal": (RELEVANT_PADREAL, TISMIR_CFG),
    "relevant_padcrop": (RELEVANT_PADCROP, TISMIR_CFG),
    "padcrop_isolated": (PADCROP_ISOLATED, TISMIR_CFG),
    "padcrop_frac025":  (PADCROP_FRAC025, TISMIR_CFG),
    "v28":      (V28, TISMIR_CFG),      # variable time-span windows (1 beat .. 2 bars) + new augmentation pool
    "timewin_weighted": (TIMEWIN_WEIGHTED, TISMIR_CFG),
    "timewin_relevant": (TIMEWIN_RELEVANT, TISMIR_CFG),
    "timewin_padreal":  (TIMEWIN_PADREAL, TISMIR_CFG),
    "timewin_padcrop":  (TIMEWIN_PADCROP, TISMIR_CFG),
    "poly_diatonic": (POLY_DIATONIC, TISMIR_CFG),
    "allvoices": (ALLVOICES, TISMIR_CFG),
    "poly_diatonic_moredata": (POLY_DIATONIC_MOREDATA, TISMIR_CFG),
    "weighted_padcrop_wholepiece": (WEIGHTED_PADCROP_WHOLEPIECE, TISMIR_CFG),
    "weighted_padcrop_wholepiece_fast": (WEIGHTED_PADCROP_WHOLEPIECE_FAST, TISMIR_CFG),
    "weighted_padcrop_wholepiece_v2": (WEIGHTED_PADCROP_WHOLEPIECE_V2, TISMIR_CFG),
    "rl_h10v10": (RL_H10V10, RL_H10V10_CFG),
    "rl_h10v10_v25noteloss": (RL_H10V10_V25NOTELOSS, RL_H10V10_CFG),
    "rl_h10v10_timewin": (RL_H10V10_TIMEWIN, RL_H10V10_CFG),
    "rl_h10v10_weighted_padcrop": (RL_H10V10_WEIGHTED_PADCROP, RL_H10V10_CFG),
    "rl_h10v10_poly_diatonic": (RL_H10V10_POLY_DIATONIC, RL_H10V10_CFG),
    "rl_h10v10_allvoices": (RL_H10V10_ALLVOICES, RL_H10V10_CFG),
    "rl_h10v10_weighted_padcrop_hier": (RL_H10V10_WEIGHTED_PADCROP_HIER, RL_H10V10_CFG),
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
    return cluster_windows(sim, pick_threshold(sim))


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
    est_f, est_p, est_r = mp.establishment_FPR(ref, est)
    occ_f, occ_p, occ_r = mp.occurrence_FPR(ref, est)
    tl_f, tl_p, tl_r = mp.three_layer_FPR(ref, est)
    # indices 0-2 (F1-only) kept first for every pre-existing a[0]/a[1]/a[2]
    # caller; P/R appended after so np.mean(acc, axis=0) still macro-averages
    # correctly and nothing downstream needs to change shape assumptions.
    return (est_f, occ_f, tl_f, est_p, est_r, occ_p, occ_r, tl_p, tl_r)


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
