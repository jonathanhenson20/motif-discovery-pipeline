#!/usr/bin/env python3
"""
urpattern_eval_polyphonic.py

Polyphonic-aware variant of urpattern_eval.py: instead of embedding one
blended graph across all simultaneous voices in a window (which is what the
model was never trained to represent -- see dataset.py's extract_melody_notes,
which reduces every contrastive training window to a single top-voice line),
this splits the piece into several monophonic streams FIRST, runs the
existing single-voice windowing/embedding pipeline on each stream
independently, then reports THREE separate summaries instead of one blended
"pooled" number:

  per-part    -- Gap/Intra/Inter/ARI/pairwise/retrieval computed using ONLY
                 windows from the same stream (same part, or same derived
                 voice for Schoenberg-style pieces). The primary, most
                 trustworthy diagnostic: does the model recognize motifs
                 within one voice?
  cross-track -- Gap/Intra/Inter ONLY (no ARI -- doesn't have a clean
                 per-window-cluster-assignment framing restricted to a pair
                 subset), computed using ONLY window pairs from DIFFERENT
                 streams. Does the model recognize the same motif recurring
                 in a different instrument?

There's no separate "pooled" (all streams blended into one number) summary --
per-part + cross-track together already contain everything pooled would show,
without conflating within-voice and cross-voice signal into one number that's
harder to diagnose (see the Corelli discussion: within-part elided/overlapping
annotations already made per-part noisy on their own; blending in cross-track
pairs on top compounds that instead of isolating it).

Windows with 2+ overlapping true motif labels (elision -- a note can
legitimately belong to more than one motif, see load_annotations) are
included in Gap/Intra/Inter via set intersection, but excluded from
ARI/pairwise/retrieval, which need one unambiguous label per window and have
no way to score a window against two simultaneously-true answers.

Two split modes:
  --split_mode by_part      -- real separate instrument tracks (chamber
      music: Corelli, Mozart). Clean, no reassignment needed.
  --split_mode rank_voices  -- single track with real internal polyphony
      (Schoenberg: one piano, 2 hands, real chords within each hand). Derives
      up to 4 monophonic streams by pitch rank + continuity. See
      voice_extraction.py.

Usage:
    python urpattern_eval_polyphonic.py --piece Corelli-op3-1-2 --split_mode by_part \
        --checkpoint <ckpt> --labels contrastive_dpitch_v5 --threshold 0.10 \
        --bar_len 1 --output_dir <dir>
"""

from __future__ import annotations

import argparse
import os

import numpy as np
from sklearn.metrics import adjusted_rand_score

from voice_extraction import split_by_part, derive_rank_voices
from urpattern_eval import (
    load_piece, load_annotations, make_windows, make_beat_windows,
    motif_label_set, dominant_motif, window_span, plot_pattern_timeline, true_motif_runs,
    drop_pickup_measure, est_occ_thr_metrics,
    load_model, get_embedding, cluster_windows, dominant_measure_dur, _parse_beat_len_arg,
    load_proj_head, apply_proj_head, load_pool,
    auto_threshold, _parse_threshold_arg, make_beat_windows_meter_aware,
    pairwise_classification_metrics_multilabel, retrieval_metrics_multilabel, cosine_sim_matrix,
)


def build_pooled_windows(streams: dict, note_to_motif: dict, args):
    """For each stream's piece_dict, build windows + per-window motif label
    SET (motif_label_set is correct here since each stream is already
    single-voice -- no per-part grouping needed). Also computes a single
    "dominant" label per window (via dominant_motif) purely for the pattern
    map's display -- Gap/ARI scoring elsewhere always uses the full set, this
    is only so an ambiguous (2+ label) window still has ONE representative
    color to plot rather than needing a whole separate visual encoding for
    the rare elision case. Returns pooled (stream_name, window_tag, snippet,
    label_set, dominant_label) tuples across all streams."""
    pooled = []
    for stream_name, piece_dict in streams.items():
        if getattr(args, "meter_aware_bars", None) is not None:
            windows = make_beat_windows_meter_aware(piece_dict, n_bars=args.meter_aware_bars,
                                                     step_beats=args.beat_step)
        elif args.beat_len is not None:
            windows = make_beat_windows(piece_dict, beat_len=args.beat_len, step=args.beat_step)
        else:
            windows = make_windows(piece_dict, bar_len=args.bar_len, step=args.step)
        for window_tag, snippet in windows:
            label_set = motif_label_set(snippet, note_to_motif, args.min_fraction)
            dominant_label = dominant_motif(snippet, note_to_motif, args.min_fraction)
            span = window_span(snippet)
            pooled.append((stream_name, window_tag, snippet, label_set, dominant_label, span))
    return pooled


def gap_stats(sim, label_sets, indices):
    """Intra/inter-motif similarity over pairs (i, j) both drawn from
    `indices`, matched by set intersection (handles elision -- a window can
    carry more than one true label)."""
    intra, inter = [], []
    for a in range(len(indices)):
        for b in range(a + 1, len(indices)):
            i, j = indices[a], indices[b]
            if not label_sets[i] or not label_sets[j]:
                continue
            if label_sets[i] & label_sets[j]:
                intra.append(sim[i, j])
            else:
                inter.append(sim[i, j])
    return intra, inter


def cross_track_gap_stats(sim, label_sets, stream_names, indices):
    """Same as gap_stats, but only pairs drawn from DIFFERENT streams."""
    intra, inter = [], []
    for a in range(len(indices)):
        for b in range(a + 1, len(indices)):
            i, j = indices[a], indices[b]
            if stream_names[i] == stream_names[j]:
                continue
            if not label_sets[i] or not label_sets[j]:
                continue
            if label_sets[i] & label_sets[j]:
                intra.append(sim[i, j])
            else:
                inter.append(sim[i, j])
    return intra, inter


def write_gap_block(report_f, prefix, intra, inter):
    if intra and inter:
        gap = float(np.mean(intra) - np.mean(inter))
        report_f.write(f"{prefix}Intra-motif sim: {np.mean(intra):.4f}  (n={len(intra)})\n")
        report_f.write(f"{prefix}Inter-motif sim: {np.mean(inter):.4f}  (n={len(inter)})\n")
        report_f.write(f"{prefix}Gap: {gap:+.4f}\n")
        return gap
    report_f.write(f"{prefix}(not enough labeled pairs)\n")
    return None


def ari_block(report_f, prefix, embeddings_indices, label_sets, cluster_labels, indices):
    """ARI restricted to single-labeled windows (true ARI assumes a strict
    partition, so 2+-label/ambiguous windows have no clean way in -- see
    module docstring). Pairwise precision/recall/F1 and retrieval, however,
    use EVERY labeled window including ambiguous ones, via the same set-
    intersection "true same" rule Gap/Intra/Inter already use -- excluding
    ambiguous windows from those specifically had no structural requirement
    behind it, just inherited from ARI's stricter needs. This matters most
    for exactly the pieces/parts where elision is common (see Corelli
    discussion) -- those windows carry real signal that was being thrown
    away for no reason other than convenience.
    """
    single_label = [i for i in indices if len(label_sets[i]) == 1]
    n_ambiguous = sum(1 for i in indices if len(label_sets[i]) > 1)
    if n_ambiguous:
        report_f.write(f"{prefix}({n_ambiguous} ambiguous windows excluded from ARI only -- "
                        f"still included in pairwise/retrieval below)\n")

    if len(single_label) < 2:
        report_f.write(f"{prefix}(not enough unambiguously-labeled windows for ARI)\n")
    else:
        true_labels = [next(iter(label_sets[i])) for i in single_label]
        pred_labels = [cluster_labels[i] for i in single_label]
        ari = adjusted_rand_score(true_labels, pred_labels)
        report_f.write(f"{prefix}ARI (clusters vs true motifs, single-labeled only): {ari:+.4f}\n")

    pw = pairwise_classification_metrics_multilabel(label_sets, cluster_labels, indices)
    if pw["tp"] + pw["fp"] + pw["fn"] + pw["tn"] == 0:
        report_f.write(f"{prefix}(not enough labeled windows for pairwise)\n")
        return
    report_f.write(f"{prefix}Pairwise precision={pw['precision']:.4f} recall={pw['recall']:.4f} "
                    f"F1={pw['f1']:.4f} (tp={pw['tp']} fp={pw['fp']} fn={pw['fn']} tn={pw['tn']})\n")

    retr_rows, n_discovered, k_true = retrieval_metrics_multilabel(label_sets, cluster_labels, indices)
    if k_true == 0:
        return
    report_f.write(f"{prefix}Top-{k_true} retrieval: {n_discovered}/{k_true} true motifs discovered\n")
    for r in retr_rows:
        match = f"motif {r['matched_motif']+1}" if r['matched_motif'] is not None else "no match"
        report_f.write(f"{prefix}  #{r['rank']} cluster {r['cluster']} (size={r['size']}): {match} "
                        f"precision={r['precision']:.2f} recall={r['recall']:.2f}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--piece", required=True)
    parser.add_argument("--split_mode", required=True, choices=["by_part", "rank_voices"])
    parser.add_argument("--checkpoint", nargs="+", required=True)
    parser.add_argument("--labels", nargs="+", required=True)
    parser.add_argument("--bar_len", type=int, default=4)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--beat_len", type=_parse_beat_len_arg, default=None,
                        help="Pass 'auto' to derive from the piece's dominant measure duration.")
    parser.add_argument("--beat_step", type=_parse_beat_len_arg, default=None,
                        help="Pass 'auto' for half of the resolved beat_len.")
    parser.add_argument("--meter_aware_bars", type=int, default=None,
                        help="Window = this many REAL bars, correctly handling a mid-piece meter "
                             "change (e.g. Mozart K465's 3/4->4/4) instead of one fixed beat_len "
                             "for the whole piece. Overrides --beat_len when set; use --beat_step "
                             "for the slide amount (in beats).")
    parser.add_argument("--threshold", type=_parse_threshold_arg, default=0.10,
                        help="Pass 'auto' to derive it per checkpoint from that run's own "
                             "similarity distribution (Otsu's method) instead of a fixed value.")
    parser.add_argument("--min_fraction", type=float, default=0.3)
    parser.add_argument("--use_cached_embeddings", action="store_true")
    parser.add_argument("--proj-ckpts", nargs="+", default=None,
                        help="Per-checkpoint projection-head paths (full_finetuned.ckpt), "
                             "aligned with --checkpoint; '-' for none. See urpattern_eval.py.")
    parser.add_argument("--cfgs", nargs="+", default=None,
                        help="Per-checkpoint config.yaml matching that checkpoint's backbone "
                             "architecture, aligned with --checkpoint; '-' for the default "
                             "(no dpitch field). Required for dpitch-aware checkpoints (v17+ "
                             "use ~/runs/graph_edge_pretrain_dpitch_fixed/config.yaml) -- see "
                             "urpattern_eval.py's load_model() docstring for why.")
    parser.add_argument("--pool-ckpts", nargs="+", default=None, dest="pool_ckpts",
                        help="Per-checkpoint path to load a trained GlobalAttention pooling gate "
                             "from (see urpattern_eval.py's load_pool()), aligned with "
                             "--checkpoint; '-' for mean pooling. Required for checkpoints trained "
                             "with --pool attention (e.g. v19) -- without it, get_embedding "
                             "silently falls back to mean pooling instead of the trained gate.")
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    if args.proj_ckpts is not None:
        assert len(args.proj_ckpts) == len(args.checkpoint), \
            "--proj-ckpts must align 1:1 with --checkpoint (use '-' for none)"
    if args.cfgs is not None:
        assert len(args.cfgs) == len(args.checkpoint), \
            "--cfgs must align 1:1 with --checkpoint (use '-' for default)"
    if args.pool_ckpts is not None:
        assert len(args.pool_ckpts) == len(args.checkpoint), \
            "--pool-ckpts must align 1:1 with --checkpoint (use '-' for mean pooling)"

    output_dir = os.path.expanduser(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    assert len(args.labels) == len(args.checkpoint)

    print(f"Loading {args.piece} (split_mode={args.split_mode})")
    piece_dict = load_piece(args.piece)
    piece_dict = drop_pickup_measure(piece_dict)
    note_to_motif = load_annotations(args.piece)
    if args.beat_len == "auto":
        args.beat_len = dominant_measure_dur(piece_dict)
        print(f"  --beat_len auto -> {args.beat_len} (dominant measure duration)")
    if args.beat_step == "auto":
        args.beat_step = args.beat_len / 2
        print(f"  --beat_step auto -> {args.beat_step} (half of beat_len)")

    streams = split_by_part(piece_dict) if args.split_mode == "by_part" else derive_rank_voices(piece_dict)
    print(f"  streams: {list(streams.keys())}")

    pooled = build_pooled_windows(streams, note_to_motif, args)
    stream_names = [p[0] for p in pooled]
    snippets = [p[2] for p in pooled]
    label_sets = [p[3] for p in pooled]
    dominant_labels = [p[4] for p in pooled]
    spans = [p[5] for p in pooled]
    if args.meter_aware_bars is not None:
        window_tag_suffix = f"{args.meter_aware_bars}barMA"
    elif args.beat_len is not None:
        window_tag_suffix = f"{args.beat_len}beat"
    else:
        window_tag_suffix = f"{args.bar_len}bar"
    print(f"  pooled windows across all streams: {len(pooled)}")
    labeled_count = sum(1 for ls in label_sets if ls)
    print(f"  windows with a true motif label: {labeled_count}/{len(pooled)}")

    by_stream_indices = {}
    for i, sn in enumerate(stream_names):
        by_stream_indices.setdefault(sn, []).append(i)

    report_path = os.path.join(output_dir, f"{args.piece}_{window_tag_suffix}_report.txt")
    with open(report_path, "w") as report_f:
        report_f.write(f"URPattern Motif Eval (polyphonic, split_mode={args.split_mode}): {args.piece}  ({window_tag_suffix} windows)\n")
        report_f.write(f"Threshold: {args.threshold}  min_fraction: {args.min_fraction}\n")
        report_f.write(f"Streams: {list(streams.keys())}\n\n")

        proj_ckpts = args.proj_ckpts or ["-"] * len(args.checkpoint)
        cfg_paths = args.cfgs or ["-"] * len(args.checkpoint)
        pool_ckpts = args.pool_ckpts or ["-"] * len(args.checkpoint)
        for ckpt_path, label, proj_path, cfg_path, pool_ckpt in zip(
                args.checkpoint, args.labels, proj_ckpts, cfg_paths, pool_ckpts):
            proj = load_proj_head(proj_path) if proj_path != "-" else None
            pool = load_pool(pool_ckpt) if pool_ckpt != "-" else None
            if proj is not None:
                label = f"{label}+proj"
            if pool is not None:
                label = f"{label}+attnpool"
            print(f"\n--- {label}: {ckpt_path} ---")
            emb_cache_path = os.path.join(output_dir, f"{args.piece}_{window_tag_suffix}_{label}_embeddings.npy")
            if args.use_cached_embeddings and os.path.exists(emb_cache_path):
                print(f"  Using cached embeddings -> {emb_cache_path}")
                embeddings = np.load(emb_cache_path)
            else:
                model = load_model(ckpt_path, cfg_path=None if cfg_path == "-" else cfg_path)
                embeddings = []
                for snippet in snippets:
                    emb = get_embedding(model, snippet, pool=pool)
                    embeddings.append(emb if emb is not None else np.zeros(256))
                embeddings = np.array(embeddings)
                if proj is not None:
                    embeddings = apply_proj_head(proj, embeddings)
                np.save(emb_cache_path, embeddings)
                print(f"  Saved embeddings -> {emb_cache_path}")

            mean = embeddings.mean(axis=0)
            sim = cosine_sim_matrix(embeddings - mean)
            threshold = auto_threshold(sim) if args.threshold == "auto" else args.threshold
            if args.threshold == "auto":
                print(f"  --threshold auto -> {threshold:.4f} (Otsu, this checkpoint's own pooled-across-streams similarity distribution)")
            cluster_labels = cluster_windows(sim, threshold)

            # One pattern map PER STREAM -- urpattern_eval.py's single-track
            # plot_pattern_map plotted straight over the piece, which is what
            # made the old Mozart/Corelli pattern maps not make sense: a
            # polyphonic piece's parts interleaved into one blended timeline
            # produces a visually incoherent strip. Plotting each stream on
            # its own timeline (using cluster_labels from the SAME pooled
            # clustering, just filtered down to this stream's windows), with
            # each window drawn at its REAL time span rather than a fixed-
            # width adjacent cell, keeps the model's actual clustering
            # decision but shows it against a timeline that's coherent for a
            # human to read -- and correctly shows sliding-window overlap
            # instead of hiding it.
            for sn in streams.keys():
                idx = by_stream_indices.get(sn, [])
                if not idx:
                    continue
                map_path = os.path.join(
                    output_dir, f"pattern_map_{args.piece}_{window_tag_suffix}_{sn}_{label}.png")
                stream_runs = true_motif_runs(streams[sn], note_to_motif)
                plot_pattern_timeline(
                    [spans[i] for i in idx],
                    [dominant_labels[i] for i in idx],
                    [cluster_labels[i] for i in idx],
                    streams[sn], args.piece, f"{window_tag_suffix}_{sn}", label, map_path,
                    true_runs=stream_runs)
            print(f"  Saved {len(streams)} per-stream pattern maps -> {output_dir}")

            report_f.write(f"[{label}]\n\n")

            for sn in streams.keys():
                idx = by_stream_indices.get(sn, [])
                report_f.write(f"  -- per-part: {sn} ({len(idx)} windows) --\n")
                intra, inter = gap_stats(sim, label_sets, idx)
                gap = write_gap_block(report_f, "  ", intra, inter)
                ari_block(report_f, "  ", idx, label_sets, cluster_labels, idx)
                # est/occ/thr, restricted to this stream's own windows/clusters --
                # same piece_dict-based onset/pitch lookup as the concatenated
                # pipeline, so scores are directly comparable across voice-handling
                # methods.
                part_snippets = [snippets[i] for i in idx]
                part_cluster_labels = [cluster_labels[i] for i in idx]
                eot = est_occ_thr_metrics(piece_dict, args.piece, part_snippets, part_cluster_labels)
                if eot is not None:
                    report_f.write(
                        f"  Establishment: P={eot['establishment']['precision']:.4f} "
                        f"R={eot['establishment']['recall']:.4f} F={eot['establishment']['f1']:.4f}\n"
                        f"  Occurrence:    P={eot['occurrence']['precision']:.4f} "
                        f"R={eot['occurrence']['recall']:.4f} F={eot['occurrence']['f1']:.4f}\n"
                        f"  Three-layer:   P={eot['three_layer']['precision']:.4f} "
                        f"R={eot['three_layer']['recall']:.4f} F={eot['three_layer']['f1']:.4f}\n"
                    )
                if gap is not None:
                    print(f"  [{sn}] Gap: {gap:+.4f}  (n_intra={len(intra)} n_inter={len(inter)})")
                report_f.write("\n")

            all_idx = list(range(len(pooled)))
            report_f.write(f"  -- cross-track (different streams only) --\n")
            ct_intra, ct_inter = cross_track_gap_stats(sim, label_sets, stream_names, all_idx)
            ct_gap = write_gap_block(report_f, "  ", ct_intra, ct_inter)
            if ct_gap is not None:
                print(f"  [cross-track] Gap: {ct_gap:+.4f}  (n_intra={len(ct_intra)} n_inter={len(ct_inter)})")
            report_f.write("\n")

    print(f"\nReport written -> {report_path}")


if __name__ == "__main__":
    main()
