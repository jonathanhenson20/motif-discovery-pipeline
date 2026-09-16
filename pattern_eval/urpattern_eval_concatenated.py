"""
Concatenated-voice motif discovery for polyphonic URPattern pieces.

Instead of pooling every simultaneous voice into one window embedding (which
blends unrelated voices together -- confirmed the dominant failure mode for
multi-part pieces like Bach-Invention1, ARI ~0.00 at the window level
regardless of edge configuration), each voice is re-timed to play
sequentially: voice 2 doesn't start until voice 1's last measure ends, voice
3 doesn't start until voice 2's ends, etc. A 3-voice, 9-measure piece becomes
one continuous 27-measure single-voice-structured piece.

This reuses the EXISTING windowing/embedding/clustering pipeline completely
unchanged (make_beat_windows/make_windows, whole-piece attention-pooled
embedding, auto_threshold + cluster_windows, ARI/pairwise/macro/Top-K) --
only the piece's measure numbering is restructured beforehand. Clustering
still compares every window against every other window regardless of which
original voice or absolute time it came from, so cross-voice, cross-time
motif recurrence (voice 2 restating something voice 1 introduced earlier, or
even simultaneously) is still fully detectable.

Measure numbering (not the 'start' field) is what drives bar_local in the
graph builder (see midi_graph.py's MidiGraphDataset.__getitem__: mnum comes
directly from each note's containing measure's 'num'), and each note's own
'start' is relative to its OWN measure (pos), unaffected by which part it's
in or how measures get renumbered. So concatenation only needs to renumber
measures sequentially per part -- note-level fields (midi_idx, pitch, dur,
part, within-measure start) never change, meaning ground-truth annotation
lookups (keyed on midi_idx) keep working with zero modification.
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import copy
import numpy as np
import torch
from torch_geometric.data import Batch
from ramodel.datasets.midi_graph import MidiGraphDataset
from ramodel.datasets.midi import MidiDataset, Piece

from urpattern_eval import (
    ensure_parts,
    load_model, load_pool, load_piece, load_annotations, DEVICE,
    auto_threshold, cluster_windows, pool_embedding,
    pairwise_classification_metrics, macro_cluster_classification_metrics,
    retrieval_metrics, make_windows, make_beat_windows, make_beat_windows_meter_aware,
    make_note_count_windows, est_occ_thr_metrics,
    window_span, _snippet_for_span, evaluate, bootstrap_similarity_se,
    print_retrieval_metrics, compare_clustering_methods, threshold_sweep,
    embedding_retrieval_metrics,
    plot_pattern_timeline, true_motif_runs,
)

# denominator of the piece's real notated meter, for pieces where a "beat"
# isn't a quarter note -- detect_time_sig_changes can't recover this from
# durations alone (a 1.5-length measure is 3/8, but so is 3.0/4 or 6/8 in
# some other unit convention; only knowing the actual piece disambiguates
# it). Confirmed on Bach-wtc2f15 (dur=1.5/measure, genuinely notated 3/8):
# without this, "1-beat" windows used denominator=4's assumption that a
# beat = 1 quarter note, silently making beat_len wrong by a factor of 2 and
# letting windows straddle across real motif boundaries that fall on
# eighth-note beats, not quarter-note ones.
PIECE_DENOMINATOR = {
    "Bach-wtc2f15": 8,
}
from sklearn.metrics import adjusted_rand_score

CKPT = "/home/jhenson3/contrastive/runs/40songs_1bar_v19/backbone_finetuned.ckpt"
CFG = "/home/jhenson3/runs/graph_edge_pretrain_dpitch_fixed/config.yaml"


def concatenate_parts(piece_dict):
    """Returns (concatenated_piece_dict, provenance, note_provenance, voice_shift).

    provenance maps each NEW measure number -> {"part", "orig_num",
    "orig_start"}. note_provenance maps midi_idx -> (part, orig_abs_time).
    voice_shift maps part -> a SINGLE constant such that, for any point in
    that voice's block, true_original_time == concatenated_time -
    voice_shift[part] -- exact and noise-free (unlike deriving original time
    from whichever note happens to be earliest in a window, which is subject
    to real note-onset irregularities like pickups/syncopation and can round
    into the wrong bin near a boundary). Concatenation only ever applies a
    constant per-voice time shift -- each voice's own internal relative
    structure and all durations are preserved exactly -- so this constant is
    well-defined and exact for the whole block, not just one instant."""
    parts = sorted({n.get("part", 0) for m in piece_dict["measures"] for n in m["notes"]})
    new_measures = []
    provenance = {}
    note_provenance = {}
    voice_shift = {}
    cursor = 0.0
    next_num = 1
    for pid in parts:
        first_measure_for_part = True
        for m in piece_dict["measures"]:
            notes = [dict(n) for n in m["notes"] if n.get("part", 0) == pid]
            if not notes:
                continue
            dur = float(m.get("dur", 4))
            orig_m_start = float(m.get("start", 0))
            if first_measure_for_part:
                voice_shift[pid] = cursor - orig_m_start
                first_measure_for_part = False
            for n in notes:
                orig_abs = orig_m_start + float(n.get("start", 0))
                note_provenance[n["midi_idx"]] = (pid, orig_abs)
            new_m = {"num": next_num, "start": cursor, "dur": dur, "notes": notes}
            if "key_signature" in m:
                new_m["key_signature"] = m["key_signature"]
            provenance[next_num] = {"part": pid, "orig_num": m.get("num"), "orig_start": m.get("start")}
            new_measures.append(new_m)
            cursor += dur
            next_num += 1
    new_piece = dict(piece_dict)
    new_piece["measures"] = new_measures
    return new_piece, provenance, note_provenance, voice_shift


def full_report_header(piece_name, tag_prefix, min_fraction, raw_embeddings, rep_parts,
                        true_labels_all, cluster_labels_all, ckpt_label="v19+attnpool"):
    """Builds the same rich header the standard (fixed-window) urpattern_eval.py
    reports have -- Intra/Inter-motif sim + Gap (bootstrap SE), ARI, pairwise
    P/R/F1, Top-K retrieval, macro (per-true-motif) P/R/F1 -- instead of the
    bare Window/OrigPart/OrigTime/TrueMotif/Cluster table alone. Establishment/
    Occurrence/Three-layer (mir_eval.pattern boundary metrics) are NOT
    included -- those need true annotation time-SPANS matched against
    discovered spans, and adapting that properly to the reconstructed
    per-voice timeline (rather than the original piece's own timeline) is a
    separate piece of work, not done here; omitted rather than faked.

    raw_embeddings: [N, D] array, one row per window/note, in the SAME order
    as rep_parts/true_labels_all/cluster_labels_all (every item, not just
    the labeled subset). rep_parts[i] is that item's true originating voice
    (used to build the part_motifs structure evaluate()/bootstrap_similarity_se
    expect: {part: {label}} per item, {} for unlabeled).
    """
    part_motifs = [({rep_parts[i]: {true_labels_all[i]}} if true_labels_all[i] is not None else {})
                   for i in range(len(raw_embeddings))]
    sim, intra_sims, inter_sims = evaluate(raw_embeddings, part_motifs, window_bars=1, center=True)

    lines = [f"URPattern Motif Eval (RECONSTRUCTED): {piece_name}  ({tag_prefix} windows)",
             f"Threshold: auto  min_fraction: {min_fraction}", "", f"[{ckpt_label}]"]

    if intra_sims and inter_sims:
        se_intra, se_inter, se_gap = bootstrap_similarity_se(sim, part_motifs)
        intra_arr, inter_arr = np.array(intra_sims), np.array(inter_sims)
        gap = intra_arr.mean() - inter_arr.mean()
        n_se = abs(gap) / se_gap if se_gap else float("nan")
        lines.append(f"  Intra-motif sim: {intra_arr.mean():.4f} ± {se_intra:.4f}  (n={len(intra_sims)})")
        lines.append(f"  Inter-motif sim: {inter_arr.mean():.4f} ± {se_inter:.4f}  (n={len(inter_sims)})")
        lines.append(f"  Gap: {gap:+.4f} ± {se_gap:.4f}  ({n_se:.1f} SE from 0)  [window-level bootstrap]")

    labeled_idx = [i for i, l in enumerate(true_labels_all) if l is not None]
    true_labels = [true_labels_all[i] for i in labeled_idx]
    cluster_labels = [cluster_labels_all[i] for i in labeled_idx]
    if len(set(true_labels)) >= 1 and len(cluster_labels) >= 2:
        ari = adjusted_rand_score(true_labels, cluster_labels)
        pw = pairwise_classification_metrics(true_labels, cluster_labels)
        macro_rows, macro = macro_cluster_classification_metrics(true_labels, cluster_labels)
        retr_rows, n_discovered, k_true = retrieval_metrics(true_labels, cluster_labels)
        # threshold-free ranking metrics on the SAME similarity matrix `evaluate()`
        # just built, as an ARI REPLACEMENT: ARI/pairwise/macro/Top-K above all
        # score `cluster_labels_all`, which inherits whatever distortion
        # auto_threshold's single cutoff introduces. mAP/MRR need no clustering
        # step at all, so they're not vulnerable to that artifact.
        emb_retr = embedding_retrieval_metrics(true_labels_all, sim)
        if emb_retr is not None:
            lines.append(f"  mAP (embedding ranking, ARI replacement): {emb_retr['map']:.4f}")
            lines.append(f"  MRR (embedding ranking, ARI replacement): {emb_retr['mrr']:.4f}")
        lines.append(f"  ARI (clusters vs true motifs): {ari:+.4f}")
        lines.append(f"  Pairwise precision={pw['precision']:.4f} recall={pw['recall']:.4f} F1={pw['f1']:.4f}")
        lines.append(f"  Top-{k_true} retrieval: {n_discovered}/{k_true} true motifs discovered")
        for r in retr_rows:
            lines.append(f"    #{r['rank']} cluster {r['cluster']} (size={r['size']}): "
                          f"motif {r['matched_motif']} precision={r['precision']:.2f} recall={r['recall']:.2f}")
        lines.append(f"  Macro (per-true-motif) precision={macro['precision']:.4f} "
                      f"recall={macro['recall']:.4f} F1={macro['f1']:.4f}")
        for r in macro_rows:
            lines.append(f"    motif {r['motif']} -> cluster {r['matched_cluster']}: "
                          f"precision={r['precision']:.2f} recall={r['recall']:.2f} F1={r['f1']:.2f}")
    lines.append("")
    return "\n".join(lines) + "\n"


def build_graph(piece_dict, enable_temporal=True, max_dt=None, k_voice=None,
                horizontal_window_measures=4, vertical_window=24,
                enable_horizontal=None, enable_vertical=True,
                horizontal_bidirectional=True, vertical_bidirectional=True,
                q_pos=12, q_dur=12, pos_max=6 * 12, dur_max=6 * 12,
                horizontal_window=None, clip_dbar=4, clip_dpos=8,
                build_edges_with_masked_pos=True,
                mask_edge_features_for_masked_pos=True,
                mask_musgconv_edge_features=True, horizontal_window_beats=None):
    """Whole-piece / snippet graph.

    RAModel's ismir2026 MidiGraphDataset replaced the old chain/temporal/k_voice
    scheme with an explicit horizontal (same-part) vs vertical (cross-part)
    split, so `k_voice` no longer exists and `enable_temporal` became
    `enable_horizontal`. Both legacy names are still accepted here so existing
    callers keep working: `enable_temporal` maps onto `enable_horizontal`, and
    `max_dt` -- which MidiGraphDataset still honours as a raw bin count -- is
    used only when `horizontal_window_measures` is explicitly set to None.

    Callers that evaluate a checkpoint should pass the graph fields from that
    checkpoint's cfg rather than relying on this compatibility wrapper's legacy
    defaults.
    ``horizontal_window_beats`` overrides horizontal bin/measure windows with
    absolute onset distance in the supplied piece timeline (quarter-note beats).
    """
    piece = Piece.from_dict(ensure_parts(piece_dict))

    class _Single:
        pieces = None
        def __len__(self): return 1
        def __getitem__(self, _):
            return MidiDataset.collect_notes(MidiDataset, self.pieces[0].measures, self.pieces[0].name)

    ds = _Single()
    ds.pieces = [piece]
    if enable_horizontal is None:
        enable_horizontal = enable_temporal
    kw = dict(q_pos=q_pos,
              q_dur=q_dur,
              pos_max=pos_max,
              dur_max=dur_max,
              vertical_window=vertical_window,
              enable_horizontal=enable_horizontal,
              enable_vertical=enable_vertical,
              horizontal_bidirectional=horizontal_bidirectional,
              vertical_bidirectional=vertical_bidirectional,
              clip_dbar=clip_dbar,
              clip_dpos=clip_dpos,
              build_edges_with_masked_pos=build_edges_with_masked_pos,
              mask_edge_features_for_masked_pos=mask_edge_features_for_masked_pos,
              mask_musgconv_edge_features=mask_musgconv_edge_features)
    if horizontal_window_measures is not None:
        kw["horizontal_window_measures"] = horizontal_window_measures
    elif horizontal_window is not None:
        kw["horizontal_window"] = horizontal_window
    elif max_dt is not None:
        kw["max_dt"] = max_dt
    graph_ds = MidiGraphDataset(base_dataset=ds, p_mask_pitch=0.0, p_mask_dur=0.0,
                                 p_mask_pos=0.0, **kw)
    if len(graph_ds) == 0:
        return None
    data = graph_ds[0]
    if horizontal_window_beats is not None:
        import math
        from ramodel.datasets.midi_graph import build_musgconv_vectors
        if not math.isfinite(horizontal_window_beats) or horizontal_window_beats <= 0:
            raise ValueError("horizontal_window_beats must be finite and positive")
        onsets = {n["midi_idx"]: float(m["start"]) + float(n["start"])
                  for m in piece_dict["measures"] for n in m["notes"]}
        times = [onsets[idx] for idx in data.midi_idx.tolist()]
        # The model uses padded bar coordinates. Cover all real-time neighbors
        # in those coordinates first, then filter before the learned selector.
        ordered = sorted(range(len(times)), key=lambda i: times[i])
        bound = 0
        for a, src in enumerate(ordered):
            for dst in ordered[a + 1:]:
                if times[dst] - times[src] > horizontal_window_beats + 1e-8:
                    break
                if data.part[src] == data.part[dst]:
                    bound = max(bound, abs(int(data.onset[src]) - int(data.onset[dst])))
        kw.pop("horizontal_window_measures", None)
        kw.pop("max_dt", None)
        kw["horizontal_window"] = bound
        graph_ds = MidiGraphDataset(base_dataset=ds, p_mask_pitch=0.0, p_mask_dur=0.0,
                                   p_mask_pos=0.0, **kw)
        data = graph_ds[0]
        times = torch.tensor([onsets[idx] for idx in data.midi_idx.tolist()], dtype=torch.float64)
        src, dst = data.edge_index
        keep = (data.edge_kind != 0) | ((times[src] - times[dst]).abs() <= horizontal_window_beats + 1e-8)
        for key in ("dbar", "dpos", "dpitch", "same_part", "edge_kind", "edge_mask_pos", "edge_attr"):
            data[key] = data[key][keep]
        data.edge_index = data.edge_index[:, keep]
        data.note_vec, data.edge_attr = build_musgconv_vectors(
            data.edge_index, onset=data.onset, dur=data.tgt_dur, pitch=data.tgt_pitch,
            mask_pos=data.mask_pos, mask_dur=data.mask_dur, mask_pitch=data.mask_pitch,
            mask_edge_features=mask_musgconv_edge_features,
        )
    return data


def score(true_labels, cluster_labels, tag, show_per_motif=False):
    ari = adjusted_rand_score(true_labels, cluster_labels)
    pw = pairwise_classification_metrics(true_labels, cluster_labels)
    macro_rows, macro = macro_cluster_classification_metrics(true_labels, cluster_labels)
    retr_rows, n_discovered, k_true = retrieval_metrics(true_labels, cluster_labels)
    print(f"  [{tag}] ARI={ari:+.4f} Pairwise F1={pw['f1']:.4f} "
          f"Macro F1={macro['f1']:.4f} Top-{k_true}={n_discovered}/{k_true}")
    if show_per_motif:
        for r in macro_rows:
            print(f"      motif {r['motif']} -> cluster {r['matched_cluster']}: "
                  f"precision={r['precision']:.2f} recall={r['recall']:.2f} F1={r['f1']:.2f}")
    return ari, pw, macro, (n_discovered, k_true)


def write_cluster_report(report_path, tags, orig_parts, orig_times, true_labels, cluster_labels):
    """Same Window/OrigPart/OrigTime/TrueMotif/Cluster format as the normal
    report_path output, factored out so alternate clustering methods
    (silhouette, affinity propagation -- see compare_clustering_methods)
    can each get their own report file, renderable by
    reconstruct_pattern_map.py exactly like the default Otsu-based report."""
    with open(report_path, "w") as f:
        f.write("  Window  OrigPart  OrigTime  TrueMotif  Cluster\n")
        for tag, part, otime, tl, cl in zip(tags, orig_parts, orig_times, true_labels, cluster_labels):
            part_str = "-" if part is None else str(part)
            otime_str = "-" if otime is None else f"{otime:.2f}"
            tl_str = "-" if tl is None else str(tl)
            f.write(f"    {str(tag):>8s}  {part_str:>8s}  {otime_str:>8s}  {tl_str:>9s}  {cl}\n")
    print(f"  cluster report written -> {report_path}")


def write_retrieval_report(report_path, tags, orig_parts, orig_times, true_labels,
                            retrieval_result, k=5):
    """Same Window/OrigPart/OrigTime/TrueMotif table format as the cluster
    reports, but the last column is this window's OWN precision@k (not a
    cluster id) -- for reconstruct_pattern_map.py's --retrieval coloring
    mode, which needs a per-window CONTINUOUS retrieval-quality value rather
    than a discrete cluster label. "-" for windows retrieval_result excluded
    (unlabeled, or no other true occurrence of that motif exists to find)."""
    per_item = retrieval_result["per_item_precision_at_k"].get(k) if retrieval_result else None
    with open(report_path, "w") as f:
        f.write(f"  Window  OrigPart  OrigTime  TrueMotif  P@{k}\n")
        for i, tag in enumerate(tags):
            part_str = "-" if orig_parts[i] is None else str(orig_parts[i])
            otime_str = "-" if orig_times[i] is None else f"{orig_times[i]:.2f}"
            tl_str = "-" if true_labels[i] is None else str(true_labels[i])
            p_val = per_item[i] if per_item is not None else None
            p_str = "-" if p_val is None else f"{p_val:.4f}"
            f.write(f"    {str(tag):>8s}  {part_str:>8s}  {otime_str:>8s}  {tl_str:>9s}  {p_str}\n")
    print(f"  retrieval report written -> {report_path}")


def _note_level_core(model, piece_dict, note_to_motif, enable_temporal, max_dt, k_voice=6,
                     cluster_method="agglomerative", semi_markov_config=None):
    """Clusters ALL notes (not just single-labeled ones) -- matching
    run_window_level's convention of embedding/clustering the full timeline
    and scoring only the labeled subset afterward, instead of restricting
    the clustering itself to single-labeled notes. Returns (true_labels,
    cluster_labels) for the single-labeled subset (for score()), plus
    (midi_idx_list, h, cluster_labels_all, row_labels) for anything that
    needs the full picture (e.g. report-writing)."""
    data = build_graph(piece_dict, enable_temporal=enable_temporal, max_dt=max_dt, k_voice=k_voice)
    midi_idx_list = data.midi_idx.tolist()
    batch = Batch.from_data_list([data]).to(DEVICE)
    with torch.no_grad():
        h = model._shared_step(batch, infer=True)["h"].cpu().numpy()

    h_c = h - h.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(h_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
    h_norm = h_c / norms
    sim = h_norm @ h_norm.T

    display_labels_all = None
    if cluster_method == "semi-markov":
        from semi_markov_motif import semi_markov_cluster
        sm = semi_markov_cluster(h, semi_markov_config)
        cluster_labels_all = sm.score_labels
        display_labels_all = sm.note_labels
        n_assigned = sum(1 for x in display_labels_all if x is not None)
        n_segments = sum(1 for _, _, label, _ in sm.segments if label is not None)
        print(f"  semi-markov: {len(sm.centroids)} motif states, "
              f"{n_segments} assigned snippets, {n_assigned}/{len(display_labels_all)} notes assigned")
    elif cluster_method == "seeded-dp":
        from seeded_dp_motif import seeded_dp_cluster
        sm = seeded_dp_cluster(h, semi_markov_config)
        cluster_labels_all = sm.score_labels
        display_labels_all = sm.note_labels
        n_assigned = sum(1 for x in display_labels_all if x is not None)
        n_segments = sum(1 for _, _, label, _ in sm.segments if label is not None)
        print(f"  seeded-dp: {len(sm.states)} motif states, "
              f"{n_segments} assigned snippets, {n_assigned}/{len(display_labels_all)} notes assigned")
    else:
        threshold = auto_threshold(sim)
        cluster_labels_all = cluster_windows(sim, threshold)
        display_labels_all = list(cluster_labels_all)

    row_labels = [set(note_to_motif.get(idx, [])) for idx in midi_idx_list]
    single_label_rows = [i for i, s in enumerate(row_labels) if len(s) == 1]
    true_labels = [next(iter(row_labels[i])) for i in single_label_rows]
    cluster_labels = [cluster_labels_all[i] for i in single_label_rows]
    return true_labels, cluster_labels, midi_idx_list, h, cluster_labels_all, row_labels, sim, display_labels_all


def run_note_level(model, piece_name, enable_temporal=True, max_dt=16, k_voice=6, tag=None,
                    show_per_motif=False, report_path=None, retrieval_report_path=None,
                    pattern_map_path=None, ckpt_label="v19+attnpool",
                    cluster_method="agglomerative", semi_markov_config=None):
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    concat_dict, provenance, note_provenance, voice_shift = concatenate_parts(piece_dict)
    true_labels, cluster_labels, midi_idx_list, h, cluster_labels_all, row_labels, sim, display_labels_all = _note_level_core(
        model, concat_dict, note_to_motif, enable_temporal, max_dt, k_voice,
        cluster_method=cluster_method, semi_markov_config=semi_markov_config)
    label = tag or f"concatenated, note-level, enable_temporal={enable_temporal}, max_dt={max_dt}, k_voice={k_voice}"
    ari, pw, macro, topk = score(true_labels, cluster_labels, label, show_per_motif=show_per_motif)
    # single-label-or-none per note (matching the window-level report's "-"
    # convention for anything not cleanly single-labeled) -- computed
    # unconditionally (not just when writing a report) since retrieval
    # scoring needs it too.
    true_labels_all = [next(iter(s)) if len(s) == 1 else None for s in row_labels]
    retrieval_result = print_retrieval_metrics(true_labels_all, sim, label)

    # rep_parts/rep_times/tags computed unconditionally -- both report_path
    # and retrieval_report_path need them, and they're cheap.
    rep_parts, rep_times = [], []
    for idx in midi_idx_list:
        if idx in note_provenance:
            p, t = note_provenance[idx]
        else:
            p, t = -1, None
        rep_parts.append(p)
        rep_times.append(t)
    tags = [f"t{rep_times[i]:.2f}" if rep_times[i] is not None else f"note{i}"
            for i in range(len(midi_idx_list))]

    if report_path is not None:
        header = full_report_header(piece_name, "1note", 1.0, h, rep_parts, true_labels_all,
                                      cluster_labels_all, ckpt_label=ckpt_label)
        with open(report_path, "w") as f:
            f.write(header)
            f.write("  Window  OrigPart  OrigTime  TrueMotif  Cluster\n")
            for i, midi_idx in enumerate(midi_idx_list):
                part_str = "-" if rep_parts[i] == -1 else str(rep_parts[i])
                otime_str = "-" if rep_times[i] is None else f"{rep_times[i]:.2f}"
                tl_str = "-" if true_labels_all[i] is None else str(true_labels_all[i])
                cl_str = "-" if display_labels_all[i] is None else str(display_labels_all[i])
                f.write(f"    {tags[i]:>8s}  {part_str:>8s}  {otime_str:>8s}  {tl_str:>9s}  {cl_str}\n")
        print(f"  note-level report written -> {report_path}")

    if retrieval_report_path is not None:
        orig_parts_for_retrieval = [None if p == -1 else p for p in rep_parts]
        write_retrieval_report(retrieval_report_path, tags, orig_parts_for_retrieval, rep_times,
                                true_labels_all, retrieval_result)

    if pattern_map_path is not None:
        note_spans = {}
        for m in concat_dict["measures"]:
            m_start = float(m["start"])
            for n in m["notes"]:
                start = m_start + float(n["start"])
                end = start + max(float(n.get("dur", 0.0)), 0.05)
                note_spans[n["midi_idx"]] = (start, end)
        window_spans = [note_spans[idx] for idx in midi_idx_list if idx in note_spans]
        keep = [i for i, idx in enumerate(midi_idx_list) if idx in note_spans]
        plot_pattern_timeline(
            window_spans,
            [true_labels_all[i] for i in keep],
            [display_labels_all[i] for i in keep],
            concat_dict,
            piece_name,
            "1note",
            tag or "note-level",
            pattern_map_path,
            true_runs=true_motif_runs(concat_dict, note_to_motif),
        )
        print(f"  note-level pattern map written -> {pattern_map_path}")

    return {"ari": ari, "pairwise_f1": pw["f1"], "retrieval": retrieval_result}


def run_note_level_original(model, piece_name, enable_temporal=True, max_dt=16, k_voice=6, tag=None, show_per_motif=False):
    """Same as run_note_level but WITHOUT concatenation -- the original
    whole-piece graph, cross-voice edges intact (is_vertical always on
    since it's not parameterized here; only enable_temporal/max_dt/k_voice vary)."""
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    true_labels, cluster_labels, *_ = _note_level_core(
        model, piece_dict, note_to_motif, enable_temporal, max_dt, k_voice)
    label = tag or (f"original (cross-voice intact), note-level, enable_temporal={enable_temporal}, "
                     f"max_dt={max_dt}, k_voice={k_voice}")
    score(true_labels, cluster_labels, label, show_per_motif=show_per_motif)


def run_note_level_padded(model, piece_name, pad_beats=4.0, tag=None, show_per_motif=False,
                           use_concatenated=True):
    """Note-level, but each note's embedding comes from a SMALL padded
    window (bar_len=1 core + pad_beats of extra context each side, one
    encoder pass per bar) instead of one whole-piece pass. Tests whether
    whole-piece encoding's "drags in irrelevant far-away material" concern
    (confirmed to dilute POOLED embeddings for v8, see
    get_embeddings_padded_context's docstring) also affects individual note
    embeddings -- GNN message-passing is strictly local (edges capped at
    ~4 bars), so a note's own embedding should, in principle, be unaffected
    by anything outside its true neighborhood regardless of how much
    unrelated material also happens to share the same graph. If padding
    gives near-identical results to whole-piece here, that confirms it;
    if not, whole-piece encoding is doing something to individual note
    embeddings beyond simple local message-passing.
    """
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    if use_concatenated:
        piece_dict, _, _, _ = concatenate_parts(piece_dict)

    bar_windows = make_windows(piece_dict, bar_len=1)
    note_embeddings = {}
    for tag_, snippet in bar_windows:
        start, end = window_span(snippet)
        padded = _snippet_for_span(piece_dict, start - pad_beats, end + pad_beats)
        if not any(m["notes"] for m in padded["measures"]):
            continue
        data = build_graph(padded)
        if data is None:
            continue
        batch = Batch.from_data_list([data]).to(DEVICE)
        with torch.no_grad():
            h = model._shared_step(batch, infer=True)["h"].cpu().numpy()
        midi_idx_to_row = {idx: row for row, idx in enumerate(data.midi_idx.tolist())}

        core_midi_idx = {n["midi_idx"] for m in snippet["measures"] for n in m["notes"]}
        for idx in core_midi_idx:
            if idx in midi_idx_to_row and idx not in note_embeddings:
                note_embeddings[idx] = h[midi_idx_to_row[idx]]

    midi_idx_list = sorted(note_embeddings.keys())
    h = np.stack([note_embeddings[i] for i in midi_idx_list])
    h_c = h - h.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(h_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
    h_norm = h_c / norms
    sim = h_norm @ h_norm.T

    row_labels = [set(note_to_motif.get(idx, [])) for idx in midi_idx_list]
    single_label_rows = [i for i, s in enumerate(row_labels) if len(s) == 1]
    sub_sim = sim[np.ix_(single_label_rows, single_label_rows)]
    true_labels = [next(iter(row_labels[i])) for i in single_label_rows]

    threshold = auto_threshold(sub_sim)
    cluster_labels = cluster_windows(sub_sim, threshold)
    prefix = "concatenated" if use_concatenated else "original"
    label = tag or f"{prefix}, note-level, PADDED (pad_beats={pad_beats})"
    score(true_labels, cluster_labels, label, show_per_motif=show_per_motif)


def make_beat_windows_min_notes(piece_dict, beat_len=1.0, min_notes=2, step=None, start_time=None):
    """Same as urpattern_eval.make_beat_windows, but with the hardcoded
    `< 2` note-count filter exposed as a parameter -- for testing whether
    that floor is dropping real (e.g. 8th-note) motif material at small
    window sizes."""
    if step is None:
        step = beat_len
    all_notes = []
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            all_notes.append({**n, "_abs_start": abs_start, "_m_num": m.get("num", 1)})
    if not all_notes:
        return []
    t_min = start_time if start_time is not None else min(n["_abs_start"] for n in all_notes)
    t_max = max(n["_abs_start"] for n in all_notes)

    windows = []
    t = t_min
    while t <= t_max:
        t_end = t + beat_len
        window_notes = [n for n in all_notes if t <= n["_abs_start"] < t_end]
        if len(window_notes) < min_notes:
            t += step
            continue
        synthetic_measure = {
            "start": t, "dur": beat_len, "num": int(t),
            "notes": [{k: v for k, v in n.items() if not k.startswith("_")} for n in window_notes],
        }
        for note in synthetic_measure["notes"]:
            note["start"] = note["_abs_start"] - t if "_abs_start" in note else note["start"]
        for note in synthetic_measure["notes"]:
            note.pop("_abs_start", None)
            note.pop("_m_num", None)
        snippet = {"name": piece_dict["name"], "metadata": {"beat_len": beat_len, "t_start": t},
                   "measures": [synthetic_measure]}
        windows.append((f"t{t:.1f}", snippet))
        t += step
    return windows


def run_window_level(model, pool, piece_name, beat_len=None, bar_len=None, n_notes=None,
                      enable_temporal=True, max_dt=16, report_path=None, min_notes=1,
                      min_fraction=0.3, show_per_motif=False, retrieval_report_path=None,
                      compare_clustering=False, sweep_thresholds=False,
                      ckpt_label="v19+attnpool"):
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    concat_dict, provenance, note_provenance, voice_shift = concatenate_parts(piece_dict)

    denominator = PIECE_DENOMINATOR.get(piece_name, 4)
    if n_notes is not None:
        # concat_dict has the same measures/notes shape as a plain piece_dict
        # (concatenate_parts just re-times it to one sequential voice), so
        # the unmodified note-count windower works on it directly.
        windows = make_note_count_windows(concat_dict, n_notes=n_notes)
        tag_prefix = f"{n_notes}note"
    elif beat_len is not None:
        if denominator != 4:
            windows = make_beat_windows_meter_aware(
                concat_dict, denominator=denominator, beats_per_window=beat_len,
                windower=make_beat_windows_min_notes, min_notes=min_notes)
        else:
            windows = make_beat_windows_min_notes(concat_dict, beat_len=beat_len, min_notes=min_notes)
        tag_prefix = f"{beat_len}beat"
    else:
        windows = make_windows(concat_dict, bar_len=bar_len)
        tag_prefix = f"{bar_len}bar"
    if not windows:
        print("  no windows")
        return

    # embed EVERY window (not just labeled ones) so the report/pattern map
    # covers the full timeline, including unannotated stretches as gaps
    all_tags, all_embeddings, all_true_labels = [], [], []
    all_orig_parts, all_orig_times = [], []
    for tag, snippet in windows:
        data = build_graph(snippet, enable_temporal=enable_temporal, max_dt=max_dt)
        if data is None:
            continue
        batch = Batch.from_data_list([data]).to(DEVICE)
        with torch.no_grad():
            h = model._shared_step(batch, infer=True)["h"]
        emb = pool_embedding(h, pool).cpu().numpy()

        counts = {}
        total = 0
        window_notes_provenance = []
        for m in snippet["measures"]:
            for n in m["notes"]:
                total += 1
                for label in note_to_motif.get(n["midi_idx"], []):
                    counts[label] = counts.get(label, 0) + 1
                if n["midi_idx"] in note_provenance:
                    window_notes_provenance.append(note_provenance[n["midi_idx"]])
        best_label = None
        if counts and total > 0:
            candidate = max(counts, key=counts.get)
            if counts[candidate] / total >= min_fraction:
                best_label = candidate

        # representative (part, original time) for this window -- majority-
        # vote part (should almost always be unanimous, since concatenation
        # groups whole measures by part), then EXACT original time via the
        # per-voice constant shift (concatenated_start - voice_shift[part]),
        # not derived from any note's own onset -- avoids the rounding/
        # collision problem of using "whichever note is earliest," since
        # that's subject to real note-onset irregularities (pickups,
        # syncopation) and can land on the wrong side of a bin boundary.
        if window_notes_provenance:
            parts_here = [p for p, _ in window_notes_provenance]
            rep_part = max(set(parts_here), key=parts_here.count)
            window_concat_start, _ = window_span(snippet)
            rep_time = window_concat_start - voice_shift[rep_part]
        else:
            rep_part, rep_time = None, None

        all_tags.append(tag)
        all_embeddings.append(emb)
        all_true_labels.append(best_label)
        all_orig_parts.append(rep_part)
        all_orig_times.append(rep_time)

    if sum(1 for l in all_true_labels if l is not None) < 3:
        print(f"  [concatenated, {tag_prefix}, min_fraction={min_fraction}] too few labeled windows")
        return

    emb = np.stack(all_embeddings)
    emb_c = emb - emb.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(emb_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
    emb_norm = emb_c / norms
    sim = emb_norm @ emb_norm.T

    threshold = auto_threshold(sim)
    all_cluster_labels = cluster_windows(sim, threshold)

    # scoring uses only the labeled subset, same convention as before
    labeled_idx = [i for i, l in enumerate(all_true_labels) if l is not None]
    true_labels = [all_true_labels[i] for i in labeled_idx]
    cluster_labels_for_score = [all_cluster_labels[i] for i in labeled_idx]

    label = (f"concatenated, {tag_prefix}, enable_temporal={enable_temporal}, max_dt={max_dt}, "
             f"min_notes={min_notes}, min_fraction={min_fraction}")
    ari, pw, macro, topk = score(true_labels, cluster_labels_for_score, label, show_per_motif=show_per_motif)
    # est/occ/thr (Collins/Meredith, via mir_eval.pattern) -- same convention as
    # urpattern_eval.py's main report: built from the raw (unfiltered-by-ARI) window
    # snippets and cluster labels, using the ORIGINAL (non-concatenated) piece_dict so
    # discovered_patterns_for_mir_eval's _note_lookup recovers true onsets via midi_idx
    # regardless of the synthetic concatenated-timeline positions the windows sit at.
    all_window_snippets = [snippet for _, snippet in windows]
    eot = est_occ_thr_metrics(piece_dict, piece_name, all_window_snippets, all_cluster_labels)
    retrieval_result = print_retrieval_metrics(all_true_labels, sim, label)
    if retrieval_report_path is not None:
        write_retrieval_report(retrieval_report_path, all_tags, all_orig_parts, all_orig_times,
                                all_true_labels, retrieval_result)
    if compare_clustering:
        cluster_results = compare_clustering_methods(all_true_labels, sim, label, show_per_motif=show_per_motif)
        if report_path is not None and cluster_results is not None:
            base = report_path[:-4] if report_path.endswith(".txt") else report_path
            for method_name, labels_all in cluster_results.items():
                if method_name == "otsu":
                    continue  # identical to the default report_path output below, no need to duplicate
                write_cluster_report(f"{base}_{method_name}.txt", all_tags, all_orig_parts,
                                      all_orig_times, all_true_labels, labels_all)
    if sweep_thresholds:
        threshold_sweep(sim, all_true_labels, label)

    if report_path is not None:
        n_parts = len(sorted({p for p in all_orig_parts if p is not None}))
        header = full_report_header(
            piece_name, tag_prefix, min_fraction, emb,
            [p if p is not None else -1 for p in all_orig_parts],
            all_true_labels, all_cluster_labels, ckpt_label=ckpt_label)
        with open(report_path, "w") as f:
            f.write(header)
            if eot is not None:
                f.write(
                    f"  Establishment: P={eot['establishment']['precision']:.4f} "
                    f"R={eot['establishment']['recall']:.4f} F={eot['establishment']['f1']:.4f}\n"
                    f"  Occurrence:    P={eot['occurrence']['precision']:.4f} "
                    f"R={eot['occurrence']['recall']:.4f} F={eot['occurrence']['f1']:.4f}\n"
                    f"  Three-layer:   P={eot['three_layer']['precision']:.4f} "
                    f"R={eot['three_layer']['recall']:.4f} F={eot['three_layer']['f1']:.4f}\n"
                )
            f.write("  Window  OrigPart  OrigTime  TrueMotif  Cluster\n")
            for tag, part, otime, tl, cl in zip(all_tags, all_orig_parts, all_orig_times,
                                                  all_true_labels, all_cluster_labels):
                part_str = "-" if part is None else str(part)
                otime_str = "-" if otime is None else f"{otime:.2f}"
                tl_str = "-" if tl is None else str(tl)
                f.write(f"    {str(tag):>8s}  {part_str:>8s}  {otime_str:>8s}  {tl_str:>9s}  {cl}\n")
        print(f"  reconstructed report written -> {report_path}")

    return {"ari": ari, "pairwise_f1": pw["f1"], "retrieval": retrieval_result}


def run_boundary_refinement(model, pool, piece_name, beat_len=1.0, step=0.25, max_iters=5,
                             enable_temporal=True, max_dt=16, min_fraction=0.3, report_path=None,
                             retrieval_report_path=None):
    """Fixed windows commit to a boundary that's almost never the real
    motif's actual start/end -- confirmed a source of straddling artifacts
    (e.g. the Bach-wtc2f15 tie-break case). This tries to fix that directly:
    start from ordinary fixed-beat_len windows and their initial clustering,
    then locally hill-climb each window's own [start,end) boundary --
    extend/shrink by `step` on either side, re-embed the modified span, and
    accept the move only if it increases similarity to that window's own
    cluster centroid.

    The cluster ASSIGNMENT and the centroid embeddings are computed once
    from the initial (unrefined) windows and held fixed throughout --
    letting the objective re-cluster after every boundary move would chase
    a moving target and has no guarantee of converging; this way each
    window is just asking "does nudging my boundary make me look MORE like
    the group I was already assigned to," which is well-defined and always
    improves or stops.

    This only refines boundaries -- it does NOT re-discover which cluster a
    window belongs to. If the initial fixed-window clustering assigned a
    window to the wrong group entirely, boundary refinement can't fix that;
    it can only sharpen a boundary within whatever group it started in.
    """
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    concat_dict, provenance, note_provenance, voice_shift = concatenate_parts(piece_dict)

    windows = make_beat_windows_min_notes(concat_dict, beat_len=beat_len, min_notes=1)
    if not windows:
        print("  no windows")
        return

    def embed_span(start, end):
        snippet = _snippet_for_span(concat_dict, start, end)
        if not any(m["notes"] for m in snippet["measures"]):
            return None
        data = build_graph(snippet, enable_temporal=enable_temporal, max_dt=max_dt)
        if data is None:
            return None
        batch = Batch.from_data_list([data]).to(DEVICE)
        with torch.no_grad():
            h = model._shared_step(batch, infer=True)["h"]
        return pool_embedding(h, pool).cpu().numpy()

    def true_label_for_span(start, end):
        counts, total = {}, 0
        for m in concat_dict["measures"]:
            m_start = float(m["start"])
            for n in m["notes"]:
                abs_t = m_start + float(n["start"])
                if not (start <= abs_t < end):
                    continue
                total += 1
                for label in note_to_motif.get(n["midi_idx"], []):
                    counts[label] = counts.get(label, 0) + 1
        if counts and total > 0:
            candidate = max(counts, key=counts.get)
            if counts[candidate] / total >= min_fraction:
                return candidate
        return None

    def rep_part_time(start, end):
        parts_here = []
        for m in concat_dict["measures"]:
            m_start = float(m["start"])
            for n in m["notes"]:
                abs_t = m_start + float(n["start"])
                if start <= abs_t < end and n["midi_idx"] in note_provenance:
                    p, _ = note_provenance[n["midi_idx"]]
                    parts_here.append(p)
        if not parts_here:
            return None, None
        rep_part = max(set(parts_here), key=parts_here.count)
        return rep_part, start - voice_shift[rep_part]

    spans, embeddings = [], []
    for tag, snippet in windows:
        t_start, t_end = window_span(snippet)
        emb = embed_span(t_start, t_end)
        if emb is None:
            continue
        spans.append([t_start, t_end])
        embeddings.append(emb)
    if len(spans) < 3:
        print("  too few windows to refine")
        return
    embeddings = np.stack(embeddings)

    emb_mean = embeddings.mean(axis=0, keepdims=True)
    emb_c = embeddings - emb_mean
    norms = np.linalg.norm(emb_c, axis=1, keepdims=True); norms[norms == 0] = 1.0
    emb_norm = emb_c / norms
    sim = emb_norm @ emb_norm.T
    threshold = auto_threshold(sim)
    cluster_labels = cluster_windows(sim, threshold)

    true_labels_before = [true_label_for_span(s, e) for s, e in spans]
    labeled_idx = [i for i, l in enumerate(true_labels_before) if l is not None]
    if len(labeled_idx) >= 2:
        score([true_labels_before[i] for i in labeled_idx], [cluster_labels[i] for i in labeled_idx],
              f"{piece_name}, {beat_len}beat, BEFORE refinement", show_per_motif=True)
    print_retrieval_metrics(true_labels_before, sim, f"{piece_name}, {beat_len}beat, BEFORE refinement")

    centroids = {}
    for c in sorted(set(cluster_labels)):
        members = [i for i in range(len(spans)) if cluster_labels[i] == c]
        centroid = emb_norm[members].mean(axis=0)
        n = np.linalg.norm(centroid)
        if n > 0:
            centroid = centroid / n
        centroids[c] = centroid

    def fit_score(emb, cluster_id):
        e = (emb - emb_mean).reshape(-1)
        n = np.linalg.norm(e)
        if n == 0:
            return -1.0
        return float((e / n) @ centroids[cluster_id])

    refined_spans = [list(s) for s in spans]
    refined_embeddings = [e.copy() for e in embeddings]
    n_moved = 0
    for i in range(len(spans)):
        c = cluster_labels[i]
        cur_start, cur_end = refined_spans[i]
        cur_emb = embeddings[i]
        cur_score = fit_score(cur_emb, c)
        moved = False
        for _ in range(max_iters):
            candidates = [(cur_start - step, cur_end), (cur_start, cur_end + step),
                          (cur_start + step, cur_end), (cur_start, cur_end - step)]
            best_move, best_emb, best_score = None, None, cur_score
            for new_start, new_end in candidates:
                if new_end - new_start < step:
                    continue
                emb = embed_span(new_start, new_end)
                if emb is None:
                    continue
                s = fit_score(emb, c)
                if s > best_score:
                    best_move, best_emb, best_score = (new_start, new_end), emb, s
            if best_move is None:
                break
            cur_start, cur_end = best_move
            cur_emb, cur_score = best_emb, best_score
            moved = True
        refined_spans[i] = [cur_start, cur_end]
        refined_embeddings[i] = cur_emb
        n_moved += int(moved)
    print(f"  boundary refinement: {n_moved}/{len(spans)} windows moved at least one step")

    # Retrieval eval needs a full pairwise similarity matrix for the REFINED
    # embeddings (fit_score above only ever compares one item to its own
    # fixed cluster centroid, never item-to-item) -- centered with the same
    # emb_mean fit_score itself uses, for consistency.
    refined_embeddings = np.stack(refined_embeddings)
    refined_emb_c = refined_embeddings - emb_mean
    refined_norms = np.linalg.norm(refined_emb_c, axis=1, keepdims=True); refined_norms[refined_norms == 0] = 1.0
    refined_emb_norm = refined_emb_c / refined_norms
    sim_after = refined_emb_norm @ refined_emb_norm.T

    true_labels_after = [true_label_for_span(s, e) for s, e in refined_spans]
    labeled_idx_after = [i for i, l in enumerate(true_labels_after) if l is not None]
    if len(labeled_idx_after) >= 2:
        score([true_labels_after[i] for i in labeled_idx_after], [cluster_labels[i] for i in labeled_idx_after],
              f"{piece_name}, {beat_len}beat, AFTER refinement (cluster assignment held fixed)",
              show_per_motif=True)
    retrieval_result = print_retrieval_metrics(
        true_labels_after, sim_after,
        f"{piece_name}, {beat_len}beat, AFTER refinement (cluster assignment held fixed)")

    if report_path is not None or retrieval_report_path is not None:
        tags = [f"t{s:.2f}" for s, e in refined_spans]
        rep_parts, rep_times = [], []
        for s, e in refined_spans:
            rep_part, rep_time = rep_part_time(s, e)
            rep_parts.append(rep_part)
            rep_times.append(rep_time)

    if report_path is not None:
        with open(report_path, "w") as f:
            f.write(f"URPattern Motif Eval (RECONSTRUCTED): {piece_name}-boundaryrefine  "
                    f"({beat_len}beat windows, step={step}, max_iters={max_iters})\n\n")
            f.write("  Window  OrigPart  OrigTime  TrueMotif  Cluster\n")
            for i in range(len(refined_spans)):
                part_str = "-" if rep_parts[i] is None else str(rep_parts[i])
                otime_str = "-" if rep_times[i] is None else f"{rep_times[i]:.2f}"
                tl_str = "-" if true_labels_after[i] is None else str(true_labels_after[i])
                f.write(f"    {tags[i]:>8s}  {part_str:>8s}  {otime_str:>8s}  {tl_str:>9s}  {cluster_labels[i]}\n")
        print(f"  boundary-refinement report written -> {report_path}")

    if retrieval_report_path is not None:
        write_retrieval_report(retrieval_report_path, tags, rep_parts, rep_times,
                                true_labels_after, retrieval_result)


REPORT_DIR = "/home/jhenson3/analysis_out/pattern_recognition/contrastive/contrastive_dpitch_v19/urpattern_eval_concatenated"

# Guarded so importing this module for its functions (e.g. a smoke-test
# script doing `from urpattern_eval_concatenated import run_window_level`)
# does NOT also trigger the full 6-piece production run below as a side
# effect of the import -- confirmed a real bug: a Bach-Invention1-only test
# script's plain import silently re-ran this entire block first (module-level
# code executes on import regardless of any __main__ check inside an
# unguarded module), burning real compute and only then hitting the test
# script's own calls.
if __name__ == "__main__":
    import os
    os.makedirs(REPORT_DIR, exist_ok=True)

    model = load_model(CKPT, CFG)
    pool = load_pool(CKPT)

    ALL_POLYPHONIC_PIECES = [
        "Bach-Invention1",              # 2 parts
        "Corelli-op3-1-2",              # 3 parts
        "Bach-wtc2f15",                 # 3 parts (fugue)
        "Beethoven-quartet14-1",        # 4 parts
        "Mozart-K465-SQ19-1",           # 4 parts
        "Hindemith-KleineKammermusik",  # 5 parts (flagged earlier as lower-confidence:
                                        # sparse annotation coverage, mxl-timing mismatch)
    ]
    for piece in ALL_POLYPHONIC_PIECES:
        print(f"\n{'='*60}\n{piece} -- reconstructed reports for pattern maps\n{'='*60}")
        piece_dir = f"{REPORT_DIR}/{piece}"
        os.makedirs(piece_dir, exist_ok=True)
        run_note_level(model, piece, show_per_motif=True,
                        report_path=f"{piece_dir}/{piece}_concatenated_note_report.txt",
                        retrieval_report_path=f"{piece_dir}/{piece}_concatenated_note_retrieval_report.txt")
        run_window_level(model, pool, piece, beat_len=1.0, show_per_motif=True,
                          report_path=f"{piece_dir}/{piece}_concatenated_1.0beat_report.txt",
                          retrieval_report_path=f"{piece_dir}/{piece}_concatenated_1.0beat_retrieval_report.txt")
        run_window_level(model, pool, piece, beat_len=2.0, show_per_motif=True,
                          report_path=f"{piece_dir}/{piece}_concatenated_2.0beat_report.txt",
                          retrieval_report_path=f"{piece_dir}/{piece}_concatenated_2.0beat_retrieval_report.txt")
        # 1-measure windows -- unlike beat_len, bar_len groups whole measures via
        # make_windows regardless of their real length, so it's meter-correct by
        # construction (no denominator-scaling issue like beat_len had for
        # Bach-wtc2f15's 3/8). Worth comparing against raw clusters: a window
        # that always matches the real motif-boundary-bearing unit (the bar)
        # might avoid the straddling artifacts beat-based windows can hit.
        run_window_level(model, pool, piece, bar_len=1, show_per_motif=True,
                          report_path=f"{piece_dir}/{piece}_concatenated_1bar_report.txt",
                          retrieval_report_path=f"{piece_dir}/{piece}_concatenated_1bar_retrieval_report.txt")

    # boundary refinement -- first test on Bach-Invention1 only (matches how
    # every other new technique this session got validated on one piece before
    # rolling out further), to see whether letting windows locally hill-climb
    # their own start/end toward their assigned cluster's centroid recovers
    # real motif boundaries better than committing to a fixed beat_len.
    print(f"\n{'='*60}\nBach-Invention1 -- boundary refinement (1-beat base)\n{'='*60}")
    run_boundary_refinement(model, pool, "Bach-Invention1", beat_len=1.0, step=0.25, max_iters=5,
                             report_path=f"{REPORT_DIR}/Bach-Invention1/Bach-Invention1_boundaryrefine_1.0beat_report.txt",
                             retrieval_report_path=f"{REPORT_DIR}/Bach-Invention1/Bach-Invention1_boundaryrefine_1.0beat_retrieval_report.txt")

    OTHER_POLYPHONIC_PIECES = ALL_POLYPHONIC_PIECES[1:]
    if False:
        for piece in OTHER_POLYPHONIC_PIECES:
            print(f"\n{'='*60}\n{piece} -- concatenated, default settings\n{'='*60}")
            run_note_level(model, piece)
            run_window_level(model, pool, piece, bar_len=1)
            run_window_level(model, pool, piece, beat_len=1.0)
            run_window_level(model, pool, piece, beat_len=2.0)

        # min_fraction sweep (0.3 default vs 0.5 vs 0.75) across the two
        # monophonic pieces and all 6 polyphonic pieces, at 1-beat and 2-beat.
        FRACTION_SWEEP_PIECES = ["Debussy-Syrinx", "Bach-CelloSuite1-3Courante",
                                 "Bach-Invention1"] + OTHER_POLYPHONIC_PIECES
        for piece in FRACTION_SWEEP_PIECES:
            print(f"\n{'='*60}\n{piece} -- min_fraction sweep\n{'='*60}")
            for min_fraction in (0.3, 0.5, 0.75):
                run_window_level(model, pool, piece, beat_len=1.0, min_fraction=min_fraction)
                run_window_level(model, pool, piece, beat_len=2.0, min_fraction=min_fraction)
