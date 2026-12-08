#!/usr/bin/env python3
"""
Pattern retrieval from given URPattern REP labels.

This is one step back from open-ended pattern discovery: the motif class is
given as one or more REP labels, and the system retrieves likely occurrences
for those labels. Each URPattern annotation group has its own `*_ann*.mxl`
file with a REF marker; by default that REF occurrence is used as the query
for the matching TSV label. Candidate contiguous note spans are ranked by a
configurable embedding similarity to the query/prototype, then all labels'
ranked lists are merged into one overall retrieval plan. Candidates use
part-specific onset windows with the annotated REF duration. Evaluation reports
precision, recall, and F1 for the returned plan against the annotated
occurrences of the requested labels.

Usage:
    python pattern_eval/experiments/pattern_retrieval.py \
        --piece Bach-Invention1 \
        --checkpoint /path/to/backbone_finetuned.ckpt \
        --cfg /path/to/config.yaml \
        --rep 1,2 \
        --output_dir /tmp/retrieval
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import csv
import glob
import json
import os
import sys
import zipfile
from collections import defaultdict
from bisect import bisect_left
from xml.etree import ElementTree as ET

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval_metrics import retrieval_plan_metrics  # noqa: E402
from edge_policy import set_unconditioned_topk_edges  # noqa: E402
from similarity_kernels import (  # noqa: E402
    add_kernel_args,
    fit_note_transform,
    score as kernel_score,
    transform_note_embeddings,
    validate_kernel_args,
)

np = None
torch = None
Batch = None
DEVICE = None
URPATTERN_BASE = None
_note_lookup = None
load_annotation_occurrences = None
load_model = None
load_piece = None
build_graph = None
concatenate_parts = None

DEFAULT_CHECKPOINT = (
    "/work/nvme/bfje/hyu56/runs/graph_edge_pretrain_tismir/train/"
    "2026-09-06_01-39-12_hwin1bar_vwin2beat_h3v2_fasttopk_nodebudget/"
    "epoch45-step454342-val_loss4.9770.ckpt"
)
DEFAULT_CFG = (
    "/work/nvme/bfje/hyu56/runs/graph_edge_pretrain_tismir/train/"
    "2026-09-06_01-39-12_hwin1bar_vwin2beat_h3v2_fasttopk_nodebudget/"
    "config.yaml"
)


def _note_lookup_3tuple(piece_dict):
    """midi_idx -> (onset, pitch, end). Same loop as urpattern_eval's shared
    _note_lookup, but also carries the note's END time (onset+dur) -- this
    module's reference_duration()/_row_with_time() need lookup[idx][2],
    which the shared 2-tuple (onset, pitch) doesn't have."""
    lookup = {}
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            onset = m_start + float(n["start"])
            end = onset + float(n.get("dur", 0.0))
            lookup[n["midi_idx"]] = (onset, float(n["pitch"]), end)
    return lookup


def load_runtime_dependencies():
    """Import model/data dependencies only after argparse has handled --help."""
    global np, torch, Batch, DEVICE, _note_lookup, load_annotation_occurrences
    global load_model, load_piece, build_graph, concatenate_parts, URPATTERN_BASE

    import numpy as _np
    import torch as _torch
    from torch_geometric.data import Batch as _Batch

    from urpattern_eval import (
        DEVICE as _DEVICE,
        load_annotation_occurrences as _load_annotation_occurrences,
        load_model as _load_model,
        load_piece as _load_piece,
        URPATTERN_BASE as _URPATTERN_BASE,
    )
    from urpattern_eval_concatenated import (
        build_graph as _build_graph,
        concatenate_parts as _concatenate_parts,
    )

    np = _np
    torch = _torch
    Batch = _Batch
    DEVICE = _DEVICE
    # LOCAL 3-tuple wrapper, not the shared urpattern_eval._note_lookup (which
    # returns only (onset, pitch) -- other scripts in this bundle depend on
    # that 2-tuple shape, so this fix lives here instead of in the shared
    # function, same pattern already used elsewhere in this bundle).
    # reference_duration()/_row_with_time() below need lookup[idx][2] (the
    # note's END time, onset+dur), which the 2-tuple doesn't carry --
    # confirmed as the cause of every single piece failing with
    # "IndexError: tuple index out of range" in the first cluster run of
    # this script (2026-10-12).
    _note_lookup = _note_lookup_3tuple
    load_annotation_occurrences = _load_annotation_occurrences
    load_model = _load_model
    load_piece = _load_piece
    build_graph = _build_graph
    concatenate_parts = _concatenate_parts
    URPATTERN_BASE = _URPATTERN_BASE


def graph_kwargs_from_cfg(cfg_path, split="predict"):
    """Read structural MidiGraphDataset settings from a checkpoint cfg."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.load(os.path.expanduser(cfg_path))
    data_cfg = OmegaConf.select(cfg, f"data.{split}") or OmegaConf.select(cfg, "data.train")
    if data_cfg is None:
        return {}
    allowed = {
        "q_pos",
        "q_dur",
        "pos_max",
        "dur_max",
        "horizontal_window",
        "horizontal_window_measures",
        "horizontal_window_beats",
        "vertical_window",
        "max_dt",
        "clip_dbar",
        "clip_dpos",
        "enable_horizontal",
        "enable_vertical",
        "horizontal_bidirectional",
        "vertical_bidirectional",
        "build_edges_with_masked_pos",
        "mask_edge_features_for_masked_pos",
        "mask_musgconv_edge_features",
    }
    out = {}
    for key in allowed:
        value = OmegaConf.select(data_cfg, key)
        if value is not None:
            out[key] = value
    return out


def _occurrences_by_label(piece_name, valid_midi):
    by_label = defaultdict(list)
    for label, idx_set in load_annotation_occurrences(piece_name):
        filtered = frozenset(idx for idx in idx_set if idx in valid_midi)
        if filtered:
            by_label[label].append(filtered)
    return dict(by_label)


def _musicxml_text(path):
    if path.endswith(".mxl"):
        with zipfile.ZipFile(path) as zf:
            chunks = [
                zf.read(name).decode("utf-8", "ignore")
                for name in zf.namelist()
                if name.endswith((".xml", ".musicxml"))
                and not name.startswith("META-INF/")
            ]
        return "\n".join(chunks)
    with open(path, errors="ignore") as f:
        return f.read()


def _midi_pitch(note_el, ns):
    pitch = note_el.find("m:pitch", ns) if ns else note_el.find("pitch")
    if pitch is None:
        return None
    findtext = (lambda name, default: pitch.findtext(f"m:{name}", default=default, namespaces=ns)
                if ns else pitch.findtext(name, default=default))
    step = findtext("step", "C")
    alter = int(float(findtext("alter", "0")))
    octave = int(findtext("octave", "4"))
    base = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}[step]
    return float((octave + 1) * 12 + base + alter)


def _findall(el, name, ns):
    return el.findall(f"m:{name}", ns) if ns else el.findall(name)


def _find(el, name, ns):
    return el.find(f"m:{name}", ns) if ns else el.find(name)


def _is_red_note(note_el):
    for el in note_el.iter():
        color = el.attrib.get("color")
        if color and color.lower() == "#ff0000":
            return True
    return False


def _ref_pitch_sequence_from_score(path):
    """Return the red-note pitch sequence immediately after a REF marker."""
    root = ET.fromstring(_musicxml_text(path))
    ns_uri = root.tag.split("}")[0].strip("{") if root.tag.startswith("{") else ""
    ns = {"m": ns_uri} if ns_uri else {}

    ref_seen = False
    collecting = False
    pitches = []
    parts = root.findall(".//m:part", ns) if ns else root.findall(".//part")
    for part in parts:
        for measure in _findall(part, "measure", ns):
            for child in list(measure):
                tag = child.tag.split("}")[-1]
                if tag == "direction":
                    words = [w.text or "" for w in child.findall(".//m:words", ns)] if ns else [
                        w.text or "" for w in child.findall(".//words")
                    ]
                    if any("ref" in word.lower() for word in words):
                        ref_seen = True
                        collecting = False
                        pitches = []
                elif tag == "note":
                    if _find(child, "rest", ns) is not None:
                        continue
                    red = _is_red_note(child)
                    if ref_seen and red:
                        collecting = True
                        midi = _midi_pitch(child, ns)
                        if midi is not None:
                            pitches.append(midi)
                    elif collecting:
                        return pitches
        if collecting:
            return pitches
    return pitches


def _annotation_group_files(piece_name):
    piece_dir = os.path.join(URPATTERN_BASE, piece_name)
    mxl = sorted(glob.glob(os.path.join(piece_dir, f"{piece_name}_ann*.mxl")))
    musicxml = sorted(glob.glob(os.path.join(piece_dir, f"{piece_name}_ann*.musicxml")))
    return mxl or musicxml


def _occ_pitch_sequence(occ, lookup):
    return [
        lookup[idx][1]
        for idx in sorted(occ, key=lambda idx: (lookup[idx][0], lookup[idx][1]))
        if idx in lookup
    ]


def _best_pitch_sequence_match(ref_pitches, occs, lookup):
    if not ref_pitches:
        return None, 0.0
    best_occ = None
    best_score = 0.0
    for occ in occs:
        pitches = _occ_pitch_sequence(occ, lookup)
        if not pitches:
            continue
        score = _lcs_len(ref_pitches, pitches) / len(ref_pitches)
        if score > best_score:
            best_occ = occ
            best_score = score
    return best_occ, best_score


def _lcs_len(a, b):
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, start=1):
            cur.append(prev[j - 1] + 1 if abs(x - y) < 1e-6 else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


def ref_occurrences_by_label(piece_name, labels, occurrences, lookup, min_match=0.5):
    """Resolve each TSV label's REF occurrence from its per-group ann*.mxl file.

    URPattern's `_ann.tsv` flattens each group into repeated integer-labeled
    rows. The human-readable annotation scores retain the REF marker. We match
    each score file back to a TSV label by the REF pitch sequence, because file
    timestamps are not reliably ordered by TSV label.
    """
    files = _annotation_group_files(piece_name)
    requested = set(labels)
    candidates = []
    for path in files:
        ref_pitches = _ref_pitch_sequence_from_score(path)
        for label, occs in occurrences.items():
            match, score = _best_pitch_sequence_match(ref_pitches, occs, lookup)
            if match is not None:
                candidates.append((score, label, path, match))
    candidates.sort(reverse=True, key=lambda item: item[0])

    refs = {}
    used_files = set()
    for score, label, path, match in candidates:
        if score < min_match or label not in requested:
            continue
        if label in refs or path in used_files:
            continue
        refs[label] = match
        used_files.add(path)
    return refs


def encode_ordered_notes(model, concat_dict, note_lookup, graph_kwargs=None, center=True):
    data = build_graph(concat_dict, **(graph_kwargs or {}))
    if data is None or not hasattr(data, "midi_idx") or data.midi_idx is None:
        raise RuntimeError("could not build a note graph with midi_idx values")

    batch = Batch.from_data_list([data]).to(DEVICE)
    with torch.no_grad():
        h = model._shared_step(batch, infer=True)["h"].cpu().numpy()

    midi_idx = data.midi_idx.tolist()
    keep = [(note_lookup[m][0], m, row) for row, m in enumerate(midi_idx) if m in note_lookup]
    keep.sort()
    ordered_midi = [m for _, m, _ in keep]
    rows = [row for _, _, row in keep]
    emb = h[rows]
    if center:
        emb = emb - emb.mean(axis=0, keepdims=True)
    return ordered_midi, emb


def prototype_for_label(label, occurrences, row_of, emb, query_mode, ref_occurrences):
    occs = occurrences[label]
    if query_mode == "ref":
        query_occs = [ref_occurrences[label]] if label in ref_occurrences else [occs[0]]
    elif query_mode == "first":
        query_occs = [occs[0]]
    elif query_mode == "all":
        query_occs = occs
    else:
        raise ValueError(f"unknown query_mode: {query_mode}")

    rows = []
    for occ in query_occs:
        rows.extend(row_of[idx] for idx in occ if idx in row_of)
    if not rows:
        return None, []
    return emb[rows].mean(axis=0), query_occs


def candidate_spans(ordered_midi, emb, lengths, stride):
    """Legacy note-count windows retained for candidate-pool comparisons."""
    seen = set()
    for length in sorted(lengths):
        if length <= 0 or length > len(ordered_midi):
            continue
        for start in range(0, len(ordered_midi) - length + 1, stride):
            idxs = frozenset(ordered_midi[start:start + length])
            if idxs in seen:
                continue
            seen.add(idxs)
            yield {
                "start_row": start,
                "end_row": start + length - 1,
                "midi_indices": idxs,
                "embedding": emb[start:start + length].mean(axis=0),
            }


def part_time_candidates(piece, ordered_midi, emb, duration, stride=1, include_overlap=False):
    """Pool notes within each part with onsets in [anchor, anchor + duration).

    Anchors are distinct note onsets in original score time, sampled every
    ``stride`` onsets per part. Notes at an anchor are always included together.
    The final window may extend beyond the last note; membership uses onsets,
    so sustained notes are not clipped. With include_overlap, also include notes
    beginning before the anchor and sounding within the window.
    """
    if not duration > 0 or stride < 1:
        raise ValueError('duration and stride must be positive')
    row_of = {mid: row for row, mid in enumerate(ordered_midi)}
    parts = defaultdict(list)
    for measure in piece['measures']:
        for note in measure['notes']:
            mid = note['midi_idx']
            if mid in row_of:
                parts[note.get('part', 0)].append(
                    (float(measure['start']) + float(note['start']), mid))
    for part, notes in sorted(parts.items()):
        notes.sort()
        onsets = [onset for onset, _ in notes]
        seen = set()
        offsets = {note['midi_idx']: float(measure['start']) + float(note['start']) + float(note['dur'])
                   for measure in piece['measures'] for note in measure['notes']
                   if note['midi_idx'] in row_of} if include_overlap else {}
        for start in sorted(set(onsets))[::stride]:
            end = start + duration
            left = bisect_left(onsets, start)
            right = bisect_left(onsets, end - 1e-9)
            selected = ([(onset, mid) for onset, mid in notes[:right]
                         if offsets[mid] > start + 1e-9]
                        if include_overlap else notes[left:right])
            mids = frozenset(mid for _, mid in selected)
            if not mids or mids in seen:
                continue
            seen.add(mids)
            rows = [row_of[mid] for _, mid in selected]
            yield {
                'start_row': min(rows), 'end_row': max(rows),
                'part': part, 'window_start': start, 'window_end': end,
                'midi_indices': mids, 'embedding': emb[rows].mean(axis=0),
            }


def reference_duration(label, occurrences, ref_occurrences, lookup):
    """REF first onset to last offset; unresolved REF uses first occurrence."""
    ref = ref_occurrences.get(label, occurrences[label][0])
    return max(lookup[mid][2] for mid in ref) - min(lookup[mid][0] for mid in ref)


def retrieve_for_label(label, occurrences, query_vec, query_occs, ordered_midi, emb,
                       candidate_stride, exclude_query, kernel_args, other_query_vecs=None,
                       *, piece, ref_duration):
    rows = []
    for cand in part_time_candidates(piece, ordered_midi, emb, ref_duration, candidate_stride):
        if exclude_query and any(cand["midi_indices"] == q for q in query_occs):
            continue
        target_score = kernel_score(np, query_vec, cand["embedding"], **kernel_args)
        if other_query_vecs:
            other_score = max(
                kernel_score(np, other, cand["embedding"], **kernel_args)
                for other in other_query_vecs
            )
            score = target_score - other_score
        else:
            other_score = None
            score = target_score
        rows.append({
            "rep_label": label,
            "score": score,
            "target_score": target_score,
            "other_score": other_score,
            "start_row": cand["start_row"],
            "end_row": cand["end_row"],
            "part": cand["part"],
            "window_start": cand["window_start"],
            "window_end": cand["window_end"],
            "midi_indices": cand["midi_indices"],
        })
    rows.sort(key=lambda r: -r["score"])
    return rows


def build_overall_plan(per_label_rows, top_k, avoid_overlap):
    all_rows = [r for rows in per_label_rows.values() for r in rows]
    all_rows.sort(key=lambda r: -r["score"])
    selected = []
    used = []
    for row in all_rows:
        if avoid_overlap and any(row["midi_indices"] & u for u in used):
            continue
        selected.append(row)
        used.append(row["midi_indices"])
        if top_k is not None and len(selected) >= top_k:
            break
    return selected


def _parse_reps(s):
    reps = []
    for part in s.split(","):
        part = part.strip()
        if part:
            reps.append(int(part))
    if not reps:
        raise argparse.ArgumentTypeError("--rep must name at least one label")
    return reps


def _row_with_time(row, lookup):
    starts = [lookup[idx][0] for idx in row["midi_indices"] if idx in lookup]
    ends = [lookup[idx][2] for idx in row["midi_indices"] if idx in lookup]
    pitches = [lookup[idx][1] for idx in row["midi_indices"] if idx in lookup]
    return {
        "rep_label": row["rep_label"],
        "score": row["score"],
        "start_time": min(starts) if starts else None,
        "end_time": max(ends) if ends else None,
        "n_notes": len(row["midi_indices"]),
        "pitches": pitches,
        "midi_indices": sorted(row["midi_indices"]),
        "is_tp": row.get("is_tp"),
        "best_jaccard": row.get("best_jaccard"),
    }


def _span_time(occ, lookup):
    starts = [lookup[idx][0] for idx in occ if idx in lookup]
    ends = [lookup[idx][2] for idx in occ if idx in lookup]
    if not starts:
        return None
    return min(starts), max(ends)


def plot_retrieval_plan(path, piece_name, occurrences, query_occs_by_label, metric_rows,
                        lookup, piece_dict=None, exclude_query=True):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import numpy as _np

    labels = sorted(occurrences)
    palette = plt.cm.tab20(_np.linspace(0, 1, max(1, len(labels))))
    colors = {label: palette[i] for i, label in enumerate(labels)}
    background = "#dddddd"

    note_parts = {
        note["midi_idx"]: note.get("part", 0)
        for measure in (piece_dict or {}).get("measures", [])
        for note in measure["notes"]
    }
    parts = sorted(set(note_parts.values())) or [0]

    def append_segments(target, mids, label, marker, rank):
        by_part = defaultdict(list)
        for mid in mids:
            if mid in lookup:
                by_part[note_parts.get(mid, 0)].append(mid)
        for part, part_mids in by_part.items():
            span = _span_time(part_mids, lookup)
            if span is not None:
                target[part].append((*span, label, marker, rank))

    gt_segments = defaultdict(list)
    for label in labels:
        query_occs = query_occs_by_label.get(label, [])
        for occ in occurrences[label]:
            if exclude_query and any(occ == q for q in query_occs):
                continue
            append_segments(gt_segments, occ, label, None, None)
        for occ in query_occs:
            append_segments(gt_segments, occ, label, "query", None)

    retrieved_segments = defaultdict(list)
    for rank, row in enumerate(metric_rows, start=1):
        append_segments(retrieved_segments, row["midi_indices"],
                        row["rep_label"], row["is_tp"], rank)

    parts = sorted(set(parts) | set(gt_segments) | set(retrieved_segments))
    all_segments = [segment for groups in (gt_segments, retrieved_segments)
                    for segments in groups.values() for segment in segments]
    if not all_segments:
        return

    t_min = min(s for s, _, _, _, _ in all_segments)
    t_max = max(e for _, e, _, _, _ in all_segments)
    if lookup:
        t_min = min(t_min, min(note[0] for note in lookup.values()))
        t_max = max(t_max, max(note[2] for note in lookup.values()))
    if piece_dict is not None:
        measure_starts_all = [float(m["start"]) for m in piece_dict["measures"]]
        measure_nums = {float(m["start"]): m.get("num", "?") for m in piece_dict["measures"]}
        if measure_starts_all:
            t_min = min(t_min, min(measure_starts_all))
            t_max = max(t_max, max(measure_starts_all))
    else:
        measure_starts_all = []
        measure_nums = {}

    fig_width = min(max(10, (t_max - t_min) * 0.35), 24)
    n_parts = len(parts)
    fig_height = max(3.6, 1.1 * 2 * n_parts + 1.6)
    fig, axes = plt.subplots(2 * n_parts, 1, figsize=(fig_width, fig_height), sharex=True)

    def draw_row(ax, segments):
        ax.barh(0, t_max - t_min, left=t_min, height=0.8,
                color=background, edgecolor="white", linewidth=0.4)
        for start, end, label, marker, rank in segments:
            width = max(end - start, 0.08)
            edge = "black" if marker == "query" else "white"
            linewidth = 1.4 if marker == "query" else 0.4
            hatch = "//" if marker is False else None
            ax.barh(0, width, left=start, height=0.8, color=colors[label],
                    edgecolor=edge, linewidth=linewidth, hatch=hatch)
            if rank is not None and width >= 0.2:
                ax.text(start + width / 2, 0, str(rank), ha="center", va="center",
                        fontsize=6, color="black")
        ax.set_yticks([])
        ax.set_ylim(-0.6, 0.6)

    for i, part in enumerate(parts):
        draw_row(axes[i], gt_segments[part])
        draw_row(axes[n_parts + i], retrieved_segments[part])
        axes[i].set_ylabel(f"GT track {i + 1}\n(part {part})", rotation=0,
                           ha="right", va="center", fontsize=9)
        axes[n_parts + i].set_ylabel(f"Pred track {i + 1}\n(part {part})", rotation=0,
                                     ha="right", va="center", fontsize=9)

    measure_starts = [ms for ms in measure_starts_all if t_min - 1 <= ms <= t_max + 1]
    for ax in axes:
        for ms in measure_starts:
            ax.axvline(ms, color="#555555", linewidth=0.6, linestyle="--", alpha=0.45)
    if measure_starts:
        axes[-1].set_xticks(measure_starts)
        axes[-1].set_xticklabels([f"M{measure_nums[ms]}" for ms in measure_starts],
                                 rotation=90, fontsize=6)
    axes[-1].set_xlim(t_min, t_max)
    axes[-1].set_xlabel("measure number (real time axis)")
    axes[0].set_title(f"{piece_name}: pattern retrieval vs. ground truth",
                      fontweight="bold")

    handles = [mpatches.Patch(color=colors[label], label=f"true motif {label + 1}")
               for label in labels]
    handles.append(mpatches.Patch(color=background, label="unannotated/background"))
    handles.append(mpatches.Patch(facecolor="white", edgecolor="black", label="REF query"))
    handles.append(mpatches.Patch(facecolor="white", edgecolor="black", hatch="//", label="retrieved FP"))
    fig.legend(handles=handles, loc="lower center", ncol=min(8, len(handles)), fontsize=8)
    fig.tight_layout(rect=(0, 0.65 / fig_height, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--piece", required=True)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    ap.add_argument("--cfg", default=DEFAULT_CFG)
    ap.add_argument("--rep", required=True, type=_parse_reps,
                    help="Comma-separated URPattern REP labels, e.g. 1,2,4")
    ap.add_argument("--query-mode", choices=["ref", "first", "all"], default="ref",
                    help="'ref' uses the annotated REF occurrence for each group; "
                         "'first' uses the first TSV occurrence as the exemplar; "
                         "'all' uses all occurrences as an oracle prototype.")
    ap.add_argument("--candidate-stride", type=int, default=1,
                    help="Sample every N distinct note onsets within each part (default: 1).")
    ap.add_argument("--top-k", default="auto",
                    help="'auto' returns one slot per non-query reference occurrence; "
                         "'all' returns all candidates; or pass an integer.")
    ap.add_argument("--score-threshold", type=float, default=None,
                    help="Only keep candidate spans with score >= this value before top-k selection.")
    ap.add_argument("--overlap-threshold", type=float, default=0.5,
                    help="Jaccard note-overlap needed for a retrieved span to count as correct.")
    ap.add_argument("--min-ref-match", type=float, default=0.5,
                    help="Minimum normalized pitch LCS score needed to map a score REF mark "
                         "back to a TSV occurrence.")
    ap.add_argument("--include-query", action="store_true",
                    help="Allow the query occurrence itself to count in retrieval/evaluation.")
    ap.add_argument("--allow-overlap", action="store_true",
                    help="Allow overlapping candidate spans in the overall retrieval plan.")
    ap.add_argument("--output_dir", default=None)
    ap.add_argument("--viz-path", default=None,
                    help="Optional PNG path for REF, ground-truth, and retrieved span visualization.")
    ap.add_argument("--no-viz", action="store_true",
                    help="Do not write a visualization when --output_dir is set.")
    ap.add_argument("--edge-top-k", type=int, default=None,
                    help="Override the learned edge selector to unconditioned top-k per destination.")
    ap.add_argument("--horizontal-window-beats", type=float, default=None,
                    help="Override horizontal candidates using absolute onset distance in beats.")
    ap.add_argument("--contrastive-query-score", action="store_true",
                    help="Rank by target query similarity minus best other requested query similarity.")
    ap.add_argument("--no-center-embeddings", action="store_true",
                    help="Use raw model h vectors instead of subtracting the piece-level mean.")
    add_kernel_args(ap)
    args = ap.parse_args()

    if args.candidate_stride < 1:
        ap.error("--candidate-stride must be >= 1")
    if not (0.0 < args.overlap_threshold <= 1.0):
        ap.error("--overlap-threshold must be in (0, 1]")
    if not (0.0 <= args.min_ref_match <= 1.0):
        ap.error("--min-ref-match must be in [0, 1]")
    validate_kernel_args(ap, args)

    load_runtime_dependencies()

    piece = load_piece(args.piece)
    lookup = _note_lookup(piece)
    concat, *_ = concatenate_parts(piece)
    model = load_model(args.checkpoint, args.cfg)
    graph_kwargs = graph_kwargs_from_cfg(args.cfg)
    if args.horizontal_window_beats is not None:
        graph_kwargs["horizontal_window_beats"] = args.horizontal_window_beats
    print(f"[graph] cfg graph kwargs: {graph_kwargs}")
    if args.edge_top_k is not None:
        n_modules = set_unconditioned_topk_edges(model, args.edge_top_k)
        print(f"[edge] using unconditioned top-{args.edge_top_k} edges in {n_modules} module(s)")
    ordered_midi, emb = encode_ordered_notes(
        model, concat, lookup, graph_kwargs=graph_kwargs,
        center=not args.no_center_embeddings)
    note_transform = fit_note_transform(np, emb, args.similarity_kernel, eps=args.kernel_eps)
    sim_emb = transform_note_embeddings(emb, note_transform)
    kernel_args = {
        "kernel": args.similarity_kernel,
        "poly_degree": args.kernel_poly_degree,
        "poly_scale": args.kernel_poly_scale,
        "poly_offset": args.kernel_poly_offset,
        "rbf_gamma": args.kernel_rbf_gamma,
        "eps": args.kernel_eps,
    }
    print(f"[similarity] kernel={args.similarity_kernel} "
          f"center_embeddings={not args.no_center_embeddings}")
    row_of = {idx: i for i, idx in enumerate(ordered_midi)}

    all_occurrences = _occurrences_by_label(args.piece, set(ordered_midi))
    missing = [label for label in args.rep if label not in all_occurrences]
    if missing:
        raise SystemExit(f"REP label(s) not found in {args.piece}: {missing}")
    occurrences = {label: all_occurrences[label] for label in args.rep}
    ref_occurrences = ref_occurrences_by_label(
        args.piece, args.rep, all_occurrences, lookup, min_match=args.min_ref_match)
    if args.query_mode == "ref":
        unresolved = [label for label in args.rep if label not in ref_occurrences]
        if unresolved:
            print(f"[warn] could not resolve annotated REF occurrence for labels {unresolved}; "
                  "falling back to first TSV occurrence for those labels")

    query_by_label = {}
    query_occs_by_label = {}
    for label in args.rep:
        query, query_occs = prototype_for_label(
            label, occurrences, row_of, sim_emb, args.query_mode, ref_occurrences)
        if query is None:
            continue
        query_by_label[label] = query
        query_occs_by_label[label] = query_occs

    per_label = {}
    for label, query in query_by_label.items():
        other_query_vecs = None
        if args.contrastive_query_score:
            other_query_vecs = [
                other for other_label, other in query_by_label.items()
                if other_label != label
            ]
        per_label[label] = retrieve_for_label(
            label, occurrences, query, query_occs_by_label[label], ordered_midi, sim_emb,
            args.candidate_stride, exclude_query=not args.include_query,
            kernel_args=kernel_args, other_query_vecs=other_query_vecs,
            piece=piece,
            ref_duration=reference_duration(label, occurrences, ref_occurrences, lookup))
        if args.score_threshold is not None:
            per_label[label] = [
                row for row in per_label[label]
                if row["score"] >= args.score_threshold
            ]

    if args.top_k == "auto":
        top_k = sum(
            len(occs) - (0 if args.include_query else len(query_occs_by_label.get(label, [])))
            for label, occs in occurrences.items()
        )
    elif args.top_k == "all":
        top_k = None
    else:
        top_k = int(args.top_k)
        if top_k < 1:
            ap.error("--top-k must be 'auto', 'all', or a positive integer")

    plan = build_overall_plan(per_label, top_k, avoid_overlap=not args.allow_overlap)
    metrics = retrieval_plan_metrics(
        plan, occurrences, query_occs_by_label, args.overlap_threshold,
        exclude_query=not args.include_query)

    print(f"Pattern retrieval: {args.piece}  REP={','.join(map(str, args.rep))}")
    print(f"Query mode: {args.query_mode}  top_k={top_k if top_k is not None else 'all'}  "
          f"score_threshold={args.score_threshold}  overlap_threshold={args.overlap_threshold}")
    print(f"Similarity kernel: {args.similarity_kernel}")
    print(f"Contrastive query score: {args.contrastive_query_score}")
    print(f"Precision={metrics['precision']:.4f}  Recall={metrics['recall']:.4f}  "
          f"F1={metrics['f1']:.4f}  TP={metrics['tp']} FP={metrics['fp']} FN={metrics['fn']} "
          f"(reference={metrics['n_reference']})")
    for label, row in metrics["per_label"].items():
        print(f"  REP {label}: precision={row['precision']:.4f} recall={row['recall']:.4f} "
              f"F1={row['f1']:.4f} TP={row['tp']} FP={row['fp']} FN={row['fn']} "
              f"(reference={row['n_reference']})")
    print("\nOverall retrieval plan:")
    for rank, row in enumerate(metrics["rows"], start=1):
        out = _row_with_time(row, lookup)
        verdict = "TP" if row["is_tp"] else "FP"
        print(f"  {rank:3d}. REP {out['rep_label']} score={out['score']:+.4f} "
              f"time={out['start_time']:.2f}-{out['end_time']:.2f} "
              f"notes={out['n_notes']} {verdict} jacc={out['best_jaccard']:.2f}")

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        stem = (
            f"{args.piece}_rep{'-'.join(map(str, args.rep))}_"
            f"{args.similarity_kernel}_retrieval"
        )
        json_path = os.path.join(args.output_dir, f"{stem}.json")
        csv_path = os.path.join(args.output_dir, f"{stem}.csv")
        serial_rows = [_row_with_time(row, lookup) for row in metrics["rows"]]
        with open(json_path, "w") as f:
            json.dump(
                {k: v for k, v in metrics.items() if k != "rows"} | {
                    "rows": serial_rows,
                    "candidate_mode": "part_ref_duration",
                    "ref_durations": {
                        label: reference_duration(label, occurrences, ref_occurrences, lookup)
                        for label in occurrences
                    },
                    "similarity_kernel": args.similarity_kernel,
                    "kernel_params": {
                        "poly_degree": args.kernel_poly_degree,
                        "poly_scale": args.kernel_poly_scale,
                        "poly_offset": args.kernel_poly_offset,
                        "rbf_gamma": args.kernel_rbf_gamma,
                    },
                },
                f,
                indent=2,
            )
        with open(csv_path, "w", newline="") as f:
            fieldnames = ["rank", "rep_label", "score", "start_time", "end_time",
                          "n_notes", "is_tp", "best_jaccard", "midi_indices", "pitches"]
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            for rank, row in enumerate(serial_rows, start=1):
                writer.writerow({"rank": rank, **row})
        print(f"\nwrote {json_path}")
        print(f"wrote {csv_path}")

    viz_path = args.viz_path
    if viz_path is None and args.output_dir and not args.no_viz:
        stem = (
            f"{args.piece}_rep{'-'.join(map(str, args.rep))}_"
            f"{args.similarity_kernel}_retrieval"
        )
        viz_path = os.path.join(args.output_dir, f"{stem}.png")
    if viz_path is not None and not args.no_viz:
        os.makedirs(os.path.dirname(os.path.abspath(viz_path)), exist_ok=True)
        plot_retrieval_plan(
            viz_path, args.piece, occurrences, query_occs_by_label, metrics["rows"],
            lookup, piece_dict=piece, exclude_query=not args.include_query)
        print(f"wrote {viz_path}")


if __name__ == "__main__":
    main()
