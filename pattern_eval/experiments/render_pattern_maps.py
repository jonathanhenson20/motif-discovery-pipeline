#!/usr/bin/env python3
"""Pattern maps: ground truth on top, one row-group per method, every piece.

Two modes, same look (measure number on x, pitch on y, faint dots = every
note in the piece, one coloured box per occurrence). A piece with >1 voice
gets its own row-group split into one lane per voice/part -- each lane shows
only that voice's notes and only the occurrences whose notes are (mostly) in
that voice, stacked directly under each other so you can read "voice 0's
motifs" vs "voice 1's motifs" as separate lines, not overlaid dots of
different colours:

  discovery   rows from discovery_patterns.json files (pattern_dump.py format,
              written by baseline_*.py and discover_ours.py). Boxes are coloured
              by discovered pattern; only patterns with >= 2 occurrences drawn.
              An occurrence is routed to a voice lane by majority vote over its
              (onset, pitch) points, matched back to the real piece's notes
              (the dump format doesn't keep note identity, only onset+pitch).
              Each row-group's label carries the piece's Occ-F against ground
              truth (computed on the whole piece, not per-lane).

  retrieval   rows from retrieval_metrics.json files (evaluate_pattern_retrieval.py
              / compare_pattern_retrieval_baselines.py). Voice routing here is
              exact: ground-truth occurrences use each note's real midi_idx,
              and predicted rows carry their own `parts` field. Ground truth
              boxes are coloured by annotated motif label (black edge = the
              REF query); retrieved spans use their label's colour, solid =
              true positive, hatched = false positive.

    python render_pattern_maps.py discovery --out-dir maps/discovery \
        --methods "SIATEC=results/siatec/discovery_patterns.json" \
                  "M2BERT=results/discovery/m2bert/discovery_patterns.json" ...
    python render_pattern_maps.py retrieval --out-dir maps/retrieval \
        --runs "MoEmb=results/retrieval/moemb/retrieval_metrics.json" ...
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import argparse
import bisect
from collections import Counter
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle, Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

PALETTE = plt.get_cmap("tab10").colors + plt.get_cmap("tab20").colors[1::2]   # 20 distinguishable colours
BG_DOT = "#c8c8c8"
MAX_INTERNAL_SPAN = 2.0   # measures; a single 5-note window's own points shouldn't span more than this


def _split(items):
    out = []
    for it in items:
        label, _, path = it.partition("=")
        if not path:
            raise SystemExit(f"expected LABEL=PATH, got {it!r}")
        out.append((label, path))
    return out


def _load_piece(name):
    import urpattern_eval as U
    return U.load_piece(name), U


def _measure_map(piece):
    """Sorted (start_beat, dur_beats, measure_num) triples, for converting an
    absolute onset in beats (as stored in discovery/retrieval JSON, always
    beats regardless of time signature) into a measure-number x coordinate.
    """
    ms = sorted(piece["measures"], key=lambda m: float(m["start"]))
    starts = [float(m["start"]) for m in ms]
    info = [(float(m["start"]), float(m.get("dur", 4)) or 4.0, float(m["num"])) for m in ms]
    return starts, info


def _to_measure(mmap, t):
    """absolute beat -> measure_num + fractional position within that measure."""
    starts, info = mmap
    if not info:
        return t
    i = max(0, bisect.bisect_right(starts, t) - 1)
    start, dur, num = info[i]
    return num + (t - start) / dur


def _note_points(piece):
    """(measure_pos, pitch, measure_pos_end, part) -- x already in measure units,
    computed directly from each note's own measure (exact; no lookup needed)."""
    pts = []
    for m in piece["measures"]:
        num = float(m["num"])
        dur = float(m.get("dur", 4)) or 4.0
        for n in m["notes"]:
            t0 = num + float(n["start"]) / dur
            t1 = num + (float(n["start"]) + float(n["dur"])) / dur
            pts.append((t0, float(n["pitch"]), t1, int(n.get("part", 0))))
    return pts


def _parts_of(piece):
    parts = sorted({n.get("part", 0) for m in piece["measures"] for n in m["notes"]})
    return [int(p) for p in parts] or [0]


def _beat_pitch_to_part(piece):
    """(round(onset_beat,6), round(pitch,6)) -> [part, ...]. Lets a discovery
    occurrence (which only carries onset+pitch, not note identity) be matched
    back to the real note(s) it came from, to pick a voice lane for it."""
    d = {}
    for m in piece["measures"]:
        m0 = float(m["start"])
        for n in m["notes"]:
            key = (round(m0 + float(n["start"]), 6), round(float(n["pitch"]), 6))
            d.setdefault(key, []).append(int(n.get("part", 0)))
    return d


def _occ_part(occ, part_lookup):
    """Majority-vote voice for a discovery occurrence's (onset, pitch) points.
    None if not one of its points matched any real note (shouldn't normally
    happen -- see the caller for how that's handled)."""
    cnt = Counter()
    for pt in occ:
        for p in part_lookup.get((round(float(pt[0]), 6), round(float(pt[1]), 6)), ()):
            cnt[p] += 1
    return cnt.most_common(1)[0][0] if cnt else None


def _background(ax, pts):
    ax.scatter([p[0] for p in pts], [p[1] for p in pts], s=2, c=BG_DOT, linewidths=0, zorder=1)


def _box(ax, t0, t1, lo, hi, color, alpha=0.4, hatch=None, lw=0.8, edge=None, ls="-"):
    x, y = t0, lo - 0.6
    w, h = max(t1 - t0, 0.08), (hi - lo) + 1.2   # min width in measures, not beats
    if hatch is None:
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, alpha=alpha, edgecolor="none", zorder=2))
    ax.add_patch(Rectangle((x, y), w, h, facecolor="none", edgecolor=edge or color,
                           linewidth=lw, linestyle=ls, hatch=hatch, zorder=3))


def _finish(fig, axes, pts, title, out, legend_handles=None):
    x1 = max(p[2] for p in pts) if pts else 1
    axes[-1].set_xlabel("measure")
    for ax in axes:
        ax.set_xlim(0.3, x1 + 0.5)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=20))
        ax.tick_params(labelsize=7)
    fig.suptitle(title, fontsize=11, y=0.998)
    top = 0.965
    if legend_handles:
        # below the title, not on top of it -- both used to anchor to y=1.0
        fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 0.95),
                   ncol=min(len(legend_handles), 4), fontsize=7, frameon=True, framealpha=0.9,
                   handlelength=1.6, columnspacing=1.2, borderaxespad=0.3)
        top = 0.86
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.savefig(out, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _lane_label(head, tail, part, n_parts):
    voice = f"voice {part}" if n_parts > 1 else None
    lines = [x for x in (head, voice) if x]
    label = "\n".join(lines) if lines else ""
    if tail:
        label = f"{label}\n{tail}" if label else tail
    return label


def _set_lane_label(ax, text):
    """Row/voice description, placed further left of the axis than the
    pitch ylabel below -- the two no longer fight for the same slot."""
    ax.text(-0.115, 0.5, text, transform=ax.transAxes, rotation=0,
            ha="right", va="center", fontsize=7, clip_on=False)


def _coarse_pitch_axis(ax):
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    ax.tick_params(axis="y", labelsize=7)
    ax.set_ylabel("pitch", fontsize=7, labelpad=2)


# --------------------------------------------------------------------- discovery
def draw_labeled_patterns(ax, groups, mmap, part_lookup=None, part=None, default_part=0, unmatched=None,
                          row_label="", max_internal_span=MAX_INTERNAL_SPAN, malformed=None):
    """groups: [(color, text_label, [occurrence, ...]), ...]. Draws each
    occurrence as a box and tags the EARLIEST occurrence in this lane with a
    small text label, so a box's identity (which pattern/motif it is) is
    readable straight off the plot instead of needing a separate legend
    entry per colour. Draws only occurrences whose majority voice == `part`
    (if given); an occurrence that matches no real note falls back to a
    single fixed `default_part` (NOT "whichever lane happens to be asking" --
    that bug made unmatched occurrences get drawn once per lane, in every
    voice). `unmatched`, if given a list, gets one appended per unmatched
    occurrence, for a count.

    An occurrence (one 5-note window) whose own points span more than
    `max_internal_span` measures is excluded -- confirmed against real data
    (Bach-wtc2f23 P2): 4 points clustered normally + 1 point from ~400 beats
    away, i.e. a window-construction bug grabbing a note from the wrong
    place, not a legitimate pattern instance. `malformed`, if given a list,
    gets one appended per excluded occurrence, for a count.

    Returns the number of groups with >=1 box drawn here."""
    n = 0
    for color, text_label, occs in groups:
        boxes = []
        for occ in occs:
            if not occ:
                continue
            if part_lookup is not None and part is not None:
                p = _occ_part(occ, part_lookup)
                if p is None:
                    if unmatched is not None:
                        unmatched.append(1)
                    p = default_part
                if p != part:
                    continue
            ts = [_to_measure(mmap, pt[0]) for pt in occ]
            ps = [pt[1] for pt in occ]
            t0, t1 = min(ts), max(ts)
            if t1 - t0 > max_internal_span:
                if malformed is not None:
                    malformed.append(1)
                continue
            _box(ax, t0, t1 + 0.08, min(ps), max(ps), color)
            boxes.append((t0, t1 + 0.08, min(ps), max(ps)))
        if boxes:
            n += 1
            t0_min = min(b[0] for b in boxes)
            _, _, _, hi0 = min(boxes, key=lambda b: b[0])   # earliest occurrence's pitch range
            ax.text(t0_min, hi0 + 1.0, text_label, fontsize=5.5, color=color, weight="bold",
                    va="bottom", ha="left", zorder=4, clip_on=False)
    return n


def _ref_by_label(piece, name, U):
    """{real annotation label: [occurrence, ...]}, sorted -- unlike
    U.true_patterns_for_mir_eval, which discards the label identity by
    returning a plain list, this keeps it so ground-truth boxes can be
    tagged with their real motif number instead of an arbitrary index."""
    from collections import defaultdict
    lookup = U._note_lookup(piece)
    by_label = defaultdict(list)
    for label, idx_set in U.load_annotation_occurrences(name):
        occ = sorted(lookup[idx] for idx in idx_set if idx in lookup)
        if occ:
            by_label[label].append(occ)
    return dict(sorted(by_label.items()))


def render_discovery(methods, pieces, out_dir, only_part=None, combine_voices=False):
    import mir_eval.pattern as mp
    data = []
    for label, path in methods:
        with open(path) as f:
            data.append((label, json.load(f)["pieces"]))
    names = pieces or sorted({p for _, d in data for p in d})
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        try:
            piece, U = _load_piece(name)
            ref_by_label = _ref_by_label(piece, name, U)
            ref = list(ref_by_label.values())
        except Exception as exc:
            print(f"  skip {name}: {exc!r}")
            continue
        pts = _note_points(piece)
        parts = _parts_of(piece)
        if combine_voices:
            parts = [0]  # single synthetic lane -- all voices overlaid, no per-part split
        elif only_part is not None:
            if only_part not in parts:
                print(f"  skip {name}: no part {only_part} (has {parts})")
                continue
            parts = [only_part]
        mmap = _measure_map(piece)
        part_lookup = None if combine_voices else _beat_pitch_to_part(piece)

        gt_groups = [(PALETTE[i % len(PALETTE)], f"GT {label}", occs)
                    for i, (label, occs) in enumerate(ref_by_label.items())]
        rows = [("Ground truth", gt_groups, None)]
        for label, d in data:
            est = d.get(name)
            occ_f = None
            groups = None
            if est is not None:
                try:
                    occ_f = mp.occurrence_FPR(ref, est)[0]
                except Exception:
                    occ_f = None
                groups = [(PALETTE[k % len(PALETTE)], f"P{k}", pat)
                         for k, pat in enumerate(est) if len(pat) >= 2]
            rows.append((label, groups, occ_f))

        n_lanes = len(rows) * len(parts)
        fig, axes = plt.subplots(n_lanes, 1, sharex=True,
                                 figsize=(14, 1.25 * n_lanes + 0.8), squeeze=False)
        axes = axes[:, 0]
        idx = 0
        unmatched = []
        malformed = []
        for label, groups, occ_f in rows:
            for li, part in enumerate(parts):
                ax = axes[idx]; idx += 1
                _background(ax, pts if combine_voices else [p for p in pts if p[3] == part])
                _coarse_pitch_axis(ax)
                if li == len(parts) - 1 and idx < len(axes):
                    ax.spines["bottom"].set_linewidth(1.4)
                    ax.spines["bottom"].set_color("black")
                if groups is None:
                    ax.text(0.5, 0.5, "no result for this piece", transform=ax.transAxes,
                            ha="center", va="center", fontsize=8, color="gray")
                    n_here = None
                else:
                    lane_part = None if combine_voices else part
                    n_here = draw_labeled_patterns(ax, groups, mmap, part_lookup=part_lookup, part=lane_part,
                                                   default_part=parts[0], unmatched=unmatched,
                                                   row_label=label, malformed=malformed)
                head = None
                if li == 0:
                    stat = f", Occ-F {occ_f:.2f}" if occ_f is not None else \
                           ("" if n_here is None else ", Occ-F n/a")
                    head = f"{label}{stat}"
                tail = None if n_here is None else f"{n_here} motifs" if label == "Ground truth" else f"{n_here} patt"
                label_part = "all voices" if combine_voices else part
                _set_lane_label(ax, _lane_label(head, tail, label_part, len(parts)))
        handles = [
            Patch(facecolor="none", edgecolor="gray",
                 label="'GT n' = ground-truth motif n; 'P n' = discovered pattern n"),
            Patch(facecolor="none", edgecolor="gray",
                 label="ids/colours are per-row -- P2 in one row is unrelated to P2 in another"),
        ]
        _finish(fig, axes, pts, f"{name} -- pattern discovery",
                os.path.join(out_dir, f"{name}_discovery_maps.png"), legend_handles=handles)
        # draw_labeled_patterns rescans every occurrence on each of the len(parts) lane
        # passes, so an unmatched occurrence gets flagged once per lane -- divide back out
        # for the true distinct count. malformed is checked AFTER the per-lane part filter,
        # so each malformed occurrence is only counted once, in its one real lane.
        n_unmatched = len(unmatched) // len(parts)
        n_malformed = len(malformed)
        note = ""
        if n_unmatched:
            note += f"  ({n_unmatched} occurrences couldn't be matched to a real note, routed to voice {parts[0]})"
        if n_malformed:
            note += f"  ({n_malformed} malformed occurrences excluded, internal span > {MAX_INTERNAL_SPAN:.0f} " \
                    f"measures -- likely a window-construction bug, not a real pattern instance)"
        print(f"  wrote {name}_discovery_maps.png{note}", flush=True)


# --------------------------------------------------------------------- retrieval
def render_retrieval(runs, pieces, out_dir, pool, only_part=None, combine_voices=False):
    loaded = []
    for label, path in runs:
        with open(path) as f:
            payload = json.load(f)
        by_piece = {r["piece"]: r for r in payload["piece_results"]
                    if r.get("candidate_pool", pool) == pool and r.get("status") == "ok"}
        loaded.append((label, by_piece))
    names = pieces or sorted({p for _, d in loaded for p in d})
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        first = next((d[name] for _, d in loaded if name in d), None)
        if first is None:
            continue
        try:
            piece, _ = _load_piece(name)
        except Exception as exc:
            print(f"  skip {name}: {exc!r}")
            continue
        pts = _note_points(piece)
        parts = _parts_of(piece)
        if combine_voices:
            parts = [0]  # single synthetic lane -- all voices overlaid, no per-part split
        elif only_part is not None:
            if only_part not in parts:
                print(f"  skip {name}: no part {only_part} (has {parts})")
                continue
            parts = [only_part]
        mmap = _measure_map(piece)
        midi_part = {n["midi_idx"]: int(n.get("part", 0))
                     for m in piece["measures"] for n in m["notes"]}
        span = {}
        for m in piece["measures"]:
            m0 = float(m["start"])
            for n in m["notes"]:
                s = m0 + float(n["start"])
                span[n["midi_idx"]] = (_to_measure(mmap, s), float(n["pitch"]),
                                       _to_measure(mmap, s + float(n["dur"])))
        labels = sorted(first["occurrences"], key=lambda x: int(x))
        color_of = {lab: PALETTE[i % len(PALETTE)] for i, lab in enumerate(labels)}
        queries = {frozenset(o) for occs in first.get("query_occurrences", {}).values() for o in occs}

        def _lane(part):
            return parts.index(part) if part in parts else 0

        n_lanes = (len(loaded) + 1) * len(parts)
        fig, axes = plt.subplots(n_lanes, 1, sharex=True,
                                 figsize=(14, 1.1 * n_lanes + 0.8), squeeze=False)
        axes = axes[:, 0]
        idx = 0

        # ---- ground truth, split into voice lanes ----
        gt_axes = axes[idx: idx + len(parts)]
        idx += len(parts)
        for li, (part, ax) in enumerate(zip(parts, gt_axes)):
            _background(ax, pts if combine_voices else [p for p in pts if p[3] == part])
            _coarse_pitch_axis(ax)
            if li == len(parts) - 1 and idx < len(axes):
                ax.spines["bottom"].set_linewidth(1.4)
                ax.spines["bottom"].set_color("black")
        for lab in labels:
            for occ in first["occurrences"][lab]:
                got = [span[i] for i in occ if i in span]
                if not got:
                    continue
                occ_parts = sorted({midi_part[i] for i in occ if i in midi_part}) or [parts[0]]
                is_q = frozenset(occ) in queries
                for p in occ_parts:
                    if only_part is not None and p != only_part:
                        continue
                    _box(gt_axes[_lane(p)], min(g[0] for g in got), max(g[2] for g in got),
                         min(g[1] for g in got), max(g[1] for g in got), color_of[lab],
                         edge="black" if is_q else None, lw=1.6 if is_q else 0.8)
        for li, part in enumerate(parts):
            head = f"Ground truth ({len(labels)} motifs, black=REF)" if li == 0 else None
            _set_lane_label(gt_axes[li], _lane_label(head, None, part, len(parts)))

        # ---- method rows, each split into voice lanes ----
        for label, d in loaded:
            m_axes = axes[idx: idx + len(parts)]
            idx += len(parts)
            for li, (part, ax) in enumerate(zip(parts, m_axes)):
                _background(ax, pts if combine_voices else [p for p in pts if p[3] == part])
                _coarse_pitch_axis(ax)
                if li == len(parts) - 1 and idx < len(axes):
                    ax.spines["bottom"].set_linewidth(1.4)
                    ax.spines["bottom"].set_color("black")
            r = d.get(name)
            if r is None:
                for li, part in enumerate(parts):
                    m_axes[li].text(0.5, 0.5, "no result for this piece", transform=m_axes[li].transAxes,
                                    ha="center", va="center", fontsize=8, color="gray")
                    head = label if li == 0 else None
                    _set_lane_label(m_axes[li], _lane_label(head, None, part, len(parts)))
                continue
            n_tp = [0] * len(parts)
            n_row = [0] * len(parts)
            for row in r["rows"]:
                if row.get("start_time") is None or not row.get("pitches"):
                    continue
                t0, t1 = _to_measure(mmap, row["start_time"]), _to_measure(mmap, row["end_time"])
                color = color_of.get(str(row["rep_label"]), "black")
                row_parts = row.get("parts") or [parts[0]]
                for p in row_parts:
                    if only_part is not None and p != only_part:
                        continue
                    li = _lane(p)
                    n_row[li] += 1
                    if row.get("is_tp"):
                        n_tp[li] += 1
                        _box(m_axes[li], t0, t1, min(row["pitches"]), max(row["pitches"]), color)
                    else:
                        _box(m_axes[li], t0, t1, min(row["pitches"]), max(row["pitches"]),
                             color, hatch="////", ls="--")
            for li, part in enumerate(parts):
                head = label if li == 0 else None
                tail = f"TP {n_tp[li]}/{n_row[li]}"
                _set_lane_label(m_axes[li], _lane_label(head, tail, part, len(parts)))

        handles = [
            Patch(facecolor="gray", edgecolor="black", alpha=0.4, label="true positive (solid)"),
            Patch(facecolor="none", edgecolor="black", hatch="////", linestyle="--", label="false positive (hatched)"),
            Patch(facecolor="none", edgecolor="black", linewidth=1.6, label="REF query (ground-truth row only)"),
        ]
        _finish(fig, axes, pts, f"{name} -- pattern retrieval ({pool})",
                os.path.join(out_dir, f"{name}_retrieval_maps.png"), legend_handles=handles)
        print(f"  wrote {name}_retrieval_maps.png", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    d = sub.add_parser("discovery")
    d.add_argument("--methods", nargs="+", required=True, metavar="LABEL=discovery_patterns.json")
    d.add_argument("--pieces", nargs="*", default=None)
    d.add_argument("--out-dir", default="maps/discovery")
    d.add_argument("--part", type=int, default=None,
                   help="render only this one voice/part (e.g. 0) instead of every lane -- "
                        "a piece lacking this part is skipped, not silently merged into lane 0.")
    d.add_argument("--combine-voices", action="store_true",
                   help="overlay every voice into ONE lane per row (not split by part, not "
                        "restricted to one part either) -- mutually exclusive with --part.")
    r = sub.add_parser("retrieval")
    r.add_argument("--runs", nargs="+", required=True, metavar="LABEL=retrieval_metrics.json")
    r.add_argument("--pieces", nargs="*", default=None)
    r.add_argument("--pool", default="part-time-window")
    r.add_argument("--out-dir", default="maps/retrieval")
    r.add_argument("--part", type=int, default=None,
                   help="render only this one voice/part (e.g. 0) instead of every lane.")
    r.add_argument("--combine-voices", action="store_true",
                   help="overlay every voice into ONE lane per row -- mutually exclusive with --part.")
    args = ap.parse_args()
    if args.part is not None and args.combine_voices:
        ap.error("--part and --combine-voices are mutually exclusive")
    if args.mode == "discovery":
        render_discovery(_split(args.methods), args.pieces, args.out_dir,
                         only_part=args.part, combine_voices=args.combine_voices)
    else:
        render_retrieval(_split(args.runs), args.pieces, args.out_dir, args.pool,
                         only_part=args.part, combine_voices=args.combine_voices)


if __name__ == "__main__":
    main()
