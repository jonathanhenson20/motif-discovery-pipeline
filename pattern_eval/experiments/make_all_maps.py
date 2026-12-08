#!/usr/bin/env python3
"""Build every pattern map for the standard comparison in one command.

    python make_all_maps.py                 # reads .\\results, writes .\\maps
    python make_all_maps.py D:\\results D:\\maps

Rows (in this order; any whose file is missing is skipped with a note):
  discovery  results/discovery/<name>/discovery_patterns.json
             tismir, v25 (from discover_ours.py), m2bert_frozen, m2bert_cl, moemb
  retrieval  results/retrieval/<run>/retrieval_metrics.json
             patterngraph_tismir, patterngraph_v25_stageAB, m2bert_frozen, m2bert_cl, moemb

v25 is Stage A (window CL) + Stage B (note-correspondence loss) combined --
the only "after CL" checkpoint in this comparison. v24 (Stage A only) was
just for isolating the two stages against each other and isn't part of the
baseline set; drop its rows below and rerun if you need it back.

Output: maps/discovery/<piece>_discovery_maps.png, maps/retrieval/<piece>_retrieval_maps.png
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_pattern_maps as R  # noqa: E402

DISCOVERY = [
    ("PatternGraph before CL", "discovery/tismir/discovery_patterns.json"),
    ("PatternGraph after CL", "discovery/v25/discovery_patterns.json"),
    ("PatternGraph v28 (time-windows)", "discovery/v28/discovery_patterns.json"),
    ("PatternGraph notewin_v2 (notes 2-9)", "discovery/notewin_v2/discovery_patterns.json"),
    ("PatternGraph timewin_v2 (time, fixed)", "discovery/timewin_v2/discovery_patterns.json"),
    ("PatternGraph pad1beat", "discovery/pad1beat/discovery_patterns.json"),
    ("PatternGraph pad1bar", "discovery/pad1bar/discovery_patterns.json"),
    ("PatternGraph weighted, no pad", "discovery/weighted_nopad/discovery_patterns.json"),
    ("PatternGraph weighted, pad real", "discovery/weighted_padreal/discovery_patterns.json"),
    ("PatternGraph weighted, pad crop", "discovery/weighted_padcrop/discovery_patterns.json"),
    ("PatternGraph relevant datasets, no pad", "discovery/relevant_nopad/discovery_patterns.json"),
    ("PatternGraph relevant datasets, pad real", "discovery/relevant_padreal/discovery_patterns.json"),
    ("PatternGraph relevant datasets, pad crop", "discovery/relevant_padcrop/discovery_patterns.json"),
    ("PatternGraph padcrop isolated (frac 0.5)", "discovery/padcrop_isolated/discovery_patterns.json"),
    ("PatternGraph padcrop isolated (frac 0.25)", "discovery/padcrop_frac025/discovery_patterns.json"),
    ("M2BERT frozen", "discovery/m2bert_frozen/discovery_patterns.json"),
    ("M2BERT after CL", "discovery/m2bert_cl/discovery_patterns.json"),
    ("MoEmb", "discovery/moemb/discovery_patterns.json"),
]
RETRIEVAL = [
    ("PatternGraph before CL", "retrieval/patterngraph_tismir/retrieval_metrics.json"),
    ("PatternGraph after CL", "retrieval/patterngraph_v25_stageAB/retrieval_metrics.json"),
    ("PatternGraph v28 (time-windows)", "retrieval/patterngraph_v28/retrieval_metrics.json"),
    ("PatternGraph notewin_v2 (notes 2-9)", "retrieval/patterngraph_notewin_v2/retrieval_metrics.json"),
    ("PatternGraph timewin_v2 (time, fixed)", "retrieval/patterngraph_timewin_v2/retrieval_metrics.json"),
    ("PatternGraph pad1beat", "retrieval/patterngraph_pad1beat/retrieval_metrics.json"),
    ("PatternGraph pad1bar", "retrieval/patterngraph_pad1bar/retrieval_metrics.json"),
    ("PatternGraph weighted, no pad", "retrieval/patterngraph_weighted_nopad/retrieval_metrics.json"),
    ("PatternGraph weighted, pad real", "retrieval/patterngraph_weighted_padreal/retrieval_metrics.json"),
    ("PatternGraph weighted, pad crop", "retrieval/patterngraph_weighted_padcrop/retrieval_metrics.json"),
    ("PatternGraph relevant datasets, no pad", "retrieval/patterngraph_relevant_nopad/retrieval_metrics.json"),
    ("PatternGraph relevant datasets, pad real", "retrieval/patterngraph_relevant_padreal/retrieval_metrics.json"),
    ("PatternGraph relevant datasets, pad crop", "retrieval/patterngraph_relevant_padcrop/retrieval_metrics.json"),
    ("PatternGraph padcrop isolated (frac 0.5)", "retrieval/patterngraph_padcrop_isolated/retrieval_metrics.json"),
    ("PatternGraph padcrop isolated (frac 0.25)", "retrieval/patterngraph_padcrop_frac025/retrieval_metrics.json"),
    ("M2BERT frozen", "retrieval/m2bert_frozen/retrieval_metrics.json"),
    ("M2BERT after CL", "retrieval/m2bert_cl/retrieval_metrics.json"),
    ("MoEmb", "retrieval/moemb/retrieval_metrics.json"),
]


def _present(rows, root, kind):
    keep = []
    for label, rel in rows:
        path = os.path.join(root, *rel.split("/"))
        if os.path.exists(path):
            keep.append((label, path))
        else:
            print(f"[{kind}] missing, skipped: {label}  ({path})")
    return keep


def _slug(label):
    return "".join(c if c.isalnum() else "_" for c in label).strip("_")


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else "maps"
    disc = _present(DISCOVERY, root, "discovery")
    if disc:
        R.render_discovery(disc, None, os.path.join(out, "discovery"))
        for label, path in disc:   # one folder per method, one PNG per piece
            R.render_discovery([(label, path)], None, os.path.join(out, "by_method", _slug(label), "discovery"))
    retr = _present(RETRIEVAL, root, "retrieval")
    if retr:
        R.render_retrieval(retr, None, os.path.join(out, "retrieval"), "part-time-window")
        for label, path in retr:
            R.render_retrieval([(label, path)], None, os.path.join(out, "by_method", _slug(label), "retrieval"),
                               "part-time-window")


if __name__ == "__main__":
    main()
