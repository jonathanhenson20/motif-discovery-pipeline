#!/usr/bin/env python3
"""Dataset-level query-conditioned pattern retrieval evaluation."""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import csv
import json
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pattern_retrieval as PR  # noqa: E402
from edge_policy import set_unconditioned_topk_edges  # noqa: E402
from qualifying_pieces import QUALIFYING_26  # noqa: E402
from retrieval_metrics import retrieval_plan_metrics  # noqa: E402
from similarity_kernels import (  # noqa: E402
    add_kernel_args,
    fit_note_transform,
    transform_note_embeddings,
    validate_kernel_args,
)


def _parse_pieces(s):
    if s == "qualifying26":
        return list(QUALIFYING_26)
    pieces = [part.strip() for part in s.split(",") if part.strip()]
    if not pieces:
        raise argparse.ArgumentTypeError("--pieces must be qualifying26 or a comma list")
    return pieces


def _kernel_args(args):
    return {
        "kernel": args.similarity_kernel,
        "poly_degree": args.kernel_poly_degree,
        "poly_scale": args.kernel_poly_scale,
        "poly_offset": args.kernel_poly_offset,
        "rbf_gamma": args.kernel_rbf_gamma,
        "eps": args.kernel_eps,
    }


def evaluate_piece(model, cfg_path, piece_name, args, kernel_args):
    piece = PR.load_piece(piece_name)
    lookup = PR._note_lookup(piece)
    concat, *_ = PR.concatenate_parts(piece)
    graph_kwargs = PR.graph_kwargs_from_cfg(cfg_path)
    ordered_midi, emb = PR.encode_ordered_notes(
        model,
        concat,
        lookup,
        graph_kwargs=graph_kwargs,
        center=not args.no_center_embeddings,
    )
    note_transform = fit_note_transform(PR.np, emb, args.similarity_kernel, eps=args.kernel_eps)
    sim_emb = transform_note_embeddings(emb, note_transform)
    row_of = {idx: i for i, idx in enumerate(ordered_midi)}

    occurrences = PR._occurrences_by_label(piece_name, set(ordered_midi))
    labels = sorted(occurrences)
    ref_occurrences = PR.ref_occurrences_by_label(
        piece_name, labels, occurrences, lookup, min_match=args.min_ref_match)
    unresolved = [label for label in labels if label not in ref_occurrences]

    per_label = {}
    query_occs_by_label = {}
    for label in labels:
        query, query_occs = PR.prototype_for_label(
            label, occurrences, row_of, sim_emb, args.query_mode, ref_occurrences)
        if query is None:
            continue
        query_occs_by_label[label] = query_occs
        per_label[label] = PR.retrieve_for_label(
            label, occurrences, query, query_occs, ordered_midi, sim_emb,
            args.candidate_stride, exclude_query=not args.include_query,
            kernel_args=kernel_args, piece=piece,
            ref_duration=PR.reference_duration(label, occurrences, ref_occurrences, lookup))

    if args.top_k == "auto":
        top_k = sum(
            len(occs) - (0 if args.include_query else len(query_occs_by_label.get(label, [])))
            for label, occs in occurrences.items()
        )
    elif args.top_k == "all":
        top_k = None
    else:
        top_k = int(args.top_k)

    plan = PR.build_overall_plan(per_label, top_k, avoid_overlap=not args.allow_overlap)
    metrics = retrieval_plan_metrics(
        plan,
        occurrences,
        query_occs_by_label,
        args.overlap_threshold,
        exclude_query=not args.include_query,
    )
    return {
        "piece": piece_name,
        "labels": labels,
        "n_labels": len(labels),
        "top_k": top_k,
        "unresolved_ref_labels": unresolved,
        "graph_kwargs": graph_kwargs,
        "ref_durations": {
            label: PR.reference_duration(label, occurrences, ref_occurrences, lookup)
            for label in labels
        },
        "metrics": metrics,
    }


def _aggregate(rows):
    good = [row for row in rows if row["status"] == "ok"]
    tp = sum(row["tp"] for row in good)
    fp = sum(row["fp"] for row in good)
    fn = sum(row["fn"] for row in good)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    macro_f1_vals = [row["f1"] for row in good]
    macro_precision_vals = [row["precision"] for row in good]
    macro_recall_vals = [row["recall"] for row in good]
    return {
        "n_pieces_ok": len(good),
        "n_pieces_failed": len(rows) - len(good),
        "micro_precision": precision,
        "micro_recall": recall,
        "micro_f1": f1,
        "micro_tp": tp,
        "micro_fp": fp,
        "micro_fn": fn,
        "macro_precision": float(PR.np.mean(macro_precision_vals)) if macro_precision_vals else None,
        "macro_recall": float(PR.np.mean(macro_recall_vals)) if macro_recall_vals else None,
        "macro_f1": float(PR.np.mean(macro_f1_vals)) if macro_f1_vals else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pieces", default="qualifying26", type=_parse_pieces)
    ap.add_argument("--checkpoint", default=PR.DEFAULT_CHECKPOINT)
    ap.add_argument("--cfg", default=PR.DEFAULT_CFG)
    ap.add_argument("--query-mode", choices=["ref", "first", "all"], default="ref")
    ap.add_argument("--candidate-stride", type=int, default=1,
                    help="Sample every N distinct note onsets within each part (default: 1).")
    ap.add_argument("--top-k", default="auto")
    ap.add_argument("--overlap-threshold", type=float, default=0.5)
    ap.add_argument("--min-ref-match", type=float, default=0.5)
    query_group = ap.add_mutually_exclusive_group()
    query_group.add_argument("--include-query", dest="include_query", action="store_true",
                             help="Include REF/query occurrences in candidates and evaluation (default).")
    query_group.add_argument("--exclude-query", dest="include_query", action="store_false",
                             help="Exclude exact query occurrences from candidates and evaluation.")
    ap.set_defaults(include_query=True)
    ap.add_argument("--allow-overlap", action="store_true")
    ap.add_argument("--edge-top-k", type=int, default=None,
                    help="Override the learned edge selector to unconditioned top-k per destination.")
    ap.add_argument("--no-center-embeddings", action="store_true",
                    help="Use raw model h vectors instead of subtracting the piece-level mean.")
    ap.add_argument("--output_dir", default="results/retrieval/qualifying26_default_native_cosine")
    add_kernel_args(ap)
    args = ap.parse_args()

    if args.candidate_stride < 1:
        ap.error("--candidate-stride must be >= 1")
    if args.top_k not in ("auto", "all"):
        try:
            if int(args.top_k) < 1:
                raise ValueError
        except ValueError:
            ap.error("--top-k must be 'auto', 'all', or a positive integer")
    if not (0.0 < args.overlap_threshold <= 1.0):
        ap.error("--overlap-threshold must be in (0, 1]")
    if not (0.0 <= args.min_ref_match <= 1.0):
        ap.error("--min-ref-match must be in [0, 1]")
    if args.edge_top_k is not None and args.edge_top_k < 1:
        ap.error("--edge-top-k must be >= 1")
    validate_kernel_args(ap, args)

    PR.load_runtime_dependencies()
    os.makedirs(args.output_dir, exist_ok=True)
    kernel_args = _kernel_args(args)

    model = PR.load_model(args.checkpoint, args.cfg)
    if args.edge_top_k is not None:
        n_modules = set_unconditioned_topk_edges(model, args.edge_top_k)
        print(f"[edge] using unconditioned top-{args.edge_top_k} in {n_modules} module(s)",
              flush=True)

    rows = []
    details = {
        "checkpoint": args.checkpoint,
        "cfg": args.cfg,
        "pieces": args.pieces,
        "query_mode": args.query_mode,
        "candidate_mode": "part_ref_duration",
        "top_k": args.top_k,
        "include_query": args.include_query,
        "allow_overlap": args.allow_overlap,
        "overlap_threshold": args.overlap_threshold,
        "similarity_kernel": args.similarity_kernel,
        "edge_top_k_override": args.edge_top_k,
        "center_embeddings": not args.no_center_embeddings,
        "piece_results": {},
    }

    for piece_name in args.pieces:
        print(f"  {piece_name}", flush=True)
        try:
            result = evaluate_piece(model, args.cfg, piece_name, args, kernel_args)
            metrics = result["metrics"]
            row = {
                "piece": piece_name,
                "status": "ok",
                "n_labels": result["n_labels"],
                "top_k": result["top_k"] if result["top_k"] is not None else "all",
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "n_reference": metrics["n_reference"],
                "n_unresolved_ref": len(result["unresolved_ref_labels"]),
                "unresolved_ref_labels": result["unresolved_ref_labels"],
                "error": "",
            }
            details["piece_results"][piece_name] = {
                **{k: v for k, v in result.items() if k != "metrics"},
                "metrics": {k: v for k, v in metrics.items() if k != "rows"},
            }
        except Exception as exc:
            row = {
                "piece": piece_name,
                "status": "error",
                "n_labels": None,
                "top_k": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "n_reference": 0,
                "n_unresolved_ref": None,
                "unresolved_ref_labels": [],
                "error": repr(exc),
            }
            details["piece_results"][piece_name] = {"error": repr(exc)}
            print(f"    [error] {exc!r}", flush=True)
        rows.append(row)

    aggregate = _aggregate(rows)
    details["aggregate"] = aggregate

    csv_path = os.path.join(args.output_dir, "piece_retrieval_metrics.csv")
    summary_path = os.path.join(args.output_dir, "summary.csv")
    json_path = os.path.join(args.output_dir, "retrieval_metrics.json")

    with open(csv_path, "w", newline="") as f:
        fieldnames = [
            "piece", "status", "n_labels", "top_k", "precision", "recall", "f1",
            "tp", "fp", "fn", "n_reference", "n_unresolved_ref",
            "unresolved_ref_labels", "error",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(summary_path, "w", newline="") as f:
        fieldnames = list(aggregate)
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(aggregate)

    with open(json_path, "w") as f:
        json.dump(details, f, indent=2)

    print(
        "\nAggregate retrieval: "
        f"micro_P={aggregate['micro_precision']:.4f} "
        f"micro_R={aggregate['micro_recall']:.4f} "
        f"micro_F1={aggregate['micro_f1']:.4f} "
        f"macro_F1={aggregate['macro_f1']:.4f} "
        f"TP={aggregate['micro_tp']} FP={aggregate['micro_fp']} FN={aggregate['micro_fn']}",
        flush=True,
    )
    print(f"wrote {csv_path}")
    print(f"wrote {summary_path}")
    print(f"wrote {json_path}")


if __name__ == "__main__":
    main()
