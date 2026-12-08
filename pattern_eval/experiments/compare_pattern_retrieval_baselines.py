#!/usr/bin/env python3
"""External-baseline (M2BERT / MoEmb) version of evaluate_pattern_retrieval.py.

Same unified hard+soft retrieval evaluation (precision/recall/F1, exact-match,
note/onset coverage, part-time-window candidate pools) as
evaluate_pattern_retrieval.py, with ONLY the encoder swapped: instead of
loading a RAModel graph checkpoint, this loads M2BERT (frozen or
contrastively fine-tuned -- any checkpoint shaped like build_model()'s
{"state_dict": ...}) or MoEmb's per-note 64-d embedding head. Every
downstream step -- candidate pools, scoring kernel, combined hard/soft
metrics, output format -- is reused directly from evaluate_pattern_retrieval
(as `E`), compare_pattern_retrieval (as `HARD`), and
compare_candidate_pool_soft_metrics (as `SOFT`), so results land in the same
tables as the RAModel run.

Usage:
    # M2BERT, frozen baseline checkpoint
    python compare_pattern_retrieval_baselines.py --encoder m2bert \
        --pieces Bach-Invention1 --output_dir results/retrieval/m2bert_frozen

    # M2BERT, after our contrastive fine-tuning
    python compare_pattern_retrieval_baselines.py --encoder m2bert \
        --checkpoint /path/to/backbone_finetuned.ckpt \
        --pieces qualifying26 --output_dir results/retrieval/m2bert_cl

    # MoEmb
    python compare_pattern_retrieval_baselines.py --encoder moemb \
        --pieces qualifying26 --output_dir results/retrieval/moemb

Paths default to the cluster's baseline layout (/scratch/jhenson3/baselines/...)
but every path is overridable via CLI flag or env var -- see
--m2bert-dir/--m2bert-dict/--moemb-dir/--moemb-dict and the
M2B_DIR/M2B_DICT/MOEMB_DIR/MOEMB_DICT env vars. URPATTERN_BASE (env var, same
one urpattern_eval.py already reads) supplies both the annotation XML and the
raw .mid files M2BERT reads.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate_pattern_retrieval as E  # noqa: E402
import pattern_retrieval as PR  # noqa: E402
import compare_pattern_retrieval as HARD  # noqa: E402
import compare_candidate_pool_soft_metrics as SOFT  # noqa: E402
from similarity_kernels import (  # noqa: E402
    add_kernel_args,
    fit_note_transform,
    transform_note_embeddings,
    validate_kernel_args,
)

np = None
torch = None

M2BERT_MAX_LEN = 1024
MOEMB_MAX_LEN = 1024


# ---------------------------------------------------------------------------
# M2BERT encoder (build_model/embed_piece/note_order ported from
# baseline_m2bert.py -- same alignment logic, kept independent of that
# module's hardcoded /scratch paths so this runs unmodified from any bundle
# layout)
# ---------------------------------------------------------------------------

def load_m2bert(ckpt_path, m2bert_dir, dict_path):
    sys.path.insert(0, m2bert_dir)
    from data_creation.prepare_data.model import CP
    from M2BERT.model import MidiModernBERT
    from transformers import AutoConfig

    cp = CP(dict_path)
    c = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    c.vocab_size = 10
    c.max_position_embeddings = M2BERT_MAX_LEN
    c.num_hidden_layers = 12
    c.attention_dropout = 0.1
    c.mlp_dropout = 0.1
    c.pad_token_id = -1
    model = MidiModernBERT(bertConfig=c, e2w=cp.event2word, w2e=cp.word2event)
    state = torch.load(ckpt_path, map_location="cpu")
    state_dict = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    model.load_state_dict(state_dict)
    model.eval()
    return model, cp


def _m2bert_note_order(ev):
    """M2BERT's own event order, with simultaneous runs sorted by pitch to
    match our own note ordering (see baseline_m2bert.py's alignment note)."""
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


def _m2bert_embed_piece(model, cp, midi_path, layer):
    """-> (n_notes, hidden) per-note embeddings in M2BERT's event order."""
    ev = cp.extract_events_stretch_to_4_4(midi_path)
    if not ev:
        return None, None
    words = [[cp.event2word[e.name]["{} {}".format(e.name, e.value)] for e in tup] for tup in ev]
    n = len(words)
    chunks = []
    for i in range(0, n, M2BERT_MAX_LEN):
        c = words[i:i + M2BERT_MAX_LEN]
        if len(c) < M2BERT_MAX_LEN:
            c = c + [cp.pad_word] * (M2BERT_MAX_LEN - len(c))
        chunks.append(c)
    feats = []
    with torch.no_grad():
        for c in chunks:
            ids = torch.tensor(np.array([c], dtype=np.int64))
            hs = model(ids, output_hidden_states=True)["hidden_states"]
            feats.append(hs[layer][0].cpu().numpy())
    return np.concatenate(feats, axis=0)[:n], ev


def encode_ordered_notes_m2bert(model, cp, lookup, midi_path, layer, center=True):
    H, ev = _m2bert_embed_piece(model, cp, midi_path, layer)
    if H is None:
        raise RuntimeError(f"m2bert: no events extracted from {midi_path}")
    order = _m2bert_note_order(ev)
    H = H[order]
    m_pitch = [int(ev[k][2].value) for k in order]

    ours = sorted(lookup.items(), key=lambda kv: kv[1])  # (id, (onset, pitch, end)), time order
    ids = [k for k, _ in ours]
    o_pitch = [int(v[1]) for _, v in ours]

    n = min(len(m_pitch), len(o_pitch))
    agree = sum(1 for a, b in zip(m_pitch[:n], o_pitch[:n]) if a == b) / max(n, 1)
    H, ids = H[:n], ids[:n]
    if center:
        H = H - H.mean(axis=0, keepdims=True)
    return ids, H, agree


# ---------------------------------------------------------------------------
# MoEmb encoder (only the "moemb" embedding head -- MNID/boundary skipped
# since we build our own candidate windows, not theirs)
# ---------------------------------------------------------------------------

def load_moemb(ckpt_path, moemb_dir, dict_path, finetuned_backbone=None):
    sys.path.insert(0, moemb_dir)
    from data_creation.prepare_data.model import CP
    from M2BERT.model import MidiModernBERT
    from M2BERT.finetune_model import TokenClassification
    from transformers import AutoConfig

    cp = CP(dict_path)
    c = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    c.vocab_size = 10
    c.max_position_embeddings = MOEMB_MAX_LEN
    c.num_hidden_layers = 12
    c.attention_dropout = 0.1
    c.mlp_dropout = 0.1
    c.pad_token_id = -1
    model = TokenClassification(
        MidiModernBERT(bertConfig=c, e2w=cp.event2word, w2e=cp.word2event), 64, 768)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    if finetuned_backbone:
        # Our contrastive fine-tuning only ever updates model.backbone (the
        # bare MidiModernBERT, saved with its own unprefixed keys -- see
        # train_contrastive_moemb.py) via a throwaway projection head used
        # only for the InfoNCE loss. MoEmb's real 64-d embedding head
        # (model.classifier, loaded from contrast_0.ckpt above) is untouched
        # by that process, so it's kept as-is and only the backbone is swapped.
        bb_ckpt = torch.load(finetuned_backbone, map_location="cpu", weights_only=False)
        model.midibert.load_state_dict(bb_ckpt["state_dict"], strict=True)
        print(f"  [moemb] swapped in fine-tuned backbone from {finetuned_backbone}", flush=True)
    model.eval()
    return model, cp


def encode_ordered_notes_moemb(model, cp, lookup, concat, piece_name, tmp_dir, center=True):
    from moemb_convert import piece_to_moemb_csv

    os.makedirs(tmp_dir, exist_ok=True)
    note_csv = os.path.join(tmp_dir, f"{piece_name}_notes.csv")
    dbeat_csv = os.path.join(tmp_dir, f"{piece_name}_dbeats.csv")
    n = piece_to_moemb_csv(piece_name, note_csv, dbeat_csv)
    if n < 1:
        raise RuntimeError(f"moemb: piece_to_moemb_csv produced 0 notes for {piece_name}")

    events, tokens, raw = cp.prepare_data_from_csv(note_csv, dbeat_csv, MOEMB_MAX_LEN)
    t = torch.from_numpy(tokens)
    attn = (t[:, :, 0] < 2).float()
    with torch.no_grad():
        pred = model.forward(t, attn, -1)
    # pred: (n_chunks, MOEMB_MAX_LEN, 64). prepare_data_from_csv already chunks
    # through the WHOLE piece for anything over MOEMB_MAX_LEN notes -- but the
    # original baseline_moemb.py's forward() helper (and an earlier version of
    # this function) only ever kept pred[0], silently dropping every note past
    # the first MOEMB_MAX_LEN on longer pieces. Flatten every chunk in order
    # instead, the same way M2BERT's own embed_piece already loops its chunks.
    emb = pred.reshape(-1, pred.shape[-1]).numpy()[:n]  # (n, 64), same token order piece_to_moemb_csv wrote

    # SAME note ordering as piece_to_moemb_csv's CSV writer -- must match EXACTLY,
    # tie-break included, since `emb`'s rows are in the model's token order and this
    # list maps those rows back to real notes. Confirmed bug (fixed here and in
    # baseline_moemb.py): this used to tie-break by midi_idx while the CSV writer's
    # rows.sort() tie-breaks by (pitch, dur, measure) -- for any simultaneous-onset
    # notes (a chord, or several voices attacking together) the model's row and this
    # list could point to two different physical notes, silently swapping which
    # note's embedding got attributed to which pitch.
    rows = []
    for meas in concat["measures"]:
        for nn in meas["notes"]:
            idx = nn.get("midi_idx")
            if idx not in lookup:
                continue
            onset, pitch = lookup[idx][0], lookup[idx][1]
            dur = nn.get("dur", 1.0)
            rows.append(((onset, int(pitch), dur, meas.get("num", 0)), idx))
    rows.sort(key=lambda r: r[0])
    ordered_ids = [idx for _, idx in rows]

    m = min(len(ordered_ids), emb.shape[0])
    ordered_ids, emb = ordered_ids[:m], emb[:m]
    if center:
        emb = emb - emb.mean(axis=0, keepdims=True)
    return ordered_ids, emb


def load_encoder(args):
    """-> (encoder_state dict, encode_fn(piece, lookup, concat, name) -> (ordered, emb, extra))"""
    if args.encoder == "m2bert":
        ckpt = args.checkpoint or _os.path.join(_P.BASELINES_DIR, "m2bert_ckpt/model_best.ckpt")
        dict_path = args.m2bert_dict or os.path.join(
            args.m2bert_dir, "data_creation/prepare_data/dict/CP.pkl")
        model, cp = load_m2bert(ckpt, args.m2bert_dir, dict_path)
        print(f"[m2bert] loaded {ckpt}", flush=True)

        def encode_fn(piece, lookup, concat, name):
            midi_path = os.path.join(PR.URPATTERN_BASE, name, name + ".mid")
            ordered, emb, agree = encode_ordered_notes_m2bert(
                model, cp, lookup, midi_path, args.m2bert_layer,
                center=not args.no_center_embeddings)
            return ordered, emb, {"note_alignment": agree, "checkpoint": ckpt}

        return {"model": model, "cp": cp, "checkpoint": ckpt}, encode_fn

    ckpt = args.checkpoint or _os.path.join(_P.BASELINES_DIR, "moemb_ckpt/contrast_0.ckpt")
    dict_path = args.moemb_dict or os.path.join(
        args.moemb_dir, "data_creation/prepare_data/dict/CP.pkl")
    model, cp = load_moemb(ckpt, args.moemb_dir, dict_path,
                            finetuned_backbone=args.moemb_finetuned_backbone)
    print(f"[moemb] loaded {ckpt}", flush=True)

    def encode_fn(piece, lookup, concat, name):
        ordered, emb = encode_ordered_notes_moemb(
            model, cp, lookup, concat, name, args.moemb_tmp_dir,
            center=not args.no_center_embeddings)
        return ordered, emb, {"checkpoint": ckpt,
                               "finetuned_backbone": args.moemb_finetuned_backbone}

    return {"model": model, "cp": cp, "checkpoint": ckpt,
            "finetuned_backbone": args.moemb_finetuned_backbone}, encode_fn


def _note_lookup_with_end(piece):
    """midi_idx -> (onset, pitch, end), independent of whatever tuple shape
    urpattern_eval._note_lookup currently returns in a given bundle.

    pattern_retrieval.py's reference_duration()/part_time_candidates() need
    the end field (added alongside part-time-window candidate pooling), but
    several already-validated baseline scripts (baseline_moemb.py,
    diagonal_extract.py, local_alignment.py, encoding_context_compare.py,
    urpattern_eval.py's own true/discovered_patterns_for_mir_eval) build
    mir_eval.pattern (onset, midi) tuples straight from that shared lookup,
    and mir_eval hard-rejects anything but a strict 2-tuple. Rather than
    changing the shared _note_lookup (which would require patching every one
    of those call sites to stay correct), we compute our own 3-tuple lookup
    here and never touch the shared one.
    """
    lookup = {}
    for m in piece["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            start = m_start + float(n["start"])
            lookup[n["midi_idx"]] = (start, float(n["pitch"]), start + float(n["dur"]))
    return lookup


# ---------------------------------------------------------------------------
# Retrieval evaluation -- identical to evaluate_pattern_retrieval.py's
# evaluate_piece, minus graph_kwargs/cfg handling, with the encode step
# swapped for a baseline encoder.
# ---------------------------------------------------------------------------

def evaluate_piece(encode_fn, name, args):
    piece = PR.load_piece(name)
    lookup = _note_lookup_with_end(piece)
    concat, *_ = PR.concatenate_parts(piece)
    ordered, emb, extra = encode_fn(piece, lookup, concat, name)
    emb = transform_note_embeddings(
        emb, fit_note_transform(PR.np, emb, args.similarity_kernel, eps=args.kernel_eps))
    row_of = {mid: i for i, mid in enumerate(ordered)}
    occurrences = PR._occurrences_by_label(name, set(ordered))
    refs = PR.ref_occurrences_by_label(name, sorted(occurrences), occurrences, lookup, args.min_ref_match)
    report = None
    if args.exclude_containing_motifs:
        occurrences, refs, report = E.filter_containing_occurrences(occurrences, refs, lookup)
    queries, vectors = {}, {}
    for label in sorted(occurrences):
        vectors[label], queries[label] = SOFT.prototype_for_label(
            label, occurrences, row_of, emb, args.query_mode, refs, args.query_k)
    top_k = (sum(len(occs) - (0 if args.include_query else len(queries[label]))
                 for label, occs in occurrences.items()) if args.top_k == "auto"
             else None if args.top_k == "all" else int(args.top_k))
    results = []
    for pool in args.candidate_pools:
        ranked = {}
        for label, query in vectors.items():
            if query is None:
                continue
            candidates = E.candidate_rows(pool, piece, label, occurrences, refs, lookup, ordered, emb, args)
            ranked[label] = SOFT.retrieve_from_candidates(
                label, candidates, query, queries[label],
                not args.include_query, HARD._kernel_args(args))
        if args.isolated:
            plan = []
            for label, label_ranked in ranked.items():
                if args.top_k == "auto":
                    label_top_k = len(occurrences[label]) - (0 if args.include_query else len(queries[label]))
                elif args.top_k == "all":
                    label_top_k = None
                else:
                    label_top_k = int(args.top_k)
                if label_top_k != 0:
                    plan.extend(PR.build_overall_plan({label: label_ranked}, label_top_k, not args.allow_overlap))
        else:
            plan = [] if top_k == 0 else PR.build_overall_plan(ranked, top_k, not args.allow_overlap)
        metrics, details = E.combined_metrics(plan, occurrences, lookup, queries, args)
        per_label = {label: E.combined_metrics(
            [r for r in plan if r["rep_label"] == label],
            {label: occurrences[label]}, lookup, queries, args)[0]
            for label in sorted(occurrences)}
        serialized = []
        for rank, row in enumerate(details, 1):
            serialized.append({**row, **PR._row_with_time(row, lookup), "rank": rank,
                               "parts": sorted({n.get("part", 0) for m in piece["measures"]
                                                for n in m["notes"] if n["midi_idx"] in row["midi_indices"]})})
        result = dict(piece=name, candidate_pool=pool, status="ok", n_labels=len(occurrences),
                      top_k="all" if top_k is None else top_k, metrics=metrics, per_label=per_label,
                      n_unresolved_ref=sum(label not in refs for label in occurrences),
                      unresolved_ref_labels=[label for label in occurrences if label not in refs],
                      encoder=args.encoder, encoder_info=extra, annotation_filter=report, rows=serialized,
                      onset_definition="motif_start_same_label_round6_one_to_one",
                      occurrences={label: [sorted(occ) for occ in occs] for label, occs in occurrences.items()},
                      query_occurrences={label: [sorted(occ) for occ in occs] for label, occs in queries.items()},
                      ref_durations={label: PR.reference_duration(label, occurrences, refs, lookup)
                                     for label in occurrences})
        if not args.no_viz:
            PR.plot_retrieval_plan(str(Path(args.output_dir) / f"{name}_{pool}.png"), name,
                                   occurrences, queries, details, lookup, piece,
                                   exclude_query=not args.include_query)
        results.append(result)
    return results


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--encoder", choices=["m2bert", "moemb"], required=True)
    ap.add_argument("--pieces", type=HARD._parse_pieces, default="qualifying26")
    ap.add_argument("--checkpoint", default=None,
                    help="m2bert: path to a {'state_dict': ...} checkpoint (frozen "
                         "model_best.ckpt or our fine-tuned backbone_finetuned.ckpt). "
                         "moemb: path to the moemb embedding-head checkpoint "
                         "(contrast_0.ckpt).")
    ap.add_argument("--m2bert-dir", default=os.environ.get(
        "M2B_DIR", _os.path.join(_P.BASELINES_DIR, "M2BERT-main")))
    ap.add_argument("--m2bert-dict", default=os.environ.get("M2B_DICT", None),
                    help="defaults to <m2bert-dir>/data_creation/prepare_data/dict/CP.pkl")
    ap.add_argument("--m2bert-layer", type=int, default=int(os.environ.get("M2B_LAYER", "-1")))
    ap.add_argument("--moemb-dir", default=os.environ.get(
        "MOEMB_DIR", _os.path.join(_P.BASELINES_DIR, "MoEmb-main")))
    ap.add_argument("--moemb-dict", default=os.environ.get("MOEMB_DICT", None),
                    help="defaults to <moemb-dir>/data_creation/prepare_data/dict/CP.pkl")
    ap.add_argument("--moemb-tmp-dir", default=os.environ.get("MOEMB_TMP_DIR", "/tmp/moemb_csv"))
    ap.add_argument("--moemb-finetuned-backbone", default=os.environ.get("MOEMB_FINETUNED_BACKBONE"),
                    help="path to our contrastively fine-tuned MoEmb backbone "
                         "(backbone_finetuned.ckpt, bare MidiModernBERT state_dict). "
                         "Our fine-tuning only ever touches the backbone, not MoEmb's "
                         "real 64-d embedding head, so this is loaded on TOP of "
                         "--checkpoint/contrast_0.ckpt: the embedding head stays theirs, "
                         "only the backbone weights are swapped.")
    ap.add_argument("--candidate-pools", default="part-time-window",
                    help=f"Comma list: {', '.join(E.POOLS)}.")
    ap.add_argument("--query-mode", choices=["ref", "first", "first-k", "all"], default="ref")
    ap.add_argument("--query-k", type=int, default=1)
    ap.add_argument("--candidate-stride", type=int, default=1)
    ap.add_argument("--top-k", default="auto")
    ap.add_argument("--isolated", action="store_true",
                    help="retrieve each true pattern independently with its own top-k "
                         "budget and overlap-resolution pass (no cross-pattern budget/"
                         "overlap competition) -- mirrors evaluate_pattern_retrieval.py's "
                         "--isolated for the baseline (M2BERT/MoEmb) encoders.")
    ap.add_argument("--overlap-threshold", type=float, default=0.5)
    ap.add_argument("--min-ref-match", type=float, default=0.5)
    inclusion = ap.add_mutually_exclusive_group()
    inclusion.add_argument("--include-query", dest="include_query", action="store_true")
    inclusion.add_argument("--exclude-query", dest="include_query", action="store_false")
    ap.set_defaults(include_query=True)
    ap.add_argument("--allow-overlap", action="store_true")
    ap.add_argument("--include-overlap", action="store_true")
    ap.add_argument("--duration-mode", choices=["ref", "all-occurrences"], default="ref")
    ap.add_argument("--exclude-containing-motifs", action="store_true")
    ap.add_argument("--no-center-embeddings", action="store_true")
    ap.add_argument("--no-viz", action="store_true")
    ap.add_argument("--output_dir", "--output-dir", default="results/retrieval/baseline_unified")
    add_kernel_args(ap)
    args = ap.parse_args(argv)
    args.candidate_pools = list(dict.fromkeys(p.strip() for p in args.candidate_pools.split(",") if p.strip()))
    if not args.candidate_pools or any(p not in E.POOLS for p in args.candidate_pools):
        ap.error(f"--candidate-pools must contain one or more of {E.POOLS}")
    for key in ("candidate_stride", "query_k"):
        value = getattr(args, key)
        if value is not None and not value > 0:
            ap.error(f"--{key.replace('_', '-')} must be positive")
    if args.top_k not in ("auto", "all"):
        try:
            if int(args.top_k) < 1:
                raise ValueError
        except ValueError:
            ap.error("--top-k must be auto, all, or a positive integer")
    if not 0 < args.overlap_threshold <= 1:
        ap.error("--overlap-threshold must be in (0, 1]")
    if not 0 <= args.min_ref_match <= 1:
        ap.error("--min-ref-match must be in [0, 1]")
    validate_kernel_args(ap, args)
    return args


def main(argv=None):
    args = parse_args(argv)
    global np, torch
    import numpy as _np
    import torch as _torch
    np, torch = _np, _torch
    PR.load_runtime_dependencies()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    _, encode_fn = load_encoder(args)

    results = []
    for name in args.pieces:
        print(name, flush=True)
        try:
            piece_results = evaluate_piece(encode_fn, name, args)
        except Exception as exc:
            piece_results = [dict(piece=name, candidate_pool=pool, status="error", error=repr(exc))
                             for pool in args.candidate_pools]
            print(f"  ERROR: {exc!r}", flush=True)
        results.extend(piece_results)
        for result in piece_results:
            if result["status"] == "ok":
                m = result["metrics"]
                print(f"  {result['candidate_pool']}: F1={m['f1']:.4f} exact_F1={m['exact_f1']:.4f} "
                      f"note_cov={m['note_coverage']:.4f} onset_cov={m['onset_coverage']:.4f}", flush=True)

    E.write_reports(out, args, results, extra={"encoder": args.encoder})
    print(f"Results: {out}", flush=True)
    if not any(r["status"] == "ok" for r in results):
        raise SystemExit("No pieces evaluated successfully; see retrieval_metrics.json")


if __name__ == "__main__":
    main()
