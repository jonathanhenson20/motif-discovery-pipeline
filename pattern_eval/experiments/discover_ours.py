#!/usr/bin/env python3
"""Our model's pattern DISCOVERY, saving per-piece patterns for the maps.

Same pipeline as encoding_context_compare.py's default row (5-note windows,
concatenated voicing, per-window encoding, mean-centred cosine, Otsu +
average-linkage, one occurrence per window), EXCEPT window construction uses
make_windows_no_voice_splice() below instead of ECC.make_win() -- a
confirmed bug (see that function's docstring) where a window can straddle
the artificial seam between two voices' concatenated blocks, grouping notes
that are hundreds of beats apart in real time. Because of that fix, Est/Occ/
3L here will NOT exactly match the previously-published ~0.33 Occ for
tismir, which was computed with the buggy windowing still in place -- some
pieces had 50-90+ malformed windows (see Bach-wtc2f23, Mozart-ClarinetQuintet-
K581-3). Writes <DISC_OUT_DIR>/<checkpoint>/discovery_patterns.json for each
checkpoint.

    python discover_ours.py                          # tismir, v24, v25, all 26 pieces
    python discover_ours.py Bach-Invention1 ...      # subset
    ENC_CKPTS=tismir,v25 python discover_ours.py     # choose checkpoints
"""
import os
import sys

os.environ.setdefault("ENC_CKPTS", "tismir,v25")   # v25 = Stage A+B combined, the only "after CL" checkpoint used
os.environ.setdefault("ENC_ENCODINGS", "per_window")
os.environ.setdefault("ENC_WINDOWS", "5note")
os.environ.setdefault("ENC_VOICES", "concatenated")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json  # noqa: E402

import numpy as np  # noqa: E402

import encoding_context_compare as ECC  # noqa: E402
from pattern_dump import PatternDump  # noqa: E402


def make_windows_no_voice_splice(concat_dict, n_notes=5, step=None):
    """Same behaviour as urpattern_eval.make_note_count_windows (which
    ECC.make_win calls for concatenated voicing), EXCEPT a window is never
    allowed to straddle two different real voices/parts.

    Confirmed bug in the original: concatenate_parts() lays voice 2's notes
    immediately after voice 1's in the CONCATENATED timeline (purely an
    artifact of windowing, not real time). The original function sorts and
    slices ALL notes as one continuous stream, so right at that seam it
    groups voice 1's last few notes with voice 2's first few into one
    "window". Looked up by their TRUE (non-concatenated) onset, those notes
    can be hundreds of beats apart. Confirmed directly on Bach-wtc2f23: a
    window grouping midi_idx 635-638 (real onset ~410-412, part 1) with
    midi_idx 639 (real onset 16.0, part 2) purely because 639 comes right
    after 638 in the concatenated ordering -- not a real pattern instance.

    Fixed here (not in urpattern_eval.py itself) because that function is
    shared with other voicing schemes -- "blended" voicing deliberately lets
    windows mix notes from different real parts (simultaneous cross-voice
    content), so the fix can't live in the shared function without breaking
    that case. Only safe to use on a CONCATENATED piece dict.

    Same return format as the original: [(label, snippet), ...].
    """
    if step is None:
        step = n_notes
    all_notes = []
    for m in concat_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            abs_start = m_start + float(n["start"])
            all_notes.append({**n, "_abs_start": abs_start, "_part": n.get("part", 0)})
    all_notes.sort(key=lambda n: (n["_abs_start"], n["_part"]))

    # split into contiguous same-part runs -- concatenation guarantees each
    # voice's notes form one contiguous block in this sorted order
    runs = []
    for n in all_notes:
        if runs and runs[-1][-1]["_part"] == n["_part"]:
            runs[-1].append(n)
        else:
            runs.append([n])

    windows = []
    for run in runs:
        for i in range(0, len(run) - n_notes + 1, step):
            window_notes = run[i:i + n_notes]
            t_start = window_notes[0]["_abs_start"]
            t_end = max(x["_abs_start"] + float(x.get("dur", 0.0)) for x in window_notes)
            notes_out = []
            for x in window_notes:
                note = {k: v for k, v in x.items() if not k.startswith("_")}
                note["start"] = x["_abs_start"] - t_start
                notes_out.append(note)
            synthetic_measure = {"start": t_start, "dur": t_end - t_start,
                                 "num": int(t_start), "notes": notes_out}
            snippet = {"name": concat_dict["name"],
                      "metadata": {"n_notes": n_notes, "window_index": i},
                      "measures": [synthetic_measure]}
            windows.append((f"n{len(windows)}", snippet))
    return windows


def main():
    pieces = sys.argv[1:] or ECC.QUALIFYING_26
    out_root = os.environ.get("DISC_OUT_DIR", os.path.join("results", "discovery"))
    # 2026-10-27: both ENC_ENCODINGS was already declared (os.environ.setdefault
    # above) but never actually threaded through to the embed() call below,
    # which hardcoded the literal "per_window" string regardless -- fixed
    # here. "whole_piece" encodes the piece ONCE as a single graph (every
    # note gets its true neighbors regardless of window boundaries; only the
    # POOLING is windowed -- see get_embeddings_whole_piece's docstring),
    # vs. the default "per_window" (each window is its own tiny isolated
    # graph, no context beyond its own few notes). ENC_STEP (new) controls
    # window stride independent of window size: default None reproduces
    # current non-overlapping tiling (step=n_notes); a smaller value gives
    # overlapping/sliding windows. Neither changes occurrence-formatting
    # (patterns() below stays "per_window" regardless -- that's a different,
    # unrelated axis: whether consecutive same-cluster windows get merged
    # into one occurrence, not how windows are encoded).
    encoding = os.environ.get("ENC_ENCODINGS", "per_window")
    step = os.environ.get("ENC_STEP")
    step = int(step) if step else None
    # 2026-11-03: ENC_VOICES was declared (os.environ.setdefault above) but
    # never actually threaded through -- this hardcoded "concatenated"
    # regardless, same bug pattern as ENC_ENCODINGS/ENC_STEP above. Matters a
    # lot for the keep-all-voices-trained checkpoints (poly_diatonic/
    # allvoices/poly_diatonic_moredata): "concatenated" RE-TIMES voice 2 to
    # start after voice 1 ends (see voice_variants's docstring) -- an
    # artificial, non-simultaneous reconstruction of the piece, while
    # training built those checkpoints' windows from notes sorted by TRUE
    # onset (genuine simultaneity, i.e. "blended" semantics). Every prior
    # discovery eval for those three checkpoints used concatenated, i.e. a
    # representation that doesn't match what they were trained on -- doesn't
    # affect single-voice checkpoints (weighted_padcrop, tismir, etc.) at
    # all, since blended/concatenated/split are identical when there's only
    # one voice to begin with.
    #
    # make_windows_no_voice_splice's own voice-splice-avoidance logic is
    # ONLY correct for concatenated (it fixes a seam specific to that
    # re-timing) -- blended has no such seam (true onset order already
    # naturally spans simultaneous voices, that's the whole point), so it
    # uses ECC.make_win (the plain windower) instead.
    voicing = os.environ.get("ENC_VOICES", "concatenated")
    for name, ckpt, cfg in ECC.CKPTS:
        print(f"\n### {name}  encoding={encoding}  step={step or 'n_notes (non-overlapping)'}  voicing={voicing}", flush=True)
        model = ECC.load_model(ckpt, cfg)
        pool = ECC.load_pool(ckpt)
        dump = PatternDump(os.path.join(out_root, name), name)
        scores = []
        for p in pieces:
            try:
                piece_dict = ECC.load_piece(p)
                snippets, embs = [], []
                for sub in ECC.voice_variants(piece_dict, voicing):
                    if voicing == "concatenated":
                        w = make_windows_no_voice_splice(sub, n_notes=5, step=step)
                    else:
                        w = ECC.make_win(sub, n_notes=5)
                    if not w:
                        continue
                    for (_, sn), em in zip(w, ECC.embed(model, pool, sub, w, encoding)):
                        if em is not None:
                            snippets.append(sn)
                            embs.append(em)
                if len(embs) < 3:
                    continue
                labels = ECC.cluster(embs)
                est = ECC.patterns(piece_dict, snippets, list(labels), "per_window")
                est = [pat for pat in est if len(pat) >= 2]
                dump.add(p, est)
                s = ECC.score(ECC.true_patterns_for_mir_eval(piece_dict, p), est)
                if s:
                    scores.append(s)
                print(f"  {p:<38} patterns={len(est):4d}  "
                      + (f"Est={s[0]:.3f} Occ={s[1]:.3f} 3L={s[2]:.3f}" if s else "unscored"),
                      flush=True)
            except Exception as exc:
                print(f"  !!! {p}: {type(exc).__name__}: {exc}", flush=True)
        dump.save()
        if scores:
            a = np.mean(scores, axis=0)
            nz = sum(1 for x in scores if x[1] > 0)
            print(f"  {name}: Est={a[0]:.3f} Occ={a[1]:.3f} 3L={a[2]:.3f}  Occ>0 {nz}/{len(scores)}")
            # 2026-11-03: ECC.score() now returns 9 values (F1 x3 first, same
            # as always, then P/R x3 appended -- see its own comment) so a[3:]
            # gives macro P/R for est/occ/tl without touching the F1 fields any
            # other reader (summarize_all_results.py, etc.) already depends on.
            print(f"    Est P={a[3]:.3f} R={a[4]:.3f}  Occ P={a[5]:.3f} R={a[6]:.3f}  "
                  f"3L P={a[7]:.3f} R={a[8]:.3f}")
            # same shape as baseline_m2bert.py/baseline_moemb.py's summary JSON, so
            # summarize_all_results.py can read all 5 methods' discovery numbers uniformly
            summary_path = os.path.join(out_root, name, "summary.json")
            with open(summary_path, "w") as f:
                json.dump(dict(est=float(a[0]), occ=float(a[1]), tl=float(a[2]),
                              est_p=float(a[3]), est_r=float(a[4]),
                              occ_p=float(a[5]), occ_r=float(a[6]),
                              tl_p=float(a[7]), tl_r=float(a[8]),
                              nonzero=nz, n=len(scores)), f, indent=2)
            print(f"  wrote {summary_path}")


if __name__ == "__main__":
    main()
