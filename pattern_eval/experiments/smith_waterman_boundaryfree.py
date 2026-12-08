"""
Boundary-free Smith-Waterman motif discovery.

The existing smith_waterman_clustering.py still chops the piece into FIXED
windows first (make_beat_windows/make_windows) and only uses Smith-Waterman
as a similarity METRIC between whole windows -- it never actually uses DP's
real capability (finding variable-length matches wherever they occur). This
script does that properly:

1. Build ONE continuous pitch-interval string PER VOICE (no windowing at all
   -- every note-to-note interval in that voice, in time order).
2. Self-align each voice's string against itself via Smith-Waterman WITH
   traceback (not just a score), excluding near-diagonal trivial matches
   (a subsequence trivially "matches" itself and its immediate neighbors).
3. Iteratively extract the single best-scoring non-trivial match, record it
   as a pair of occurrences of the same pattern, mask out those positions
   (replace with a sentinel that can never match anything), and repeat --
   the classic way to pull multiple distinct repeated patterns out of one
   alignment matrix instead of just the single best one.
4. Group discovered occurrence-pairs into motif clusters via union-find:
   if occurrence A and B are linked by a found pair, and B and C are linked
   by another, A/B/C all belong to the same recurring-pattern group.
5. Score discovered groups against the true annotated motif occurrences.

Also supports cross-voice alignment (comparing voice 0's string against
voice 1's), since a real match can span voices (e.g. imitative entries),
which per-window Smith-Waterman with all-parts-pooling could never find and
per-voice-only self-alignment would also miss.
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()
import sys
# (repo code folders are on sys.path via paths.add_code_paths())
from collections import defaultdict
import numpy as np

from urpattern_eval import load_piece, load_annotations, load_annotation_occurrences

MIN_MATCH_LEN = 3       # shortest interval-sequence match worth keeping (== 4 notes)
MIN_SCORE = 4           # minimum SW score to keep extracting more matches
MIN_DIAGONAL_GAP = 4    # exclude alignments where the two matched regions are
                        # within this many positions of each other (trivial self-overlap)
MASK_SENTINEL = -9999   # replaces matched positions so they can't match again


def build_voice_sequences(piece_dict):
    """Returns {part: (interval_seq, midi_idx_seq)} -- midi_idx_seq[i] and
    midi_idx_seq[i+1] are the two notes whose interval is interval_seq[i],
    so a match at interval-sequence position i can be mapped back to real
    notes for scoring against annotations."""
    notes_by_part = {}
    for m in piece_dict["measures"]:
        m_start = float(m["start"])
        for n in m["notes"]:
            part = n.get("part", 0)
            abs_start = m_start + float(n["start"])
            notes_by_part.setdefault(part, []).append((abs_start, n["midi_idx"], n["pitch"]))
    result = {}
    for part, seq in notes_by_part.items():
        seq.sort()
        pitches = [p for _, _, p in seq]
        midi_idxs = [idx for _, idx, _ in seq]
        intervals = [pitches[i + 1] - pitches[i] for i in range(len(pitches) - 1)]
        result[part] = (intervals, midi_idxs)
    return result


def _is_match(a, b, tolerance):
    """a/b are two pitch-intervals (signed semitone differences). Exact
    equality (tolerance=0) requires identical intervals -- but a real motif's
    own occurrences often vary slightly (a leap-led statement vs. a plain
    stepwise one, a chromatic passing tone swapped for a diatonic one), so
    exact matching can fail to link genuine restatements of the same idea.
    tolerance > 0 treats intervals within that many semitones of each other
    as a match too (e.g. tolerance=1 lets a whole-step and a half-step both
    count as "a small step up")."""
    return abs(a - b) <= tolerance


def sw_traceback(seq1, seq2, match=2, mismatch=-1, gap=-1,
                  exclude_diagonal=False, min_gap=MIN_DIAGONAL_GAP, max_len=None, tolerance=0):
    """Smith-Waterman local alignment WITH traceback -- returns
    (best_score, i_range, j_range) for the single best-scoring local match,
    (i_range/j_range are (start, end) exclusive, into seq1/seq2
    respectively). exclude_diagonal=True (for self-alignment) skips any
    candidate match where the i and j ranges are within min_gap of each
    other, since a sequence trivially aligns with itself along/near the
    main diagonal -- that's not a real repeat, just a tautology.

    max_len caps alignment length DURING the DP itself (not just truncating
    the traceback afterward) -- plain Smith-Waterman's gap moves can "coast"
    along accumulating a positive score over a very long, mostly-mismatched
    stretch without requiring many real character matches, which is exactly
    what produced degenerate multi-hundred-note "matches" before this cap
    existed. Tracking a parallel length array L alongside the score array H
    and refusing any transition that would push length past max_len forces
    local restarts instead, keeping matches to genuinely tight, high-
    identity runs.

    tolerance: see _is_match -- 0 is exact-match (the original behavior).
    """
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0:
        return 0, (0, 0), (0, 0)
    H = np.zeros((n + 1, m + 1), dtype=np.int32)
    L = np.zeros((n + 1, m + 1), dtype=np.int32)  # alignment length ending at (i,j)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            if seq1[i - 1] == MASK_SENTINEL or seq2[j - 1] == MASK_SENTINEL:
                H[i, j] = 0
                L[i, j] = 0
                continue
            s = match if _is_match(seq1[i - 1], seq2[j - 1], tolerance) else mismatch
            candidates = [(0, 0)]
            for di, dj, delta in ((1, 1, s), (1, 0, gap), (0, 1, gap)):
                pi, pj = i - di, j - dj
                new_len = L[pi, pj] + 1
                if max_len is not None and new_len > max_len:
                    continue
                candidates.append((H[pi, pj] + delta, new_len))
            best_score, best_len = max(candidates, key=lambda x: x[0])
            H[i, j] = max(0, best_score)
            L[i, j] = best_len if best_score > 0 else 0

    # find best-scoring cell that isn't trivially near the diagonal (when
    # excluding it), searching in descending score order
    flat_order = np.argsort(H, axis=None)[::-1]
    for flat_idx in flat_order:
        i, j = np.unravel_index(flat_idx, H.shape)
        if H[i, j] <= 0:
            break
        if exclude_diagonal and abs(i - j) < min_gap:
            continue
        # traceback from (i, j) to reconstruct the match's start
        ci, cj = i, j
        while ci > 0 and cj > 0 and H[ci, cj] > 0:
            s = match if _is_match(seq1[ci - 1], seq2[cj - 1], tolerance) else mismatch
            if H[ci, cj] == H[ci - 1, cj - 1] + s:
                ci, cj = ci - 1, cj - 1
            elif H[ci, cj] == H[ci - 1, cj] + gap:
                ci -= 1
            else:
                cj -= 1
        if exclude_diagonal and (i - ci) < MIN_MATCH_LEN:
            continue
        return int(H[i, j]), (ci, i), (cj, j)
    return 0, (0, 0), (0, 0)


def find_repeated_regions(interval_seq, self_align=True, other_seq=None, max_matches=30,
                           mismatch=-1, gap=-1, max_len=None, tolerance=0):
    """Iteratively extracts the best-scoring match, masks it out, repeats.
    self_align=True: find repeats WITHIN interval_seq (excludes near-
    diagonal trivial self-matches). self_align=False: aligns interval_seq
    against other_seq instead (cross-voice matching).
    Returns list of (score, (i_start,i_end), (j_start,j_end))."""
    seq1 = list(interval_seq)
    seq2 = seq1 if self_align else list(other_seq)
    matches = []
    for _ in range(max_matches):
        score, i_range, j_range = sw_traceback(seq1, seq2, mismatch=mismatch, gap=gap,
                                                exclude_diagonal=self_align, max_len=max_len,
                                                tolerance=tolerance)
        if score < MIN_SCORE or (i_range[1] - i_range[0]) < MIN_MATCH_LEN:
            break
        matches.append((score, i_range, j_range))
        for k in range(*i_range):
            seq1[k] = MASK_SENTINEL
        if not self_align:
            for k in range(*j_range):
                seq2[k] = MASK_SENTINEL
        else:
            for k in range(*j_range):
                seq1[k] = MASK_SENTINEL
    return matches


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def run_piece(piece_name, mismatch=-1, gap=-1, max_len=8, tag="", report_path=None, tolerance=0,
              min_overlap_frac=0.5):
    piece_dict = load_piece(piece_name)
    note_to_motif = load_annotations(piece_name)
    voice_seqs = build_voice_sequences(piece_dict)

    print(f"\n{'='*60}\n{piece_name} {tag}\n{'='*60}")
    print(f"  config: mismatch={mismatch} gap={gap} max_len={max_len} tolerance={tolerance}")
    for part, (intervals, _) in voice_seqs.items():
        print(f"  voice {part}: {len(intervals)+1} notes, {len(intervals)} intervals")

    # occurrence spans as (part, midi_idx_start_pos, midi_idx_end_pos) in
    # terms of NOTE indices within that voice's own note list (not interval
    # index -- a match spanning interval positions [i,j) covers notes [i,j])
    occurrences = []  # (part, note_idx_start, note_idx_end)
    uf = UnionFind()

    # within-voice self-alignment
    for part, (intervals, midi_idxs) in voice_seqs.items():
        matches = find_repeated_regions(intervals, self_align=True, mismatch=mismatch,
                                         gap=gap, max_len=max_len, tolerance=tolerance)
        print(f"  voice {part} self-alignment: {len(matches)} repeated regions found "
              f"(lengths: {[i[1]-i[0] for _, i, _ in matches]})")
        for score, i_range, j_range in matches:
            occ_a = (part, i_range[0], i_range[1] + 1)
            occ_b = (part, j_range[0], j_range[1] + 1)
            idx_a, idx_b = len(occurrences), len(occurrences) + 1
            occurrences.append(occ_a)
            occurrences.append(occ_b)
            uf.union(idx_a, idx_b)

    # cross-voice alignment (all pairs of distinct voices)
    parts = sorted(voice_seqs.keys())
    for pi in range(len(parts)):
        for pj in range(pi + 1, len(parts)):
            p1, p2 = parts[pi], parts[pj]
            seq1, midi1 = voice_seqs[p1]
            seq2, midi2 = voice_seqs[p2]
            matches = find_repeated_regions(seq1, self_align=False, other_seq=seq2,
                                             mismatch=mismatch, gap=gap, max_len=max_len,
                                             tolerance=tolerance)
            print(f"  voice {p1} <-> voice {p2} cross-alignment: {len(matches)} matches found "
                  f"(lengths: {[i[1]-i[0] for _, i, _ in matches]})")
            for score, i_range, j_range in matches:
                occ_a = (p1, i_range[0], i_range[1] + 1)
                occ_b = (p2, j_range[0], j_range[1] + 1)
                idx_a, idx_b = len(occurrences), len(occurrences) + 1
                occurrences.append(occ_a)
                occurrences.append(occ_b)
                uf.union(idx_a, idx_b)

    # merge occurrences that overlap the SAME physical notes but were found
    # by different alignment calls (e.g. one statement of a motif caught by
    # self-alignment, another statement of the same motif caught separately
    # by cross-voice alignment) -- without this, each alignment call's
    # greedy iterative masking can only ever pair up 2 occurrences at a
    # time, so a motif genuinely stated 3+ times gets fragmented into
    # multiple disjoint 2-occurrence groups instead of one real group.
    #
    # Requiring only ANY overlap (even a single shared note) was tried first
    # and confirmed too permissive: it let unrelated matches chain together
    # transitively (A overlaps B, B overlaps C, ...) until nearly the whole
    # piece collapsed into one mega-group -- the opposite failure mode from
    # the original 58-fragments problem. min_overlap_frac requires the
    # shared span to cover a real fraction of the SHORTER occurrence before
    # merging, so two spans that only incidentally clip each other by a note
    # or two no longer cascade everything together.
    by_part = defaultdict(list)
    for i, (part, start, end) in enumerate(occurrences):
        by_part[part].append(i)
    for part, idxs in by_part.items():
        idxs.sort(key=lambda i: occurrences[i][1])
        for a in range(len(idxs)):
            ia = idxs[a]
            _, sa, ea = occurrences[ia]
            for b in range(a + 1, len(idxs)):
                ib = idxs[b]
                _, sb, eb = occurrences[ib]
                if sb >= ea:
                    break
                # overlapping note-index ranges within the same voice
                overlap = min(ea, eb) - max(sa, sb)
                if overlap <= 0:
                    continue
                shorter_len = min(ea - sa, eb - sb)
                if overlap / shorter_len >= min_overlap_frac:
                    uf.union(ia, ib)

    # group occurrences by union-find root -> discovered "motif" groups
    groups = {}
    for i, occ in enumerate(occurrences):
        root = uf.find(i)
        groups.setdefault(root, []).append(occ)
    groups = {k: v for k, v in groups.items() if len(v) >= 2}
    print(f"\n  {len(groups)} discovered motif groups (>=2 occurrences), "
          f"{sum(len(v) for v in groups.values())} total occurrences")

    # score against ground truth: for each discovered occurrence, find which
    # true midi_idx set it covers, and check majority-vote true label
    voice_midi_idxs = {part: midi for part, (_, midi) in voice_seqs.items()}
    for gi, (root, occs) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))[:10]):
        true_label_votes = {}
        for part, note_i_start, note_i_end in occs:
            midi_idxs = voice_midi_idxs[part][note_i_start:note_i_end]
            for idx in midi_idxs:
                for label in note_to_motif.get(idx, []):
                    true_label_votes[label] = true_label_votes.get(label, 0) + 1
        best_label = max(true_label_votes, key=true_label_votes.get) if true_label_votes else None
        print(f"    group {gi}: {len(occs)} occurrences, best-matching true motif = {best_label}, "
              f"vote breakdown = {true_label_votes}")

    if report_path is not None:
        # per-NOTE cluster assignment: 0 = not covered by any discovered
        # group (real "unclustered" bucket, distinct from any found group),
        # else 1-indexed group number. Reuses the same 5-column format
        # (Window OrigPart OrigTime TrueMotif Cluster) as
        # urpattern_eval_concatenated.py's reconstructed reports, so
        # reconstruct_pattern_map.py can render it with zero changes.
        note_cluster = {}  # (part, note_pos) -> cluster id
        for gi, (root, occs) in enumerate(sorted(groups.items(), key=lambda kv: -len(kv[1]))):
            for part, note_i_start, note_i_end in occs:
                for pos in range(note_i_start, note_i_end):
                    note_cluster[(part, pos)] = gi + 1

        with open(report_path, "w") as f:
            n_parts = len(voice_seqs)
            f.write(f"URPattern Motif Eval (RECONSTRUCTED): {piece_name}-smithwaterman  "
                    f"(1note windows, {n_parts} voices)\n")
            f.write(f"Threshold: n/a (Smith-Waterman)  mismatch={mismatch} gap={gap} "
                    f"max_len={max_len} tolerance={tolerance}\n\n")
            f.write("[smith_waterman_boundaryfree]\n\n")
            f.write("  Window  OrigPart  OrigTime  TrueMotif  Cluster\n")
            for part, (intervals, midi_idxs) in voice_seqs.items():
                # per-voice absolute note times (recompute since build_voice_sequences
                # only kept intervals/midi_idxs, not the times themselves)
                pass
            notes_by_part = {}
            for m in piece_dict["measures"]:
                m_start = float(m["start"])
                for n in m["notes"]:
                    p = n.get("part", 0)
                    notes_by_part.setdefault(p, []).append((m_start + float(n["start"]), n["midi_idx"]))
            for part in notes_by_part:
                notes_by_part[part].sort()

            for part, seq in sorted(notes_by_part.items()):
                for pos, (abs_time, midi_idx) in enumerate(seq):
                    labels = note_to_motif.get(midi_idx, [])
                    tl_str = str(labels[0]) if len(labels) == 1 else "-"
                    cluster = note_cluster.get((part, pos), 0)
                    f.write(f"    t{abs_time:.2f}  {part:>8d}  {abs_time:8.2f}  {tl_str:>9s}  {cluster}\n")
        print(f"  report written -> {report_path}")


REPORT_DIR = _os.path.join(_P.HOME_ANALYSIS_OUT, "pattern_recognition/contrastive/contrastive_dpitch_v19/urpattern_eval_concatenated")

if __name__ == "__main__":
    import os
    os.makedirs(REPORT_DIR, exist_ok=True)
    for piece in ["Bach-Invention1"]:
        piece_dir = f"{REPORT_DIR}/{piece}"
        os.makedirs(piece_dir, exist_ok=True)
        # original (uncapped) config, for direct before/after comparison
        run_piece(piece, mismatch=-1, gap=-1, max_len=None, tag="-- original (no length cap)")
        # requested: cap matches at 8 notes -- write a report for this one so
        # the pattern map can be rendered and inspected visually
        run_piece(piece, mismatch=-1, gap=-1, max_len=8, tag="-- max_len=8 notes",
                  report_path=f"{piece_dir}/{piece}_smithwaterman_maxlen8_report.txt")
        # stricter mismatch penalty on top of the length cap
        run_piece(piece, mismatch=-2, gap=-1, max_len=8, tag="-- max_len=8, stricter mismatch=-2")
        # even tighter cap, in case 8 still isn't tight enough
        run_piece(piece, mismatch=-1, gap=-1, max_len=5, tag="-- max_len=5 notes")
        # approximate matching: allow intervals within 1 semitone of each
        # other to count as a match, so a motif's own varied restatements
        # (e.g. a leap-led vs. stepwise version) can still link up -- write
        # a report for this one too so it can be compared visually against
        # the exact-match max_len=8 pattern map
        run_piece(piece, mismatch=-1, gap=-1, max_len=8, tag="-- max_len=8, tolerance=1",
                  tolerance=1, report_path=f"{piece_dir}/{piece}_smithwaterman_maxlen8_tol1_report.txt")
        run_piece(piece, mismatch=-1, gap=-1, max_len=8, tag="-- max_len=8, tolerance=2",
                  tolerance=2, report_path=f"{piece_dir}/{piece}_smithwaterman_maxlen8_tol2_report.txt")
