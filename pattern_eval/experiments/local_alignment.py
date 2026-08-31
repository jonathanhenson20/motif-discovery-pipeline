#!/usr/bin/env python3
"""
Smith-Waterman local alignment core, shared by two users:

  1. OUR METHOD  -- align a piece against ITSELF over the note-embedding
     similarity matrix. Each local alignment is a repeated passage, and its
     endpoints ARE the extent, discovered rather than imposed by a window.
  2. ZHU ET AL. BASELINE -- the same DP over diatonic interval sequences per
     voice, with no learning at all (CMMR 2023, "A Novel Local Alignment-Based
     Approach to Motif Extraction in Polyphonic Music").

Why this rather than diagonal_extract.py's run-scanner: that assumes a CONSTANT
offset between two occurrences, so an inserted passing tone or a rhythmic
augmentation shifts the offset mid-pattern and breaks the diagonal into
fragments. Smith-Waterman follows a match through insertions and deletions,
which is exactly the case a motif-discovery system has to survive.

Self-alignment needs two departures from textbook SW:
  * the main diagonal is masked out (a piece trivially aligns to itself)
  * we want MANY local alignments, not the single best one, so we repeatedly
    take the best remaining and mask its cells (Waterman-Eggert style)
"""
import numpy as np


def smith_waterman(S, gap=0.5, min_score=3.0, max_alignments=200, mask_band=4):
    """Local alignments of a sequence against itself over score matrix S.

    S           (n,n) float, already centred/normalised; positive = similar.
    gap         linear gap penalty per inserted/deleted note.
    min_score   discard alignments scoring below this.
    mask_band   cells within this many of the main diagonal are excluded, so a
                passage cannot align to itself or to its immediate neighbours.

    ONE dynamic-programming pass, then traceback from every high-scoring cell in
    descending order, skipping any that revisits cells already claimed. Textbook
    Waterman-Eggert re-runs the whole DP after masking each alignment, which at
    n~1700 and 200 alignments is ~5.5e8 inner-loop steps per piece; this is the
    standard approximation and is ~200x cheaper.

    Returns list of dicts: i0,i1,j0,j1 (inclusive note-index spans) and score.
    """
    nr, nc = S.shape
    W = S.astype(np.float64).copy()
    # The diagonal mask only means anything for SELF-alignment (square S). For a
    # rectangular submatrix -- two different spans being aligned to each other --
    # there is no trivial self-match to suppress, and building an (nr,nr) mask
    # against an (nr,nc) array raises IndexError.
    if mask_band > 0 and nr == nc:
        idx = np.arange(nr)
        W[np.abs(idx[:, None] - idx[None, :]) <= mask_band] = -np.inf

    H = np.zeros((nr + 1, nc + 1))
    ptr = np.zeros((nr + 1, nc + 1), dtype=np.int8)   # 0 stop 1 diag 2 up 3 left
    for i in range(1, nr + 1):
        wi = W[i - 1]
        Hprev, Hcur, pcur = H[i - 1], H[i], ptr[i]
        # diagonal and up terms vectorise; only the left term is sequential
        diag = Hprev[:-1] + wi
        up = Hprev[1:] - gap
        left = 0.0
        for j in range(1, nc + 1):
            d, u, l = diag[j - 1], up[j - 1], left - gap
            m, p = 0.0, 0
            if d > m: m, p = d, 1
            if u > m: m, p = u, 2
            if l > m: m, p = l, 3
            Hcur[j] = m; pcur[j] = p
            left = m

    flat = H[1:, 1:].ravel()
    cand = np.flatnonzero(flat >= min_score)
    if cand.size == 0:
        return []
    cand = cand[np.argsort(-flat[cand])]

    used = np.zeros((nr + 1, nc + 1), dtype=bool)
    out = []
    for c in cand[: max_alignments * 40]:
        i, j = int(c // nc) + 1, int(c % nc) + 1
        if used[i, j] or ptr[i, j] == 0:
            continue
        cells, path, clash = [], [], False
        while ptr[i, j] != 0:
            if used[i, j]:
                clash = True
                break
            path.append((i, j))
            p = ptr[i, j]
            if p == 1:
                cells.append((i - 1, j - 1)); i -= 1; j -= 1
            elif p == 2:
                i -= 1
            else:
                j -= 1
        if clash or not cells:
            continue
        for (a, b) in path:
            used[a, b] = True
        cells.reverse()
        i0, j0 = cells[0]; i1, j1 = cells[-1]
        out.append(dict(i0=i0, i1=i1, j0=j0, j1=j1, score=float(flat[c])))
        if len(out) >= max_alignments:
            break
    return out


def interval_score_matrix(seq_a, seq_b, match=1.0, mismatch=-1.0):
    """Substitution matrix for the Zhu-style symbolic baseline: +match where two
    interval symbols agree, -mismatch otherwise."""
    a = np.asarray(seq_a)[:, None]
    b = np.asarray(seq_b)[None, :]
    return np.where(a == b, match, mismatch)


def alignments_to_patterns(aligns, ordered_ids, lookup, overlap=0.7):
    """Local alignments -> mir_eval patterns.

    Each alignment contributes two spans (one per side). Spans that overlap by
    >= `overlap` (Jaccard over note indices) are treated as the same occurrence,
    and spans linked by an alignment are unioned into one pattern -- so a motif
    appearing three times becomes one pattern with three occurrences rather than
    three disconnected pairs.
    """
    spans, parent = [], {}

    def canon(a, b):
        for k, (x, y) in enumerate(spans):
            inter = min(b, y) - max(a, x) + 1
            if inter > 0 and inter / (max(b, y) - min(a, x) + 1) >= overlap:
                return k
        spans.append((a, b))
        return len(spans) - 1

    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x]); x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        parent.setdefault(ra, ra); parent.setdefault(rb, rb)
        if ra != rb:
            parent[ra] = rb

    for al in aligns:
        a = canon(min(al["i0"], al["i1"]), max(al["i0"], al["i1"]))
        b = canon(min(al["j0"], al["j1"]), max(al["j0"], al["j1"]))
        parent.setdefault(a, a); parent.setdefault(b, b)
        union(a, b)

    comps = {}
    for k in range(len(spans)):
        comps.setdefault(find(k), []).append(k)

    patterns = []
    for members in comps.values():
        if len(members) < 2:
            continue
        occs = []
        for k in members:
            lo, hi = spans[k]
            occ = sorted(lookup[ordered_ids[t]] for t in range(lo, hi + 1)
                         if ordered_ids[t] in lookup)
            if occ:
                occs.append(occ)
        if len(occs) >= 2:
            patterns.append(occs)
    return patterns
