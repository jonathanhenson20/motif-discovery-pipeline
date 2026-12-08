"""Tiny helper: save each discovery method's per-piece patterns so
render_pattern_maps.py can draw them.

Format (mir_eval.pattern's own): a piece's patterns are a list of patterns,
each a list of occurrences, each a list of (onset, pitch[, ...]) points.
Saved as {"method": name, "pieces": {piece: [[[ [onset, pitch], ... ], ...], ...]}}.
"""
import json
import os


def _pairs(est):
    return [[[[float(pt[0]), float(pt[1])] for pt in occ] for occ in pat] for pat in est]


class PatternDump:
    def __init__(self, out_dir, method, filename="discovery_patterns.json"):
        self.path = os.path.join(out_dir or os.getcwd(), filename)
        self.method = method
        self.pieces = {}

    def add(self, piece, est):
        self.pieces[piece] = _pairs(est)

    def save(self):
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        with open(self.path, "w") as f:
            json.dump({"method": self.method, "pieces": self.pieces}, f)
        print(f"wrote {self.path} ({len(self.pieces)} pieces)")
