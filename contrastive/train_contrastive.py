#!/usr/bin/env python3
"""
train_contrastive.py

Fine-tunes PatternGraph with flat symmetric SimCLR / InfoNCE over musical transforms.
After training, re-run analyze_transforms.py pointing at the new checkpoint to
compare t-SNE / cosine results against the pretrained baseline.

Usage:
    python train_contrastive.py
    python train_contrastive.py --epochs 5 --batch-size 128
"""

from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import sys
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split

RAMODEL = Path(_P.RAMODEL_DIR)
CONTRASTIVE = Path(__file__).parent
sys.path.insert(0, str(RAMODEL))
sys.path.insert(0, str(CONTRASTIVE))

import dataset as dataset_module
from dataset import (
    ContrastiveGraphDataset, contrastive_collate,
    WholePieceContrastiveDataset, whole_piece_collate,
    HardNegativeBatchSampler,
)
from module import GraphSimCLR, GraphSimCLRWholePiece


class _SetEpochCallback(pl.Callback):
    """Calls dataset.set_epoch(current_epoch) at the start of each epoch --
    see ContrastiveGraphDataset.set_epoch's docstring for why this matters."""
    def __init__(self, dataset):
        self.dataset = dataset

    def on_train_epoch_start(self, trainer, pl_module):
        self.dataset.set_epoch(trainer.current_epoch)


# The 2026-08-22 TISMIR backbone. Requires RAModel on the ismir2026 branch: its
# config drops the is_vertical/drum_pair edge fields and adds a typed edge_kind
# channel, matching the new build_candidates. The previous dpitch-fixed backbone
# (below, kept for the record) will NOT load on that branch, and this one will
# not load on main -- one era per branch.
#   OLD: ~/runs/graph_edge_pretrain_dpitch_fixed/epoch27-step73927-val_loss2.5640.ckpt
CKPT_DIR  = Path(_os.path.join(_P.PRETRAIN_SCRATCH, "4bar-2beat-rhythm-pitch-top20"))
CKPT_PATH = CKPT_DIR / "epoch37-step357826-val_loss3.4517.ckpt"
CFG_PATH  = CKPT_DIR / "config.yaml"
JSONL_DIR = Path(_os.path.join(_P.DATA_ROOT, "processed_jsonl_files"))
DATASETS  = [
    "bachchorales", "barbershop", "bimmuda", "cmad", "cocopops",
    "essen", "melodyhub", "pop909_official_train", "urmp",
]
# 2026-10-13 dataset-relevance ablation: drops cmad/cocopops/essen/bimmuda,
# the four judged least stylistically close to URPattern's classical/art-
# music repertoire (vs. bachchorales/urmp/pop909's closer fit) -- a
# relevance argument, not a data-quality one. Select with --datasets relevant.
RELEVANT_DATASETS = ["bachchorales", "barbershop", "melodyhub", "pop909_official_train", "urmp"]
# 2026-10-25 "keep all tracks" direction: confirmed by sampling raw part-
# counts across 15 songs/dataset -- bachchorales (4 parts, SATB), barbershop
# (6), cmad (5-17, variable ensemble size), pop909_official_train (3), urmp
# (2-3) are genuinely multi-voice in their raw form; bimmuda/cocopops/essen/
# melodyhub are single-part even before any melody extraction, so running
# them with --keep-all-voices would be a no-op. Select with --datasets
# polyphonic. Note this is NOT identical to RELEVANT_DATASETS: melodyhub is
# relevant but monophonic (drops out here), cmad is polyphonic but judged
# not stylistically close to URPattern (included here anyway, since the
# instruction was "only polyphonic", not "polyphonic and relevant").
POLYPHONIC_DATASETS = ["bachchorales", "barbershop", "cmad", "pop909_official_train", "urmp"]


def resolve_jsonl(ds: str) -> Path:
    for suffix in ("_processed.jsonl", ".jsonl"):
        p = JSONL_DIR / f"{ds}{suffix}"
        if p.exists():
            return p
    return JSONL_DIR / f"{ds}_processed.jsonl"


def load_backbone(pretrain_dir=None, edge_k_top_override=None):
    """pretrain_dir: directory containing a single *.ckpt + config.yaml, e.g. a
    freshly-extracted ~/runs/<name>/ (see small-window.zip, 2026-09-09). Falls
    back to the hardcoded tismir CKPT_DIR/CKPT_PATH/CFG_PATH above when None,
    so every prior call site (no args) is unaffected.

    edge_k_top_override: when set, overrides cfg.model.edge_pred.k_top to this
    value AND forces k_top_horizontal/k_top_vertical to null -- e.g. the
    small-window checkpoint's own config ships k_top_horizontal=3/k_top_vertical=2
    (separate per-edge-type budgets); this flag switches to a single unified
    top-k across all edge types instead, without needing a second physical
    config.yaml on disk. None (default) leaves the loaded config untouched --
    "the original config setting" is just calling this with no override."""
    from omegaconf import OmegaConf
    from hydra.utils import instantiate

    if pretrain_dir is not None:
        ckpts = list(Path(pretrain_dir).glob("*.ckpt"))
        if len(ckpts) != 1:
            raise SystemExit(f"[backbone] expected exactly one *.ckpt in {pretrain_dir}, found {len(ckpts)}")
        ckpt_path = ckpts[0]
        cfg_path = Path(pretrain_dir) / "config.yaml"
    else:
        ckpt_path, cfg_path = CKPT_PATH, CFG_PATH

    cfg = OmegaConf.load(cfg_path)
    if edge_k_top_override is not None:
        cfg.model.edge_pred.k_top = edge_k_top_override
        cfg.model.edge_pred.k_top_horizontal = None
        cfg.model.edge_pred.k_top_vertical = None
        print(f"[backbone] edge_pred override: k_top={edge_k_top_override}, "
              f"k_top_horizontal=null, k_top_vertical=null")

    model = instantiate(cfg.model)
    ckpt  = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[backbone] loaded {ckpt_path}")
    print(f"[backbone] missing={len(missing)} unexpected={len(unexpected)}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir",           type=Path,  default=Path(_P.RUNS_DIR))
    parser.add_argument("--chunk-bars",        type=int,   default=4)
    parser.add_argument("--stride-bars",       type=int,   default=None,
                        help="window step in bars (default: chunk-bars = non-overlapping). "
                             "NOT wiring this to chunk-bars was a real bug -- ContrastiveGraphDataset's "
                             "stride_bars=4 default was silently used regardless of --chunk-bars, so a "
                             "--chunk-bars 1 run would only extract every 4th possible window.")
    parser.add_argument("--batch-size",        type=int,   default=256)
    parser.add_argument("--epochs",            type=int,   default=10)
    parser.add_argument("--lr",                type=float, default=1e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1)
    parser.add_argument("--tau",               type=float, default=0.07)
    parser.add_argument("--loss",              choices=["infonce", "barlow"], default="infonce",
                        help="contrastive objective. 'barlow' (Barlow Twins, Zbontar et al. 2021) "
                             "needs no negatives -- collapse is prevented by the redundancy-reduction "
                             "term instead, so --tau/--hard-negatives/--hard-neg-drop-pitch-mean are "
                             "meaningless with it (see the guard below).")
    parser.add_argument("--barlow-lmbda",      type=float, default=0.005,
                        help="Barlow Twins off-diagonal (redundancy-reduction) weight. Ignored "
                             "unless --loss barlow.")
    parser.add_argument("--proj-hidden",       type=int,   default=256)
    parser.add_argument("--val-frac",          type=float, default=0.05)
    parser.add_argument("--num-workers",       type=int,   default=4)
    parser.add_argument("--seed",              type=int,   default=42)
    parser.add_argument("--max-songs-per-dataset", type=int, default=None,
                        help="cap songs loaded per dataset before windowing")
    parser.add_argument("--max-songs-override", type=str, default=None,
                        help="2026-10-27: per-dataset cap overriding --max-songs-per-dataset for "
                             "specific datasets, format 'name=N,name2=N2'. Use when one dataset in "
                             "the pool has far more songs available than the rest (e.g. pop909_"
                             "official_train has 809 vs. 22-53 for cmad/bachchorales/barbershop/urmp) "
                             "and a single global cap can't give it a different ceiling than the "
                             "others.")
    parser.add_argument("--pad-beats", type=float, default=0.0,
                        help="fixed beats of real, untransformed context on each side of "
                             "every window (padded-context trick). Ignored if --pad-bars "
                             "or --whole-piece is set.")
    parser.add_argument("--pad-bars", type=float, default=None,
                        help="bar-relative context on each side of every window (scaled by "
                             "each song's own bar length). Takes priority over --pad-beats.")
    parser.add_argument("--whole-piece", action="store_true",
                        help="whole-piece variant: encode each song once per view and slice "
                             "per-window embeddings out afterward, instead of a separate "
                             "padded graph per window (see WholePieceContrastiveDataset).")
    parser.add_argument("--note-loss-weight", type=float, default=0.0,
                        help="Stage B: weight for the note-level correspondence InfoNCE "
                             "(0 = off, pure window-level v19 recipe). Uses the exact "
                             "note-to-note map each transform implies; pairs from "
                             "count-changing transforms are skipped automatically.")
    parser.add_argument("--two-view", action="store_true",
                        help="classic-SimCLR positives: BOTH views are independent random "
                             "transforms of the window (neither is the raw original).")
    parser.add_argument("--register-jitter-semitones", type=int, default=0,
                        help="universal per-window register augmentation: a shared chromatic "
                             "semitone shift (+-N) applied to BOTH anchor and positive, on top "
                             "of whichever named transform ran -- trains register-invariance on "
                             "every pair, not just the ~1/19 that draw pa_tt. 0 (default) = off, "
                             "reproduces pre-jitter runs exactly. See dataset.py's "
                             "REGISTER_JITTER_MAX_SEMITONES_DEFAULT (4) for the recommended value.")
    parser.add_argument("--pool", choices=["mean", "attention"], default="mean",
                        help="how per-node backbone outputs get pooled into one window "
                             "embedding. 'attention' uses a learned gate (GlobalAttention, "
                             "single Linear(hidden,1)) instead of plain averaging -- HAS "
                             "trainable parameters, unlike mean, so its weights get saved into "
                             "both backbone_finetuned.ckpt and full_finetuned.ckpt below. Any "
                             "downstream eval script must load and apply the same gate (see "
                             "urpattern_eval.py's load_pool/pool_embedding) or it'll silently "
                             "fall back to mean pooling on a model trained with attention.")
    parser.add_argument("--no-proj-head", action="store_true",
                        help="train WITHOUT a projection head (Connor-style): InfoNCE runs "
                             "directly on the pooled backbone embedding, so all learning lands "
                             "in the backbone that downstream evals actually load. Only "
                             "meaningful with a nonzero --backbone-lr-scale.")
    parser.add_argument("--hard-negatives", action="store_true",
                        help="offline stat-based hard-negative batching: each training batch "
                             "groups windows that are nearest neighbors in note-stat space "
                             "(n_notes/pitch_mean/note_density/dur_mean), so in-batch "
                             "negatives look alike on surface stats but differ musically.")
    parser.add_argument("--hard-neg-drop-pitch-mean", action="store_true",
                        help="with --hard-negatives, exclude pitch_mean from the note-stat "
                             "grouping (n_notes/note_density/dur_mean only). pitch_mean "
                             "similarity is also the axis transposition/inversion/pitch-"
                             "alteration positives move a window along, so keeping it in the "
                             "hard-negative stats sets up a direct tug-of-war against those "
                             "positives' pull -- see dataset._window_stat_vector's docstring.")
    parser.add_argument("--exclude-transforms", nargs="+", default=[],
                        help="named transforms to remove from the random draw entirely (see "
                             "dataset.TRANSFORM_NAMES for the full list) -- e.g. to test whether "
                             "some of the 19 transforms are pulling their weight vs just adding "
                             "noise. Mutates dataset.TRANSFORMS/TRANSFORM_NAMES at the module "
                             "level before any dataset is constructed, so every _random_transform "
                             "call (both ContrastiveGraphDataset and WholePieceContrastiveDataset) "
                             "sees the reduced set with no other code changes needed.")
    parser.add_argument("--augment-intensity", choices=["normal", "hard"], default="normal",
                        help="2026-10-13: 'hard' escalates each transform's own intensity "
                             "parameter (not a blanket multiplier -- chosen per-transform after "
                             "checking what's actually safe to turn up): contour_scale's interval-"
                             "scale range (0.6,1.5)->(0.4,2.0), imeta_contour's swing (-3..3)->"
                             "(-5..5), imeta_rhythm's pitch-walk step/reach (-4..4)/14->(-6..6)/20, "
                             "elaboration's ornamented-gap fraction 1/3->1/2, contraction's dropped-"
                             "note fraction 1/4->1/3, rt_aug/rt_dim's scale factor 2.0/0.5->2.5/0.4, "
                             "pitch jitter's hit-fraction/amplitude 0.2,(+-1,+-2)->0.35,(+-1,+-2,+-3), "
                             "rhythm jitter's touched-note fraction 0.25->0.40 (NOT the shift amount "
                             "itself, which is deliberately capped at half the inter-onset-interval "
                             "to guarantee no overlap -- see rhythm_transform.ra). 'normal' "
                             "(default) reproduces every existing checkpoint's recipe exactly.")
    parser.add_argument("--pretrain-dir", type=Path, default=None,
                        help="directory holding a single *.ckpt + config.yaml to use as the "
                             "pretrained backbone, instead of the hardcoded tismir CKPT_DIR "
                             "above -- e.g. a freshly-extracted ~/runs/small-window/. None "
                             "(default) uses tismir, unchanged from every prior run.")
    parser.add_argument("--transform-weight-table", type=Path, default=None,
                        help="2026-11-13: path to a {transform_name: weight} JSON table (see "
                             "measure_transform_similarity.py) -- scales each window's "
                             "contribution to the InfoNCE loss in module.py's _contrastive_loss "
                             "by how close that transform's positive 'should' be, instead of "
                             "flat InfoNCE's one-size-fits-all target. None (default) = every "
                             "transform weighted 1.0, byte-for-byte the same as every prior run "
                             "(see dataset.TRANSFORM_CL_WEIGHT).")
    parser.add_argument("--edge-k-top-override", type=int, default=None,
                        help="overrides the loaded config's model.edge_pred.k_top to this "
                             "value and forces k_top_horizontal/k_top_vertical to null -- "
                             "for checkpoints (like small-window) whose own config uses "
                             "separate horizontal/vertical top-k budgets instead of one "
                             "unified k_top. None (default) leaves the config as-is.")
    parser.add_argument("--init-ckpt", type=Path, default=None,
                        help="warm-start both backbone AND projection head from a previous "
                             "run's full_finetuned.ckpt (see the save step below) -- instead "
                             "of the pretrained backbone + a freshly-initialized projection "
                             "head. Backbone still loads from the pretrained CKPT_PATH first, "
                             "then this overrides both parts if given.")
    parser.add_argument("--window-unit", choices=["bars", "notes", "time"], default="bars",
                        help="v26: 'notes' windows a song by NOTE COUNT (see --n-notes-choices) "
                             "instead of a fixed --chunk-bars span, drawing a fresh size per "
                             "window (varies ACROSS windows, never within one anchor/positive "
                             "pair). Motivated by real URPattern occurrences clustering around "
                             "3-6 notes regardless of --chunk-bars-style bar span. 'time': "
                             "windows by a continuous TIME span instead (see --time-min-beats/"
                             "--time-max-bars/--time-min-notes) -- a different axis from 'notes': "
                             "a fixed time span can hold very different note counts depending on "
                             "local rhythmic density. Both 'notes' and 'time' are mutually "
                             "exclusive with --pad-beats/--pad-bars/--whole-piece (see "
                             "extract_note_windows's/extract_time_windows's docstrings for why "
                             "padding isn't supported).")
    parser.add_argument("--n-notes-choices", type=str, default="2,3,4,5,6,7,8,9",
                        help="comma-separated note-count choices for --window-unit notes. "
                             "Widened from 3,4,5,6,7 (2026-10-13) after pulling the real full "
                             "note-count histogram: 2 notes alone is 8.0%% of real occurrences "
                             "(matches the floor gap fixed on --window-unit time), and 3..9 "
                             "covers 86.3%% of real occurrences vs 3..7's 81.0%%. This is a FLAT "
                             "draw, not frequency-weighted -- rarer large sizes get drawn more "
                             "often in training than they occur in real data. Ignored unless "
                             "--window-unit notes.")
    parser.add_argument("--n-notes-weighted", action="store_true",
                        help="draw --window-unit notes' size from the REAL URPattern note-count "
                             "frequency (2:8.0%%, 3:16.5%%, 4:25.4%%, 5:12.1%%, 6:20.4%%, 7:6.6%%, "
                             "8:3.3%%, 9:2.0%%) instead of uniform over --n-notes-choices. Follow-up "
                             "to the 2026-10-13 flat (2..9) widening, which over-represents rare "
                             "large sizes relative to how often they really occur. Only applies "
                             "when --n-notes-choices is left at its default (2,3,4,5,6,7,8,9) --"
                             " errors if you've also customized the choice list, since the "
                             "hardcoded weights wouldn't line up. Ignored unless --window-unit notes.")
    parser.add_argument("--note-pad-fraction", type=float, default=0.0,
                        help="NOTE-COUNT-based padding for --window-unit notes (2026-10-13) -- a "
                             "different mechanism from --pad-beats/--pad-bars (measure-grid-"
                             "specific, not supported for notes/time windows). For a window of "
                             "actual size n, pads floor(n * this) notes on EACH side from the same "
                             "note stream -- e.g. 0.5 on a 7-note window pads 3 notes each side. "
                             "0.0 (default) = no padding. Ignored unless --window-unit notes.")
    parser.add_argument("--note-pad-mode", choices=["real", "transform_crop"], default="real",
                        help="How --note-pad-fraction's padding is treated (2026-10-13). 'real' "
                             "(default): padding notes stay untransformed, same philosophy as "
                             "--pad-beats/--pad-bars -- only the core window gets the drawn "
                             "transform, pooling averages over core only (core_mask). "
                             "'transform_crop': the FULL padded region (core + pad) is transformed "
                             "as ONE unit, then re-cropped back to core-size by TIME BOUNDARY (not "
                             "note position) -- the padding is no longer real, it's the SAME "
                             "augmented passage the core came from. Works for every transform in "
                             "the pool, including count-changing ones (elaboration/contraction), "
                             "because every transform preserves the region's span exactly or by a "
                             "known rule (see dataset.py's _transform_time_bounds). Requires "
                             "--note-pad-fraction > 0 and --window-unit notes.")
    parser.add_argument("--pad-whole-piece", action="store_true",
                        help="2026-11-03, mentor direction: pad with up to the WHOLE rest of the "
                             "song (not a small bounded fraction/count) -- core_mask still marks "
                             "only the drawn window as core, so pooling/loss is unaffected; this "
                             "bakes whole-piece context INTO training, instead of only swapping it "
                             "in at eval time (which measurably HURT on BPS: Occ-F 0.300->0.265 on "
                             "tismir, 0.301->0.249 on v28 -- see bps_m2bert_investigation.txt and "
                             "job 31489497 -- most likely because eval-only whole-piece encoding is "
                             "out-of-distribution for a model trained on small isolated windows). "
                             "NOT literally unbounded, though -- dataset.py's PAD_WHOLE_PIECE_MAX_"
                             "EACH_SIDE (30 notes/side) caps it: a literal unbounded slice is "
                             "O(song length) per window (O(song length^2) per song overall), "
                             "confirmed to time out building windows for just 9 songs at real "
                             "training-dataset lengths. The cap itself doesn't scale smoothly with "
                             "node count either -- confirmed a real performance cliff in "
                             "pattern_to_data/build_candidates's edge-building on dense material "
                             "(cmad, cap=50 timed out; pop909, cap=100 took ~3.8s/window vs <15ms "
                             "at cap=50) -- 30 is validated fast on bachchorales/pop909/cmad, the "
                             "three most extreme training datasets, NOT root-caused further under "
                             "time pressure. Requires --window-unit notes and --note-pad-mode real "
                             "(the default) -- mutually exclusive with --note-pad-fraction.")
    parser.add_argument("--max-windows-per-song", type=int, default=None,
                        help="2026-11-03: cap how many windows a single song contributes (random "
                             "subsample, not just the first K, so coverage isn't biased toward the "
                             "song's opening). Without this, a long/dense song (cmad averages 3525 "
                             "notes, max 8282) contributes far more training examples than a short "
                             "one (essen averages 52) purely from being long, not from having "
                             "proportionally more distinct content worth training on -- matters most "
                             "with --pad-whole-piece (each window costs much more there) but applies "
                             "to any recipe. None (default) = no cap, unchanged from every prior run.")
    parser.add_argument("--time-min-beats", type=float, default=1.0,
                        help="lower bound (beats) for --window-unit time's per-window span draw. "
                             "Ignored unless --window-unit time.")
    parser.add_argument("--time-max-bars", type=float, default=3.0,
                        help="upper bound (in BARS, scaled by each song's own bar length) for "
                             "--window-unit time's per-window span draw. Widened from 2.0 "
                             "(2026-10-13) after checking real URPattern occurrences: 5.9%% span "
                             "more than 2 bars. Ignored unless --window-unit time.")
    parser.add_argument("--time-min-notes", type=int, default=2,
                        help="note-count floor for --window-unit time -- if a drawn time span "
                             "contains fewer notes than this, the window is extended past the "
                             "span until the floor is met. Lowered from 3 (2026-10-13) after "
                             "checking real URPattern occurrences: 8.0%% have fewer than 3 notes. "
                             "Ignored unless --window-unit time.")
    parser.add_argument("--time-max-rest-fraction", type=float, default=0.5,
                        help="CONFIRMED BUG FIX (2026-10-13): the min-notes floor extension used "
                             "to have no cap, so a sparse passage (long rests) could stretch a "
                             "window to 262+ beats chasing the next real note -- measured "
                             "directly on the actual v28 training data. This rejects (not "
                             "truncates) any window, including floor-extended ones, whose final "
                             "span is more than this fraction silence -- same philosophy as "
                             "--window-unit bars' existing rest-fraction filter. Ignored unless "
                             "--window-unit time.")
    parser.add_argument("--time-weighted", action="store_true",
                        help="2026-10-19: draw --window-unit time's span from the REAL URPattern "
                             "occurrence-span histogram (dataset.TIME_BIN_EDGES/TIME_BIN_WEIGHTS) "
                             "instead of flat uniform. 80.1%% of real occurrences fall in [1,6) "
                             "beats; a flat draw over the full ~1-12 beat range spends far more "
                             "probability on 6+ beat spans than real motifs warrant. Also widens "
                             "the effective ceiling out to 32 beats (vs --time-max-bars' ~12-beat "
                             "default) since frequency-weighting keeps that long tail appropriately "
                             "rare instead of over-representing it. Ignored unless --window-unit time.")
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="resume training from a PyTorch Lightning checkpoint saved by "
                             "ModelCheckpoint below (full trainer state: epoch, optimizer, "
                             "scheduler -- not just weights, unlike --init-ckpt). Use after an "
                             "interrupted run (laptop sleep/crash/Ctrl-C) instead of restarting "
                             "from epoch 0 -- pick the newest file under <out-dir>/checkpoints/.")
    parser.add_argument("--save-every-n-epochs", type=int, default=0,
                        help="ALSO save a checkpoint every N epochs, unconditionally (not "
                             "ranked by val/loss) -- lets you evaluate several epochs' actual "
                             "downstream Occ-F/Gap directly to find where those peak, "
                             "independent of what val/loss (an InfoNCE proxy) thinks is best. "
                             "The existing save_top_k=3-by-val/loss checkpoints CANNOT answer "
                             "this: that criterion keeps whichever epochs have the lowest "
                             "training-objective loss, almost always the LATEST epochs, "
                             "regardless of whether some earlier epoch already had better "
                             "Occ-F before overfitting set in -- exactly the question this is "
                             "for. 0 (default) = off, matches every prior run's behavior. "
                             "Written to <out-dir>/checkpoints_periodic/ (a separate directory "
                             "from the val/loss-ranked ones) to avoid the exact same-directory "
                             "mixing/collision mess a multi-attempt run can leave behind.")
    parser.add_argument("--num-threads", type=int, default=4,
                        help="torch.set_num_threads() -- these graphs are TINY (a handful to a "
                             "few dozen nodes per window), and PyTorch's CPU default (one thread "
                             "per core) causes catastrophic thread-synchronization overhead for "
                             "workloads this small: measured 15.9s for one backbone forward pass "
                             "at the default on a 64-core machine, vs 0.006s at 1 thread -- a "
                             "2650x difference for identical work. This is what caused the "
                             "multi-hour 'stuck with zero progress' stalls (reproduced on both a "
                             "64-core Linux node and a many-core Windows laptop). Do not remove "
                             "or raise this without re-benchmarking on your own machine first.")
    parser.add_argument("--datasets", type=str, default=None,
                        help="override the default 9-dataset DATASETS list with a comma-separated "
                             "subset, or a preset name: 'relevant' (bachchorales, barbershop, "
                             "melodyhub, pop909_official_train, urmp -- drops cmad/cocopops/essen/"
                             "bimmuda, judged least stylistically close to URPattern's classical/"
                             "art-music repertoire), or 'polyphonic' (bachchorales, barbershop, cmad, "
                             "pop909_official_train, urmp -- the datasets confirmed genuinely "
                             "multi-voice in their raw form, for use with --keep-all-voices; see "
                             "POLYPHONIC_DATASETS). Default (unset) = the full DATASETS list.")
    parser.add_argument("--keep-all-voices", action="store_true",
                        help="2026-10-25 mentor direction: stop reducing every window to a single "
                             "melody-extracted voice -- keep every real (non-drum) note and its "
                             "voice/part tag instead. Only changes anything on datasets that are "
                             "actually polyphonic in their raw form (see POLYPHONIC_DATASETS / "
                             "--datasets polyphonic); a no-op on single-part datasets. Voice tags "
                             "flow through to the graph's `part`/`same_part` features for the window's "
                             "CORE content; padding stays untagged (part=0), and the positive view's "
                             "tags fall back to untagged too whenever its transform doesn't preserve a "
                             "known 1:1 note correspondence (elaboration/contraction change note "
                             "count; imeta_rhythm deliberately resamples pitch independent of position) "
                             "-- see ContrastiveGraphDataset.__getitem__'s pos_parts logic.")
    parser.add_argument("--diatonic-only", action="store_true",
                        help="2026-10-26 mentor direction: restrict every pitch-altering transform "
                             "to stay in the window's detected key. sp_pt/ci (chromatic transposition/"
                             "inversion) are swapped for pa_tt/di (diatonic transposition/inversion, "
                             "revived from before v27 removed them) -- these forcibly quantize every "
                             "note to its nearest scale degree, so they're gated by the same off-scale-"
                             "fraction check the original implementation used (DI_PA_TT_MAX_OFFSCALE_"
                             "FRAC=0.15): on a window too chromatic for an honest diatonic transposition, "
                             "they return None and a different transform is tried instead, same as any "
                             "other failing transform. elaboration/contour_scale/imeta_contour/"
                             "imeta_rhythm and the pitch jitter layer only ever touch new or already-"
                             "altered pitch content, so their results are snapped to the nearest scale "
                             "tone directly, with no off-scale gating. Windows with no detected key "
                             "signature are dropped entirely at extraction time (confirmed by direct "
                             "histogram check: key_signature is tagged on 99-100%% of measures for "
                             "bachchorales/barbershop/pop909_official_train/urmp, ~81%% for cmad, so "
                             "this costs negligible real data). NOTE: di/pa_tt were removed in v27 "
                             "specifically because they made the contrastive task too easy (near-"
                             "ceiling invariance, ~0.88-0.97) -- reviving them here is a deliberate "
                             "trade for musical validity on polyphonic data, not a reversal of that "
                             "finding; worth flagging to the mentor independently of this experiment.")
    args = parser.parse_args()
    torch.set_num_threads(args.num_threads)
    args.n_notes_choices = tuple(int(x) for x in args.n_notes_choices.split(","))
    args.n_notes_weights = None
    if args.n_notes_weighted:
        # Real URPattern note-count frequency, same order as the default
        # n_notes_choices (2,3,4,5,6,7,8,9) -- pulled from the full histogram,
        # not just a summary stat (see --n-notes-choices's own help text).
        default_choices = (2, 3, 4, 5, 6, 7, 8, 9)
        if args.n_notes_choices != default_choices:
            parser.error("--n-notes-weighted only has hardcoded weights for the default "
                         f"--n-notes-choices {default_choices} -- you passed {args.n_notes_choices}, "
                         "which wouldn't line up. Drop the weighted flag or use the default choices.")
        args.n_notes_weights = (8.0, 16.5, 25.4, 12.1, 20.4, 6.6, 3.3, 2.0)
    args.time_bin_edges = dataset_module.TIME_BIN_EDGES if args.time_weighted else None
    args.time_bin_weights = dataset_module.TIME_BIN_WEIGHTS if args.time_weighted else None
    if args.time_weighted and args.window_unit != "time":
        parser.error("--time-weighted requires --window-unit time")
    if args.note_pad_mode == "transform_crop":
        if args.window_unit not in ("notes", "time"):
            parser.error("--note-pad-mode transform_crop requires --window-unit notes or time")
        if args.note_pad_fraction <= 0:
            parser.error("--note-pad-mode transform_crop requires --note-pad-fraction > 0 "
                         "(there's no padding to transform otherwise)")
    if args.datasets == "relevant":
        args.datasets = RELEVANT_DATASETS
    elif args.datasets == "polyphonic":
        args.datasets = POLYPHONIC_DATASETS
    elif args.datasets:
        args.datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        args.datasets = DATASETS
    if args.max_songs_override:
        args.max_songs_override = {
            kv.split("=")[0].strip(): int(kv.split("=")[1])
            for kv in args.max_songs_override.split(",") if kv.strip()
        }
    else:
        args.max_songs_override = None
    if args.window_unit in ("notes", "time"):
        if args.whole_piece:
            parser.error(f"--window-unit {args.window_unit} is not supported with --whole-piece "
                          "(WholePieceContrastiveDataset doesn't use extract_windows/"
                          "extract_note_windows/extract_time_windows at all)")
        if args.pad_beats or args.pad_bars:
            parser.error(f"--window-unit {args.window_unit} does not support --pad-beats/--pad-bars "
                          "(see extract_note_windows's/extract_time_windows's docstrings)")
    if args.exclude_transforms:
        unknown = [n for n in args.exclude_transforms if n not in dataset_module.TRANSFORMS]
        if unknown:
            parser.error(f"--exclude-transforms: unknown transform name(s) {unknown}, "
                         f"must be from {dataset_module.TRANSFORM_NAMES}")
        for n in args.exclude_transforms:
            dataset_module.TRANSFORMS.pop(n, None)
            dataset_module.KEY_SIG_TRANSFORMS.discard(n)
        dataset_module.TRANSFORM_NAMES = list(dataset_module.TRANSFORMS.keys())
        print(f"[transforms] excluded {args.exclude_transforms} -> "
              f"{len(dataset_module.TRANSFORM_NAMES)} remaining: {dataset_module.TRANSFORM_NAMES}")
    if args.transform_weight_table is not None:
        if args.whole_piece:
            parser.error("--transform-weight-table doesn't apply to --whole-piece -- "
                         "WholePieceContrastiveDataset never sets cl_weight (no per-pair "
                         "transform draw at that granularity), so this would silently be a "
                         "no-op instead of erroring later. Drop one.")
        dataset_module.load_transform_weights(args.transform_weight_table)
    if args.stride_bars is None:
        args.stride_bars = args.chunk_bars
    if args.whole_piece and (args.pad_bars is not None or args.pad_beats > 0):
        parser.error("--whole-piece is mutually exclusive with --pad-beats/--pad-bars")
    if args.whole_piece and (args.two_view or args.hard_negatives or args.register_jitter_semitones > 0):
        parser.error("--whole-piece is mutually exclusive with --two-view/--hard-negatives/"
                      "--register-jitter-semitones (WholePieceContrastiveDataset doesn't support it yet)")
    if args.whole_piece and args.augment_intensity == "hard":
        parser.error("--whole-piece doesn't thread --augment-intensity through to its "
                      "_random_transform call -- would silently stay 'normal' instead of erroring "
                      "later, so this fails loudly now instead. Add real support if a future run "
                      "needs it.")
    if args.whole_piece and args.keep_all_voices:
        parser.error("--whole-piece doesn't thread --keep-all-voices through to its own "
                      "_load/_to_data path (WholePieceContrastiveDataset discards part "
                      "unconditionally) -- would silently stay melody-extracted instead of erroring "
                      "later, so this fails loudly now instead. Add real support if a future run "
                      "needs it.")
    if args.whole_piece and args.diatonic_only:
        parser.error("--whole-piece's _load/_random_transform calls don't thread diatonic_only "
                      "through at all (WholePieceContrastiveDataset predates this flag) -- would "
                      "silently stay chromatic instead of erroring later, so this fails loudly now "
                      "instead. Add real support if a future run needs it.")
    if args.hard_neg_drop_pitch_mean and not args.hard_negatives:
        parser.error("--hard-neg-drop-pitch-mean requires --hard-negatives")
    if args.whole_piece and args.max_songs_override:
        parser.error("--whole-piece uses WholePieceContrastiveDataset, which doesn't accept "
                      "max_songs_per_dataset_override -- would silently fall back to the plain "
                      "--max-songs-per-dataset cap for every dataset instead of erroring later, "
                      "so this fails loudly now instead.")
    if args.whole_piece and args.pad_whole_piece:
        parser.error("--whole-piece and --pad-whole-piece are two DIFFERENT mechanisms despite the "
                      "similar name -- --whole-piece switches to WholePieceContrastiveDataset "
                      "entirely (bars-based windows, no hard-negatives/note-unit-windows/keep-all-"
                      "voices/diatonic-only); --pad-whole-piece keeps the normal per-window dataset "
                      "but pads each window with the rest of the song. Pick one.")
    if args.whole_piece and args.loss == "barlow":
        parser.error("--whole-piece is InfoNCE-only for now -- GraphSimCLRWholePiece._step "
                      "hardcodes info_nce and doesn't check --loss, so barlow would silently "
                      "not apply")
    if args.loss == "barlow" and args.hard_negatives:
        parser.error("--hard-negatives is InfoNCE-specific (there are no negatives to make "
                      "'hard' under Barlow Twins) -- drop it for --loss barlow runs")

    pl.seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # ── dataset ───────────────────────────────────────────────────────────────
    print("Loading windows from all datasets (this takes a few minutes)…")
    jsonl_paths = [resolve_jsonl(ds) for ds in args.datasets]
    if args.whole_piece:
        full_ds = WholePieceContrastiveDataset(
            jsonl_paths,
            chunk_bars=args.chunk_bars,
            stride_bars=args.stride_bars,
            max_songs_per_dataset=args.max_songs_per_dataset,
            seed=args.seed,
        )
        collate_fn = whole_piece_collate
    else:
        full_ds = ContrastiveGraphDataset(
            jsonl_paths,
            chunk_bars=args.chunk_bars,
            stride_bars=args.stride_bars,
            max_songs_per_dataset=args.max_songs_per_dataset,
            seed=args.seed,
            pad_beats=args.pad_beats,
            pad_bars=args.pad_bars,
            two_view=args.two_view,
            register_jitter_max_semitones=args.register_jitter_semitones,
            window_unit=args.window_unit,
            n_notes_choices=args.n_notes_choices,
            n_notes_weights=args.n_notes_weights,
            note_pad_fraction=args.note_pad_fraction,
            note_pad_mode=args.note_pad_mode,
            time_min_beats=args.time_min_beats,
            time_max_bars=args.time_max_bars,
            time_min_notes=args.time_min_notes,
            time_max_rest_fraction=args.time_max_rest_fraction,
            time_bin_edges=args.time_bin_edges,
            time_bin_weights=args.time_bin_weights,
            augment_intensity=args.augment_intensity,
            keep_all_voices=args.keep_all_voices,
            diatonic_only=args.diatonic_only,
            max_songs_per_dataset_override=args.max_songs_override,
            pad_whole_piece=args.pad_whole_piece,
            max_windows_per_song=args.max_windows_per_song,
        )
        collate_fn = contrastive_collate

    n_val   = max(1, int(len(full_ds) * args.val_frac))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"Train: {n_train}  Val: {n_val}")

    loader_kw = dict(
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
    )
    if args.hard_negatives:
        batch_sampler = HardNegativeBatchSampler(
            full_ds, batch_size=args.batch_size,
            subset_indices=train_ds.indices, seed=args.seed,
            drop_pitch_mean=args.hard_neg_drop_pitch_mean,
        )
        train_loader = DataLoader(train_ds, batch_sampler=batch_sampler, **loader_kw)
    else:
        # drop_last=True: BatchNorm (in the projection head, or GlobalAttention's
        # gate) requires >1 sample per channel in train mode -- a leftover batch
        # of exactly 1 (whenever len(train_ds) % batch_size == 1) crashes with
        # "Expected more than 1 value per channel when training" otherwise.
        # HardNegativeBatchSampler already guards this itself (only yields
        # batches with len>=2), so this only matters for the plain-shuffle path.
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                                  drop_last=True, **loader_kw)
    # val_loader does NOT need drop_last: Lightning puts the model in eval()
    # mode for validation, where BatchNorm uses running stats instead of
    # per-batch statistics, so a batch of size 1 is fine there -- dropping the
    # last batch here would risk losing the ENTIRE val set on a small dataset
    # (e.g. this project's smoke tests, where n_val can be well under batch_size).
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    # ── model ─────────────────────────────────────────────────────────────────
    backbone = load_backbone(pretrain_dir=args.pretrain_dir, edge_k_top_override=args.edge_k_top_override)
    model_cls = GraphSimCLRWholePiece if args.whole_piece else GraphSimCLR
    if args.no_proj_head and args.backbone_lr_scale == 0.0:
        parser.error("--no-proj-head with --backbone-lr-scale 0.0 leaves nothing to train")
    model = model_cls(
        backbone=backbone,
        tau=args.tau,
        lr=args.lr,
        backbone_lr_scale=args.backbone_lr_scale,
        proj_hidden=args.proj_hidden,
        use_proj_head=not args.no_proj_head,
        pool=args.pool,
        loss=args.loss,
        barlow_lmbda=args.barlow_lmbda,
        note_loss_weight=args.note_loss_weight,
    )
    if args.init_ckpt is not None:
        init = torch.load(args.init_ckpt, map_location="cpu")
        missing_b, unexpected_b = model.backbone.load_state_dict(init["backbone"], strict=False)
        missing_p, unexpected_p = model.proj.load_state_dict(init["proj"], strict=False)
        print(f"[init-ckpt] {args.init_ckpt}")
        print(f"  backbone: missing={len(missing_b)} unexpected={len(unexpected_b)}")
        print(f"  proj:     missing={len(missing_p)} unexpected={len(unexpected_p)}")
        if model.pool is not None:
            if "pool" in init:
                missing_pl, unexpected_pl = model.pool.load_state_dict(init["pool"], strict=False)
                print(f"  pool:     missing={len(missing_pl)} unexpected={len(unexpected_pl)}")
            else:
                print("  pool:     --pool attention requested but --init-ckpt has no 'pool' key "
                      "(warm-starting from a mean-pooled run) -- gate stays freshly initialized.")

    # ── trainer ───────────────────────────────────────────────────────────────
    callbacks = [
        ModelCheckpoint(
            dirpath=args.out_dir / "checkpoints",
            # auto_insert_metric_name=False + the LITERAL logged metric name
            # "val/loss" (slash included) as the placeholder -- Lightning
            # matches filename placeholders against exact logged metric
            # keys, so a renamed "val_loss" placeholder silently fails to
            # match "val/loss" and falls back to displaying 0.0000 with
            # auto_insert_metric_name's OWN "key=value" text doubled on top
            # of whatever literal text is already there. Confirmed via a
            # standalone repro (2026-08-31): this exact combination is the
            # only one that renders both a correct value AND no duplicated
            # text -- verified real decreasing values (2.7894->2.7614)
            # across epochs, vs. every prior run's checkpoints all silently
            # showing "val_loss0.0000" (cosmetic only -- the actual
            # save_top_k ranking uses the real internal metric value
            # regardless, confirmed via best_model_score in the same repro).
            filename="epoch{epoch:02d}-val_loss{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    if args.save_every_n_epochs > 0:
        # save_top_k=-1 with no `monitor`: keep EVERY matching checkpoint,
        # unranked -- deliberately NOT the same monitored callback above,
        # since val/loss ranking is exactly what would exclude an early
        # epoch that peaked on Occ-F/Gap before overfitting on the training
        # objective. Own subdirectory so this never collides/interleaves
        # with the val/loss-ranked files (see the mixed-directory mess a
        # multi-attempt run left behind in v26's checkpoints/).
        callbacks.append(ModelCheckpoint(
            dirpath=args.out_dir / "checkpoints_periodic",
            filename="periodic-epoch{epoch:02d}",
            every_n_epochs=args.save_every_n_epochs,
            save_top_k=-1,
            auto_insert_metric_name=False,
        ))
    if hasattr(full_ds, "set_epoch"):
        # without this, ContrastiveGraphDataset.__getitem__'s per-window
        # transform draw + register jitter are a fixed function of window
        # index alone -- every window gets the exact same pairing every
        # epoch, for the whole run, never resampled. See dataset.py.
        callbacks.append(_SetEpochCallback(full_ds))
    logger = TensorBoardLogger(save_dir=str(args.out_dir), name="tb_logs")

    trainer = pl.Trainer(
        max_epochs=args.epochs,
        accelerator="gpu" if torch.cuda.is_available() else "cpu",
        devices=1,
        callbacks=callbacks,
        logger=logger,
        log_every_n_steps=10,
    )

    trainer.fit(model, train_loader, val_loader, ckpt_path=args.resume_from)

    # save final backbone checkpoint for downstream use. {"state_dict": ...} shape is
    # unchanged from every prior run so old eval-script calls keep working; pool_state_dict
    # is new and only present when --pool attention was used (None otherwise) -- callers
    # that don't know about it (existing urpattern_eval.py/analyze_transforms.py calls
    # that don't pass a pool ckpt) are unaffected and keep mean-pooling as before, they
    # just won't be using the trained gate. See --pool's help text above.
    backbone_out = args.out_dir / "backbone_finetuned.ckpt"
    ckpt_out = {"state_dict": model.backbone.state_dict()}
    if model.pool is not None:
        ckpt_out["pool_state_dict"] = model.pool.state_dict()
    torch.save(ckpt_out, backbone_out)
    print(f"\n[done] fine-tuned backbone → {backbone_out}")
    print(f"Re-run analyze_transforms.py with --ckpt {backbone_out} to compare embeddings.")
    if model.pool is not None:
        print(f"  (includes pool_state_dict -- downstream eval must load it via "
              f"load_pool()/pool_embedding() to actually use attention pooling, "
              f"not just mean-pool the same backbone.)")

    # also save backbone + projection head (+ pool, if attention) together, for
    # warm-starting a later run via --init-ckpt (these are otherwise always freshly
    # initialized and never persisted anywhere else).
    full_out = args.out_dir / "full_finetuned.ckpt"
    full_ckpt_out = {"backbone": model.backbone.state_dict(), "proj": model.proj.state_dict()}
    if model.pool is not None:
        full_ckpt_out["pool"] = model.pool.state_dict()
    torch.save(full_ckpt_out, full_out)
    print(f"[done] backbone + projection head → {full_out}")
    print(f"Use --init-ckpt {full_out} to warm-start a later run from this one.")

    # Actual per-transform sampling counts over the whole run -- tracked in
    # full_ds.transform_counts (see _random_transform's docstring) but never
    # printed anywhere before this, so there was no way to verify any
    # transform actually got a fair share of training exposure rather than
    # being crowded out despite the deficit-priority sampling meant to
    # prevent that. Only meaningful for the whole_piece=False path (full_ds
    # is a WholePieceDataset otherwise, which doesn't sample per-pair).
    if not args.whole_piece:
        total = sum(full_ds.transform_counts.values())
        print(f"\n[transform exposure] {total} total (anchor, positive) draws across the run:")
        for name, count in full_ds.transform_counts.most_common():
            print(f"  {name:16s} {count:8d}  ({100*count/total:.1f}%)")


if __name__ == "__main__":
    main()
