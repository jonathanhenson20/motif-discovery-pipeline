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

import argparse
import sys
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split

RAMODEL = Path("/home/jhenson3/RAModel")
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
CKPT_DIR  = Path("/scratch/jhenson3/runs/4bar-2beat-rhythm-pitch-top20")
CKPT_PATH = CKPT_DIR / "epoch37-step357826-val_loss3.4517.ckpt"
CFG_PATH  = CKPT_DIR / "config.yaml"
JSONL_DIR = Path("/scratch/jhenson3/datasets/processed_jsonl_files")
DATASETS  = [
    "bachchorales", "barbershop", "bimmuda", "cmad", "cocopops",
    "essen", "melodyhub", "pop909_official_train", "urmp",
]


def resolve_jsonl(ds: str) -> Path:
    for suffix in ("_processed.jsonl", ".jsonl"):
        p = JSONL_DIR / f"{ds}{suffix}"
        if p.exists():
            return p
    return JSONL_DIR / f"{ds}_processed.jsonl"


def load_backbone():
    from omegaconf import OmegaConf
    from hydra.utils import instantiate
    cfg   = OmegaConf.load(CFG_PATH)
    model = instantiate(cfg.model)
    ckpt  = torch.load(CKPT_PATH, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[backbone] missing={len(missing)} unexpected={len(unexpected)}")
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir",           type=Path,  default=Path.home() / "contrastive/runs")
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
    parser.add_argument("--init-ckpt", type=Path, default=None,
                        help="warm-start both backbone AND projection head from a previous "
                             "run's full_finetuned.ckpt (see the save step below) -- instead "
                             "of the pretrained backbone + a freshly-initialized projection "
                             "head. Backbone still loads from the pretrained CKPT_PATH first, "
                             "then this overrides both parts if given.")
    parser.add_argument("--window-unit", choices=["bars", "notes"], default="bars",
                        help="v26: 'notes' windows a song by NOTE COUNT (see --n-notes-choices) "
                             "instead of a fixed --chunk-bars span, drawing a fresh size per "
                             "window (varies ACROSS windows, never within one anchor/positive "
                             "pair). Motivated by real URPattern occurrences clustering around "
                             "3-6 notes regardless of --chunk-bars-style bar span. Mutually "
                             "exclusive with --pad-beats/--pad-bars/--whole-piece (see "
                             "extract_note_windows's docstring for why padding isn't supported).")
    parser.add_argument("--n-notes-choices", type=str, default="3,4,5,6,7",
                        help="comma-separated note-count choices for --window-unit notes "
                             "(default: 3,4,5,6,7, matching the real URPattern occurrence-length "
                             "distribution's dense region). Ignored unless --window-unit notes.")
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
    args = parser.parse_args()
    torch.set_num_threads(args.num_threads)
    args.n_notes_choices = tuple(int(x) for x in args.n_notes_choices.split(","))
    if args.window_unit == "notes":
        if args.whole_piece:
            parser.error("--window-unit notes is not supported with --whole-piece "
                          "(WholePieceContrastiveDataset doesn't use extract_windows/"
                          "extract_note_windows at all)")
        if args.pad_beats or args.pad_bars:
            parser.error("--window-unit notes does not support --pad-beats/--pad-bars "
                          "(see extract_note_windows's docstring)")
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
    if args.stride_bars is None:
        args.stride_bars = args.chunk_bars
    if args.whole_piece and (args.pad_bars is not None or args.pad_beats > 0):
        parser.error("--whole-piece is mutually exclusive with --pad-beats/--pad-bars")
    if args.whole_piece and (args.two_view or args.hard_negatives or args.register_jitter_semitones > 0):
        parser.error("--whole-piece is mutually exclusive with --two-view/--hard-negatives/"
                      "--register-jitter-semitones (WholePieceContrastiveDataset doesn't support it yet)")
    if args.hard_neg_drop_pitch_mean and not args.hard_negatives:
        parser.error("--hard-neg-drop-pitch-mean requires --hard-negatives")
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
    jsonl_paths = [resolve_jsonl(ds) for ds in DATASETS]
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
    backbone = load_backbone()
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
