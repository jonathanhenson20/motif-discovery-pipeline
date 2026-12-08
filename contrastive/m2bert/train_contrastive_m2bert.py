#!/usr/bin/env python3
"""
train_contrastive_m2bert.py

Applies the SAME contrastive recipe already used for PatternGraph (v24-v27)
to M2BERT (Wang & Su, ISMIR 2025), a CP-tokenized ModernBERT transformer --
frozen baseline scored Occ=0.108 in baseline_m2bert.py. Tests whether
contrastive fine-tuning helps a completely different architecture, or
whether the "doesn't help fixed-window clustering" finding from v24-v27 is
specific to PatternGraph.

Usage:
    python train_contrastive_m2bert.py --epochs 25 --batch-size 32
"""
from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import os
import sys
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader, random_split

# ---- patched for local use (see README.md at the bundle root, once bundled) ----
TRAIN_ROOT = os.environ.get("TRAIN_ROOT") or str(Path(__file__).resolve().parent)
RAMODEL = os.environ.get("RAMODEL_DIR") or _P.RAMODEL_DIR
M2BERT_DIR = os.environ.get("M2BERT_DIR") or _os.path.join(_P.BASELINES_DIR, "M2BERT-main")
RHYTHM_CODE   = os.environ.get("RHYTHM_CODE_DIR") or _P.RHYTHM_CODE
PITCH_CODE    = os.environ.get("PITCH_CODE_DIR") or _P.PITCH_CODE
COMBINED_CODE = os.environ.get("COMBINED_CODE_DIR") or _P.COMBINED_CODE
for p in [str(TRAIN_ROOT), RAMODEL, M2BERT_DIR, RHYTHM_CODE, PITCH_CODE, COMBINED_CODE]:
    if p not in sys.path:
        sys.path.insert(0, p)
# --------------------------------------------------------------------

import m2bert_dataset as MD
from m2bert_module import M2BERTSimCLR

CKPT_PATH = os.environ.get("M2BERT_CKPT") or _os.path.join(_P.BASELINES_DIR, "m2bert_ckpt/model_best.ckpt")
JSONL_DIR = os.environ.get("M2BERT_JSONL_DIR") or _os.path.join(_P.DATA_ROOT, "processed_jsonl_files")
DATASETS  = ["bachchorales", "barbershop", "bimmuda", "cmad", "cocopops",
             "essen", "melodyhub", "pop909_official_train", "urmp"]
# see train_contrastive.py's identical constant/comment -- the subset that's
# genuinely polyphonic in its raw (pre-melody-extraction) form.
POLYPHONIC_DATASETS = ["bachchorales", "barbershop", "cmad", "pop909_official_train", "urmp"]


def resolve_jsonl(ds: str) -> Path:
    for suffix in ("_processed.jsonl", ".jsonl"):
        p = Path(JSONL_DIR) / f"{ds}{suffix}"
        if p.exists():
            return p
    return Path(JSONL_DIR) / f"{ds}_processed.jsonl"


def load_backbone(e2w, w2e):
    from M2BERT.model import MidiModernBERT
    from transformers import AutoConfig
    # 2026-11-13: TRAIN_ROOT/modernbert_config was a Windows-laptop-bundle-
    # specific workaround (HF's hub-cache format stores config files as
    # symlinks, which Windows tar can't recreate) for a directory that does
    # not exist on the cluster -- confirmed train_contrastive_m2bert_timewin/
    # allvoices (jobs 31542535/31542536) both crashed immediately on this.
    # baseline_m2bert.py and train_contrastive_moemb.py's load_backbone()
    # already fetch this same identifier directly and work fine on the
    # cluster -- switched to match (see train_contrastive_moemb.py's own
    # comment on this exact discrepancy).
    c = AutoConfig.from_pretrained("answerdotai/ModernBERT-base")
    c.vocab_size = 10
    c.max_position_embeddings = 1024
    c.num_hidden_layers = 12
    c.attention_dropout = 0.1
    c.mlp_dropout = 0.1
    c.pad_token_id = -1
    # 2026-11-17: disable ModernBERT's auto torch.compile -- the only usable
    # preempt GPU is a P100 (CC 6.0), and Triton needs CC>=7.0, so
    # cl_m2b_av (job 31545391) crashed in its first sanity-check step.
    # Eager mode gives identical results, just without the compile speedup.
    c.reference_compile = False
    m = MidiModernBERT(bertConfig=c, e2w=e2w, w2e=w2e)
    ckpt = torch.load(CKPT_PATH, map_location="cpu")
    missing, unexpected = m.load_state_dict(ckpt["state_dict"], strict=False)
    print(f"[backbone] missing={len(missing)} unexpected={len(unexpected)}")
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(_P.CL_HOME) / "runs_m2bert")
    parser.add_argument("--chunk-bars", type=int, default=1)
    parser.add_argument("--window-unit", choices=["bars", "notes", "time"], default="bars")
    parser.add_argument("--n-notes-choices", type=str, default="3,4,5,6,7")
    parser.add_argument("--time-min-beats", type=float, default=1.0,
                        help="Ignored unless --window-unit time.")
    parser.add_argument("--time-max-bars", type=float, default=3.0,
                        help="Ignored unless --window-unit time.")
    parser.add_argument("--time-min-notes", type=int, default=2,
                        help="Ignored unless --window-unit time.")
    parser.add_argument("--time-max-rest-fraction", type=float, default=0.5,
                        help="Ignored unless --window-unit time.")
    parser.add_argument("--datasets", type=str, default=None,
                        help="'polyphonic' for POLYPHONIC_DATASETS, or a comma-separated list. "
                             "Default (unset) = the full DATASETS list.")
    parser.add_argument("--keep-all-voices", action="store_true",
                        help="see dataset.py's extract_windows/extract_note_windows/"
                             "extract_time_windows keep_all_voices param -- a no-op on "
                             "single-part datasets, meaningful only on POLYPHONIC_DATASETS.")
    parser.add_argument("--diatonic-only", action="store_true",
                        help="restrict sp_pt/ci/elaboration/contraction/contour_scale/"
                             "imeta_contour to their diatonic variant (see dataset.py's "
                             "TRANSFORMS diatonic_only branches).")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr-scale", type=float, default=0.1)
    parser.add_argument("--tau", type=float, default=0.07)
    parser.add_argument("--proj-hidden", type=int, default=256)
    parser.add_argument("--val-frac", type=float, default=0.05)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="0 recommended -- Windows spawn-based multiprocessing with a custom "
                             "Dataset this size caused multi-hour hangs in the PatternGraph pipeline.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-songs-per-dataset", type=int, default=None)
    parser.add_argument("--save-every-n-epochs", type=int, default=0,
                        help="ALSO save a checkpoint every N epochs, unconditionally (not "
                             "ranked by val/loss) -- see train_contrastive.py's identical flag "
                             "for the full rationale (val/loss-ranked checkpoints keep the "
                             "LATEST/lowest-loss epochs, which can't answer whether an earlier "
                             "epoch already had better downstream Occ-F before overfitting).")
    parser.add_argument("--num-threads", type=int, default=4,
                        help="torch.set_num_threads() -- these are tiny CP token sequences (a "
                             "handful to a few dozen tokens each); PyTorch's CPU default (one "
                             "thread per core) causes catastrophic thread-synchronization overhead "
                             "for workloads this small (measured 2650x slowdown for the PatternGraph "
                             "pipeline at the default vs 1 thread on a 64-core machine). Do not "
                             "remove or raise this without re-benchmarking on your own machine.")
    parser.add_argument("--resume-from", type=Path, default=None,
                        help="resume from a PyTorch Lightning checkpoint (full trainer state).")
    args = parser.parse_args()
    torch.set_num_threads(args.num_threads)
    args.n_notes_choices = tuple(int(x) for x in args.n_notes_choices.split(","))
    if args.datasets == "polyphonic":
        args.datasets = POLYPHONIC_DATASETS
    elif args.datasets:
        args.datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    else:
        args.datasets = DATASETS

    pl.seed_everything(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading windows from all datasets (this takes a few minutes)…")
    jsonl_paths = [resolve_jsonl(ds) for ds in args.datasets]
    full_ds = MD.ContrastiveCPDataset(
        jsonl_paths,
        chunk_bars=args.chunk_bars,
        max_songs_per_dataset=args.max_songs_per_dataset,
        seed=args.seed,
        window_unit=args.window_unit,
        n_notes_choices=args.n_notes_choices,
        time_min_beats=args.time_min_beats,
        time_max_bars=args.time_max_bars,
        time_min_notes=args.time_min_notes,
        time_max_rest_fraction=args.time_max_rest_fraction,
        keep_all_voices=args.keep_all_voices,
        diatonic_only=args.diatonic_only,
    )

    n_val = max(1, int(len(full_ds) * args.val_frac))
    n_train = len(full_ds) - n_val
    train_ds, val_ds = random_split(
        full_ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed))
    print(f"Train: {n_train}  Val: {n_val}")

    loader_kw = dict(collate_fn=MD.contrastive_cp_collate, num_workers=args.num_workers,
                     pin_memory=True, persistent_workers=args.num_workers > 0)
    # drop_last=True: ProjectionHead's BatchNorm1d requires >1 sample per
    # channel in train mode -- same crash class hit in the PatternGraph
    # pipeline (see train_contrastive.py) whenever the last batch is size 1.
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    backbone = load_backbone(full_ds.cp.event2word, full_ds.cp.word2event)
    model = M2BERTSimCLR(backbone, proj_hidden=args.proj_hidden, tau=args.tau, lr=args.lr,
                         backbone_lr_scale=args.backbone_lr_scale)

    callbacks = [
        ModelCheckpoint(dirpath=args.out_dir / "checkpoints",
                        # see train_contrastive.py's identical callback for why this exact
                        # combination (literal "val/loss" placeholder + auto_insert_metric_name=False)
                        # is required -- confirmed via repro that a renamed "val_loss" placeholder
                        # silently shows 0.0000 (cosmetic only; save_top_k ranking is unaffected).
                        filename="epoch{epoch:02d}-val_loss{val/loss:.4f}",
                        monitor="val/loss", mode="min", save_top_k=3,
                        save_weights_only=True,
                        auto_insert_metric_name=False),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    if args.save_every_n_epochs > 0:
        callbacks.append(ModelCheckpoint(
            dirpath=args.out_dir / "checkpoints_periodic",
            filename="periodic-epoch{epoch:02d}",
            every_n_epochs=args.save_every_n_epochs,
            save_top_k=-1,
            save_weights_only=True,
            auto_insert_metric_name=False,
        ))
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

    backbone_path = args.out_dir / "backbone_finetuned.ckpt"
    torch.save({"state_dict": model.backbone.state_dict()}, backbone_path)
    print(f"\n[done] fine-tuned M2BERT backbone -> {backbone_path}")


if __name__ == "__main__":
    main()
