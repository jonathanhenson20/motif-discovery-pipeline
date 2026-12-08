#!/usr/bin/env python3
"""
train_contrastive_moemb.py

Applies the SAME contrastive recipe used for PatternGraph (v24-v27) and
M2BERT (train_contrastive_m2bert.py) to MoEmb's embedding head (Wang, Lin &
Su, TASLP 2026) -- frozen baseline scored Occ=0.109 / retrieval Exact F1
0.1813 (strongest Exact/Note F1 of anything in the comparison, despite the
weakest discovery) in baseline_moemb.py / compare_pattern_retrieval_baselines.py.

Mentor's 2026-10-18 priority #2. Reuses m2bert_dataset.py/m2bert_module.py
COMPLETELY UNMODIFIED -- both are fully backbone-agnostic (M2BERTSimCLR only
needs backbone.hidden_size + a forward(input_ids, attn_mask=, output_hidden_
states=True) -> {"hidden_states": [...]} interface; the CP-tokenization
bridge in m2bert_dataset.py just needs a CP dict/tokenizer, independent of
which downstream model consumes the tokens). Only load_backbone() differs
from train_contrastive_m2bert.py's version: MoEmb's contrast_0.ckpt is a
TokenClassification(MidiModernBERT(...), 64, 768) wrapper (their own
64-dim motif-embedding head), not plain M2BERT's bare backbone checkpoint --
we load the wrapper (matching their own checkpoint's state_dict keys
exactly) and pass its .midibert attribute as the backbone to fine-tune,
discarding the 64-dim classifier head (replaced by our own fresh
ProjectionHead, same pattern as every other checkpoint in this project).

VERIFIED against MoEmb's own training code before writing this (not just
our baseline_moemb.py reimplementation): M2BERT/finetune_cross_val_motif_
contrast.py builds the IDENTICAL config (vocab_size=10, max_position_
embeddings=1024, num_hidden_layers=12, attention_dropout=0.1, mlp_dropout=
0.1, pad_token_id=-1, class_num=64), and M2BERT/finetune_trainer.py's
FinetuneContTrainer wraps the backbone as TokenClassification(self.midibert,
class_num, hs) -- the exact same wrapper class/args baseline_moemb.py (and
this script) already use.

Usage:
    python train_contrastive_moemb.py --epochs 25 --batch-size 32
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
# NOTE: m2bert_dataset.py reads M2BERT_DIR (for sys.path + its own CP dict
# default) -- pointing it at MoEmb-main instead of M2BERT-main makes that
# script's _load_cp() resolve MoEmb's OWN CP.pkl/data_creation package with
# zero code changes there. Confirmed both CP dicts are from the same
# MidiBERT-lineage tokenizer format.
MOEMB_DIR = os.environ.get("MOEMB_DIR") or _os.path.join(_P.BASELINES_DIR, "MoEmb-main")
os.environ["M2BERT_DIR"] = MOEMB_DIR
RHYTHM_CODE   = os.environ.get("RHYTHM_CODE_DIR") or _P.RHYTHM_CODE
PITCH_CODE    = os.environ.get("PITCH_CODE_DIR") or _P.PITCH_CODE
COMBINED_CODE = os.environ.get("COMBINED_CODE_DIR") or _P.COMBINED_CODE
for p in [str(TRAIN_ROOT), RAMODEL, MOEMB_DIR, RHYTHM_CODE, PITCH_CODE, COMBINED_CODE]:
    if p not in sys.path:
        sys.path.insert(0, p)
# --------------------------------------------------------------------

import m2bert_dataset as MD
from m2bert_module import M2BERTSimCLR

CKPT_PATH = os.environ.get("MOEMB_CKPT") or _os.path.join(_P.BASELINES_DIR, "moemb_ckpt/contrast_0.ckpt")
JSONL_DIR = os.environ.get("MOEMB_JSONL_DIR") or _os.path.join(_P.DATA_ROOT, "processed_jsonl_files")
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
    """Loads contrast_0.ckpt's full TokenClassification(midibert, 64, 768)
    wrapper (matching the checkpoint's actual state_dict keys -- strict=True,
    same as baseline_moemb.py's load_stage()), then returns just .midibert
    for contrastive fine-tuning. The 64-dim classifier head is discarded
    (M2BERTSimCLR attaches its own fresh ProjectionHead instead)."""
    from M2BERT.model import MidiModernBERT
    from M2BERT.finetune_model import TokenClassification
    from transformers import AutoConfig
    # Direct HF Hub fetch, NOT train_contrastive_m2bert.py's local
    # TRAIN_ROOT/modernbert_config path -- that was a Windows-laptop-bundle-
    # specific workaround for a symlink-extraction bug (HF's hub-cache format
    # stores config files as symlinks, which Windows tar can't recreate), not
    # needed on the cluster -- baseline_moemb.py already fetches this same
    # identifier directly here successfully.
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
    midibert = MidiModernBERT(bertConfig=c, e2w=e2w, w2e=w2e)
    wrapper = TokenClassification(midibert, 64, 768)
    ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    wrapper.load_state_dict(ckpt["state_dict"], strict=True)
    print("[backbone] loaded contrast_0.ckpt into TokenClassification wrapper, strict=True OK")
    return wrapper.midibert


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path(_P.CL_HOME) / "runs_moemb")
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
                        help="ALSO save a checkpoint every N epochs, unconditionally -- see "
                             "train_contrastive.py's identical flag for the full rationale.")
    parser.add_argument("--num-threads", type=int, default=4,
                        help="torch.set_num_threads() -- tiny CP token sequences; PyTorch's CPU "
                             "default causes catastrophic thread-synchronization overhead for "
                             "workloads this small (measured 2650x slowdown at default vs 1 thread). "
                             "Do not remove or raise without re-benchmarking first.")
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
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **loader_kw)

    backbone = load_backbone(full_ds.cp.event2word, full_ds.cp.word2event)
    model = M2BERTSimCLR(backbone, proj_hidden=args.proj_hidden, tau=args.tau, lr=args.lr,
                         backbone_lr_scale=args.backbone_lr_scale)

    callbacks = [
        ModelCheckpoint(dirpath=args.out_dir / "checkpoints",
                        filename="epoch{epoch:02d}-val_loss{val/loss:.4f}",
                        monitor="val/loss", mode="min", save_top_k=3,
                        auto_insert_metric_name=False),
        LearningRateMonitor(logging_interval="epoch"),
    ]
    if args.save_every_n_epochs > 0:
        callbacks.append(ModelCheckpoint(
            dirpath=args.out_dir / "checkpoints_periodic",
            filename="periodic-epoch{epoch:02d}",
            every_n_epochs=args.save_every_n_epochs,
            save_top_k=-1,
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
    print(f"\n[done] fine-tuned MoEmb backbone -> {backbone_path}")


if __name__ == "__main__":
    main()
