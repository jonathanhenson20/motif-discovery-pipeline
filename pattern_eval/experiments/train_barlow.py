"""
train_barlow.py

Fine-tunes the pretrained PatternGraph encoder with Barlow Twins loss.
No negatives needed — two augmented views (pitch transforms) are pushed
to have identical representations while avoiding dimensional collapse.

Usage:
    python train_barlow.py \
        --checkpoint ~/runs/graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt \
        --train_memmap /scratch/jhenson3/datasets/memmap/combined_melody/train \
        --val_memmap   /scratch/jhenson3/datasets/memmap/combined_melody/val \
        --output_dir   ~/runs/barlow_melody
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import os
import sys
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from hydra.utils import instantiate

sys.path.insert(0, _P.RAMODEL_DIR)
sys.path.insert(0, os.path.dirname(__file__))

from ramodel.datasets.midi_mem import MidiMemmapDataset
from ramodel.datasets.midi_graph import MidiGraphDataset
from contrastive_graph import ContrastiveGraphDataset, contrastive_collate
from ramodel.module.graph_edge_pretrain import GraphEdgePretrain
from ramodel.module.barlow_twins import BarlowTwins


def load_pretrained_encoder(checkpoint_path: str) -> GraphEdgePretrain:
    config_path = os.path.join(os.path.dirname(checkpoint_path), "config.yaml")
    cfg = OmegaConf.load(config_path)
    encoder = instantiate(cfg.model)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    encoder.load_state_dict(ckpt["state_dict"])
    print(f"Loaded pretrained encoder from {checkpoint_path}")
    return encoder


def build_dataset(memmap_dir: str, chunk_len: int = 8):
    base = MidiMemmapDataset(memmap_dir, chunk_len=chunk_len, stride_len=chunk_len // 2)
    graph = MidiGraphDataset(
        base_dataset=base,
        p_mask_pitch=0.0,
        p_mask_dur=0.0,
        p_mask_pos=0.0,
        max_dt=8,
        undirected=False,
        enable_chain=True,
        enable_vertical=True,
        enable_temporal=True,
    )
    return ContrastiveGraphDataset(graph)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train_memmap",
                        default=_os.path.join(_P.DATA_ROOT, "memmap/combined_melody/train"))
    parser.add_argument("--val_memmap",
                        default=_os.path.join(_P.DATA_ROOT, "memmap/combined_melody/val"))
    parser.add_argument("--output_dir", default=_os.path.join(_P.PRETRAIN_HOME, "barlow_melody"))
    parser.add_argument("--max_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lmbda", type=float, default=0.005)
    parser.add_argument("--proj_dim", type=int, default=256)
    parser.add_argument("--freeze_frontend", action="store_true")
    parser.add_argument("--freeze_encoder_layers", type=int, default=3)
    parser.add_argument("--chunk_len", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    pl.seed_everything(args.seed, workers=True)
    os.makedirs(args.output_dir, exist_ok=True)

    print("Building datasets...")
    train_ds = build_dataset(args.train_memmap, chunk_len=args.chunk_len)
    val_ds   = build_dataset(args.val_memmap,   chunk_len=args.chunk_len)
    print(f"  train: {len(train_ds)} items | val: {len(val_ds)} items")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=contrastive_collate,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=args.num_workers > 0,
        collate_fn=contrastive_collate,
    )

    print("Loading pretrained encoder...")
    encoder = load_pretrained_encoder(args.checkpoint)

    model = BarlowTwins(
        encoder=encoder,
        proj_dim=args.proj_dim,
        lmbda=args.lmbda,
        lr=args.lr,
        freeze_frontend=args.freeze_frontend,
        freeze_encoder_layers=args.freeze_encoder_layers,
    )

    logger = TensorBoardLogger(save_dir=args.output_dir, name="tb")

    callbacks = [
        ModelCheckpoint(
            dirpath=args.output_dir,
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
            filename="epoch{epoch:02d}-val_loss{val/loss:.4f}-align{val/alignment:.4f}",
            auto_insert_metric_name=False,
        ),
        ModelCheckpoint(
            dirpath=args.output_dir,
            monitor="val/alignment",
            mode="max",
            save_top_k=1,
            filename="best_align-epoch{epoch:02d}",
            auto_insert_metric_name=False,
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    trainer = pl.Trainer(
        accelerator="auto",
        devices=1,
        max_epochs=args.max_epochs,
        logger=logger,
        callbacks=callbacks,
        log_every_n_steps=10,
        enable_progress_bar=True,
    )

    print("Starting Barlow Twins fine-tuning...")
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # find best checkpoint by val/loss
    best_path = None
    for cb in trainer.callbacks:
        if isinstance(cb, ModelCheckpoint) and cb.monitor == "val/loss":
            best_path = cb.best_model_path
            break
    print(f"\nBest checkpoint (val/loss): {best_path}")

    if best_path and os.path.exists(best_path):
        print("Extracting encoder weights...")
        ckpt = torch.load(best_path, map_location="cpu")
        encoder_state = {
            k[len("encoder."):]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("encoder.")
        }
        out_path = os.path.join(args.output_dir, "encoder_barlow.ckpt")
        torch.save({"state_dict": encoder_state}, out_path)
        print(f"Encoder weights saved → {out_path}")


if __name__ == "__main__":
    main()
