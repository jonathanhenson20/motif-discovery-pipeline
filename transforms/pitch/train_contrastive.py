"""
train_contrastive.py

Fine-tunes the pretrained PatternGraph (GraphEdgePretrain) encoder with a
contrastive (NT-Xent / InfoNCE) loss using random pitch transformations as
positive pairs.

Usage:
    python train_contrastive.py \
        --checkpoint /home/jhenson3/runs/graph_edge_pretrain/epoch49-step299-val_loss5.4632.ckpt \
        --train_memmap /scratch/jhenson3/datasets/URPattern-Dataset/memmap/train \
        --val_memmap   /scratch/jhenson3/datasets/URPattern-Dataset/memmap/test \
        --output_dir   /home/jhenson3/runs/contrastive_finetune \
        --max_epochs   50 \
        --batch_size   64 \
        --lr           1e-4 \
        --temperature  0.07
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
from contrastive_finetune import ContrastiveFinetune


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
    parser.add_argument("--checkpoint", required=True,
                        help="Path to pretrained GraphEdgePretrain checkpoint")
    parser.add_argument("--train_memmap",
                        default=_os.path.join(_P.DATA_ROOT, "URPattern-Dataset/memmap/train"))
    parser.add_argument("--val_memmap",
                        default=_os.path.join(_P.DATA_ROOT, "URPattern-Dataset/memmap/test"))
    parser.add_argument("--output_dir",
                        default=_os.path.join(_P.PRETRAIN_HOME, "contrastive_finetune"))
    parser.add_argument("--max_epochs", type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--freeze_frontend", action="store_true")
    parser.add_argument("--freeze_encoder_layers", type=int, default=0,
                        help="Freeze the first N GNN layers (0=none, 3=freeze layers 0-2)")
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

    model = ContrastiveFinetune(
        encoder=encoder,
        proj_dim=args.proj_dim,
        temperature=args.temperature,
        lr=args.lr,
        freeze_frontend=args.freeze_frontend,
        freeze_encoder_layers=args.freeze_encoder_layers,
    )

    logger = TensorBoardLogger(
        save_dir=args.output_dir,
        name="tb",
    )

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

    print("Starting contrastive fine-tuning...")
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    best_path = None
    for cb in trainer.callbacks:
        if isinstance(cb, ModelCheckpoint) and cb.monitor == "val/loss":
            best_path = cb.best_model_path
            break
    print(f"\nBest checkpoint (val/loss): {best_path}")

    # Save the encoder-only weights so tSNE script can load them without change
    if best_path and os.path.exists(best_path):
        print("Extracting encoder weights from best checkpoint...")
        ckpt = torch.load(best_path, map_location="cpu")
        # Keys are encoder.* -- strip the prefix
        encoder_state = {
            k[len("encoder."):]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("encoder.")
        }
        encoder_ckpt_path = os.path.join(args.output_dir, "encoder_contrastive.ckpt")
        torch.save({"state_dict": encoder_state}, encoder_ckpt_path)
        print(f"Encoder-only weights saved to {encoder_ckpt_path}")
        print(f"\nTo run tSNE with this checkpoint:")
        print(f"  python ~/transformations/tsne_transformations.py \\")
        print(f"    --checkpoint {encoder_ckpt_path} \\")
        print(f"    --output ~/transformations/tsne_contrastive.png")


if __name__ == "__main__":
    main()
