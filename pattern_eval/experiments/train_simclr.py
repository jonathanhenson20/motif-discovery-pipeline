"""
train_simclr.py

True SimCLR-style fine-tuning: both views are independently augmented
(transform1(x), transform2(x)) rather than (original, transform(x)).

Outputs go to --output_dir (default ~/runs/simclr_test) — does NOT touch
the existing contrastive_melody run.

Usage:
    python train_simclr.py \
        --checkpoint ~/runs/graph_edge_pretrain/epoch39-step107839-val_loss2.7500.ckpt \
        --train_memmap /scratch/jhenson3/datasets/memmap/combined_melody/train \
        --val_memmap   /scratch/jhenson3/datasets/memmap/combined_melody/val \
        --output_dir   ~/runs/simclr_test
"""
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import argparse
import os
import sys
import random
import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import TensorBoardLogger
from torch.utils.data import Dataset, DataLoader
from omegaconf import OmegaConf
from hydra.utils import instantiate
from torch_geometric.data import Batch

sys.path.insert(0, _P.RAMODEL_DIR)
sys.path.insert(0, os.path.dirname(__file__))

from ramodel.datasets.midi_mem import MidiMemmapDataset
from ramodel.datasets.midi_graph import MidiGraphDataset
from ramodel.module.graph_edge_pretrain import GraphEdgePretrain
from contrastive_finetune import ContrastiveFinetune
from pitch_transforms import sp_pt, retrograde, pa, pa_tt, pa_tt_simple, di, di_simple

_TRANSFORMS_NO_KEY = ["sp_pt", "retrograde", "pa", "di_simple", "pa_tt_simple"]
_TRANSFORMS_WITH_KEY = ["di", "pa_tt"]


def _random_pitch_transform(pitches, key_signature=None):
    pool = _TRANSFORMS_NO_KEY + (_TRANSFORMS_WITH_KEY if key_signature is not None else [])
    name = random.choice(pool)
    if name == "sp_pt":
        k = random.choice([x for x in range(-12, 13) if x != 0])
        return sp_pt(pitches, k)
    elif name == "retrograde":
        return retrograde(pitches)
    elif name == "pa":
        return pa(pitches, max_deviation=2)
    elif name == "di_simple":
        return di_simple(pitches)
    elif name == "pa_tt_simple":
        return pa_tt_simple(pitches)
    elif name == "di":
        result = di(pitches, key_signature=key_signature)
        return result if result is not None else di_simple(pitches)
    elif name == "pa_tt":
        n = random.choice([-2, -1, 1, 2])
        result = pa_tt(pitches, key_signature=key_signature, n=n)
        return result if result is not None else pa_tt_simple(pitches)


def _apply_transform(data):
    pitches = data.pitch.tolist()
    key_sig = getattr(data, "key_signature", -1)
    key_sig = None if key_sig < 0 else key_sig
    new_pitches = _random_pitch_transform(pitches, key_signature=key_sig)
    out = data.clone()
    out.pitch = torch.tensor(new_pitches, dtype=data.pitch.dtype)
    if hasattr(data, "tgt_pitch"):
        out.tgt_pitch = out.pitch.clone()
    return out


class SimCLRGraphDataset(Dataset):
    """Returns (transform1(x), transform2(x)) — both views are augmented."""
    def __init__(self, base_dataset):
        self.base = base_dataset

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x = self.base[idx]
        return _apply_transform(x), _apply_transform(x)


def simclr_collate(batch):
    v1, v2 = zip(*batch)
    return Batch.from_data_list(list(v1)), Batch.from_data_list(list(v2))


def load_pretrained_encoder(checkpoint_path):
    config_path = os.path.join(os.path.dirname(checkpoint_path), "config.yaml")
    cfg = OmegaConf.load(config_path)
    encoder = instantiate(cfg.model)
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    encoder.load_state_dict(ckpt["state_dict"])
    print(f"Loaded pretrained encoder from {checkpoint_path}")
    return encoder


def build_dataset(memmap_dir, chunk_len=8):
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
    return SimCLRGraphDataset(graph)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train_memmap",
                        default=_os.path.join(_P.DATA_ROOT, "memmap/combined_melody/train"))
    parser.add_argument("--val_memmap",
                        default=_os.path.join(_P.DATA_ROOT, "memmap/combined_melody/val"))
    parser.add_argument("--output_dir", default=_os.path.join(_P.PRETRAIN_HOME, "simclr_test"))
    parser.add_argument("--max_epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--temperature", type=float, default=0.15)
    parser.add_argument("--proj_dim", type=int, default=128)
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
    print(f"  train: {len(train_ds)} | val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0,
                              collate_fn=simclr_collate)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True,
                              persistent_workers=args.num_workers > 0,
                              collate_fn=simclr_collate)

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

    print("Starting SimCLR fine-tuning...")
    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    # Extract encoder-only weights
    best_path = next(
        (cb.best_model_path for cb in trainer.callbacks
         if isinstance(cb, ModelCheckpoint) and cb.monitor == "val/loss"),
        None
    )
    if best_path and os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu")
        encoder_state = {
            k[len("encoder."):]: v
            for k, v in ckpt["state_dict"].items()
            if k.startswith("encoder.")
        }
        out_path = os.path.join(args.output_dir, "encoder_simclr.ckpt")
        torch.save({"state_dict": encoder_state}, out_path)
        print(f"Encoder-only weights saved to {out_path}")


if __name__ == "__main__":
    main()
