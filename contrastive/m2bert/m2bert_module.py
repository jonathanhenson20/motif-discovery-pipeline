"""
m2bert_module.py

InfoNCE contrastive wrapper around M2BERT's MidiModernBERT, mirroring
module.py's GraphSimCLR structurally (same InfoNCE/masking utilities reused
directly from there) but with transformer forward-pass mechanics instead of
graph mechanics: backbone(input_ids, attn_mask) -> per-token hidden states
-> masked mean-pool over REAL tokens only (using the collate function's
attention mask, not a learned gate -- M2BERT has no analog to PatternGraph's
GlobalAttention pooling option) -> projection head -> L2-normalised embedding.
"""
from __future__ import annotations
import os as _os, sys as _sys  # repo bootstrap -- see paths.py
_sys.path.insert(1, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), "../..")))
import paths as _P  # noqa: E402
_P.add_code_paths()

import os
import sys
from pathlib import Path

import torch
import torch.nn as nn
import pytorch_lightning as pl

TRAIN_ROOT = os.environ.get("TRAIN_ROOT") or str(Path(__file__).resolve().parent)
RAMODEL = os.environ.get("RAMODEL_DIR") or _P.RAMODEL_DIR
M2BERT_DIR = os.environ.get("M2BERT_DIR") or _os.path.join(_P.BASELINES_DIR, "M2BERT-main")
for p in [RAMODEL, M2BERT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

from ramodel.loss.info_nce import info_nce, info_nce_masked
from module import ProjectionHead, _same_song_mask   # reused unmodified from the PatternGraph pipeline


class M2BERTSimCLR(pl.LightningModule):
    def __init__(
        self,
        backbone,
        hidden: int | None = None,   # None -> read from backbone.hidden_size (don't guess/hardcode)
        proj_hidden: int = 256,
        tau: float = 0.07,
        lr: float = 1e-4,
        backbone_lr_scale: float = 0.1,
        use_proj_head: bool = True,
        loss: str = "infonce",
        barlow_lmbda: float = 0.005,
        note_loss_weight: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        if hidden is None:
            hidden = backbone.hidden_size   # set in MidiModernBERT.__init__ from bertConfig.hidden_size
        self.proj = ProjectionHead(hidden, proj_hidden, hidden) if use_proj_head \
            else nn.Identity()

    def _encode(self, ids_mask):
        """(input_ids, attn_mask) -> L2-normalised window embedding.
        Pools only REAL tokens (attn_mask==1) -- the collate function zero-
        pads the tail, and without masked pooling those pad positions (all
        mapped to CP's <PAD> word, NOT a meaningful "silence" token) would
        drag every window's embedding toward a shared pad-embedding
        centroid, worst for the shortest windows (most padded, by ratio)."""
        input_ids, attn_mask = ids_mask
        out = self.backbone(input_ids, attn_mask=attn_mask, output_hidden_states=True)
        h = out["hidden_states"][-1]                       # (B, L, hidden)
        m = attn_mask.unsqueeze(-1).float()                 # (B, L, 1)
        pooled = (h * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)   # (B, hidden)
        z = self.proj(pooled)
        return nn.functional.normalize(z, dim=-1)

    def _contrastive_loss(self, anchor, positive, song_ids):
        q = self._encode(anchor)
        k = self._encode(positive)
        if self.hparams.loss == "barlow":
            from ramodel.module.barlow_twins import barlow_twins_loss
            return barlow_twins_loss(q, k, lmbda=self.hparams.barlow_lmbda)
        mask = _same_song_mask(song_ids, device=q.device)
        return (info_nce_masked(q, k, tau=self.hparams.tau, exclude_mask=mask)
                + info_nce_masked(k, q, tau=self.hparams.tau, exclude_mask=mask)) / 2

    def training_step(self, batch, batch_idx):
        anchor, positive, song_ids, corr_codes = batch
        loss = self._contrastive_loss(anchor, positive, song_ids)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        anchor, positive, song_ids, corr_codes = batch
        loss = self._contrastive_loss(anchor, positive, song_ids)
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def configure_optimizers(self):
        backbone_params = list(self.backbone.parameters())
        head_params = list(self.proj.parameters())
        groups = [{"params": head_params, "lr": self.hparams.lr}]
        if self.hparams.backbone_lr_scale > 0:
            groups.append({"params": backbone_params, "lr": self.hparams.lr * self.hparams.backbone_lr_scale})
        else:
            for p in backbone_params:
                p.requires_grad = False
        return torch.optim.AdamW(groups)
