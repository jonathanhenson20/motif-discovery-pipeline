"""
module.py

GraphSimCLR: wraps pretrained GraphEdgePretrain backbone with a projection
head and trains with flat InfoNCE (SimCLR-style).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import pytorch_lightning as pl
from torch_geometric.data import Batch
from torch_geometric.nn import global_mean_pool, GlobalAttention

from ramodel.loss.info_nce import info_nce, info_nce_masked
# barlow_twins_loss is imported lazily inside _loss() -- it lives in
# ramodel/module/barlow_twins.py, which is an untracked local file and so is
# absent on the ismir2026 branch. A top-level import made every InfoNCE run
# fail at import time on a dependency only the --loss barlow path uses.


def _info_nce_weighted(q, k, tau, exclude_mask=None, weights=None) -> torch.Tensor:
    """Same as ramodel.loss.info_nce.info_nce/info_nce_masked, but each ROW's
    (anchor i's) cross-entropy term is scaled by weights[i] before averaging,
    instead of every row counting equally -- see dataset.py's
    TRANSFORM_CL_WEIGHT. weights=None (or all-1.0) reproduces info_nce/
    info_nce_masked's plain mean exactly: (per_sample * 1).sum() / n ==
    per_sample.mean()."""
    q = nn.functional.normalize(q, dim=-1)
    k = nn.functional.normalize(k, dim=-1)
    logits = (q @ k.T) / tau
    if exclude_mask is not None:
        exclude_mask = exclude_mask.clone()
        exclude_mask.fill_diagonal_(False)
        logits = logits.masked_fill(exclude_mask, float("-inf"))
    labels = torch.arange(q.size(0), device=q.device)
    per_sample = nn.functional.cross_entropy(logits, labels, reduction="none")
    if weights is None:
        return per_sample.mean()
    return (per_sample * weights).sum() / weights.sum().clamp_min(1e-8)


def _same_song_mask(song_ids, device) -> torch.Tensor:
    """[N, N] bool mask, True where two batch items come from the same song
    (excluding the trivial i==i case, which info_nce_masked ignores anyway)."""
    ids = list(song_ids)
    n = len(ids)
    mask = torch.zeros(n, n, dtype=torch.bool, device=device)
    for i in range(n):
        for j in range(n):
            if i != j and ids[i] == ids[j]:
                mask[i, j] = True
    return mask


def _exclude_mask(song_ids, dup_ids, device) -> torch.Tensor:
    """[N, N] bool mask, True where two batch items should be excluded from
    each other's InfoNCE negatives: same song (as _same_song_mask), OR a
    matching dup_id (dataset.py's _dup_signature -- a transposition-agnostic,
    rhythm-quantized phrase match, catching cross-song near-duplicates like
    nottingham's stock folk-tune licks that same-song exclusion alone can't
    see). dup_ids for non-duplicated windows are unique per-index strings
    (see ContrastiveGraphDataset.__init__), so they never spuriously match."""
    mask = _same_song_mask(song_ids, device)
    dids = list(dup_ids)
    n = len(dids)
    for i in range(n):
        for j in range(n):
            if i != j and dids[i] == dids[j]:
                mask[i, j] = True
    return mask


class ProjectionHead(nn.Module):
    def __init__(self, in_dim: int = 128, hidden_dim: int = 256, out_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x):
        return self.net(x)


class GraphSimCLR(pl.LightningModule):
    def __init__(
        self,
        backbone,
        hidden: int = 128,
        proj_hidden: int = 256,
        tau: float = 0.07,
        lr: float = 1e-4,
        backbone_lr_scale: float = 0.1,
        use_proj_head: bool = True,
        pool: str = "mean",
        loss: str = "infonce",
        barlow_lmbda: float = 0.005,
        note_loss_weight: float = 0.0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["backbone"])
        self.backbone = backbone
        # use_proj_head=False (Connor-style): contrastive loss runs directly on
        # the pooled backbone embedding, so ALL learning lands in the backbone
        # -- the thing backbone-only evals actually measure. Requires a nonzero
        # backbone_lr_scale to be meaningful (with a frozen backbone and no
        # head there is nothing left to train).
        self.proj = ProjectionHead(hidden, proj_hidden, hidden) if use_proj_head \
            else nn.Identity()
        # pool="attention": a learned gate (single Linear(hidden,1)) scores each
        # node, softmax-normalised per graph, replacing plain averaging -- the
        # idea being it can learn to down-weight e.g. a simultaneous "other
        # voice"'s notes in a polyphonic window instead of blending them in
        # uniformly (see get_embeddings_by_part's docstring in urpattern_eval.py
        # for the confirmed real failure mode this targets). HAS TRAINABLE
        # PARAMETERS, unlike mean pooling -- callers that persist checkpoints
        # must save/load self.pool.state_dict() alongside the backbone, or any
        # downstream consumer that doesn't will silently fall back to mean
        # pooling on a model that was actually trained with attention pooling.
        self.pool = GlobalAttention(gate_nn=nn.Linear(hidden, 1)) if pool == "attention" else None

    def _pool(self, h: torch.Tensor, batch_idx: torch.Tensor, size: int) -> torch.Tensor:
        if self.pool is not None:
            return self.pool(h, batch_idx, size=size)
        return global_mean_pool(h, batch_idx, size=size)

    def _encode(self, batch: Batch) -> torch.Tensor:
        """Backbone + pool (mean or learned attention, see __init__) +
        projection head → L2-normalised embedding.

        If `batch.core_mask` is present (padded-context windows), only core
        nodes are pooled -- padding nodes contribute to the backbone's edge
        context but are excluded from the graph-level embedding, mirroring
        the eval-side get_embeddings_padded_context trick.
        """
        h = self.backbone._shared_step(batch, infer=True)["h"]
        if hasattr(batch, "core_mask") and batch.core_mask is not None:
            mask = batch.core_mask
            z = self._pool(h[mask], batch.batch[mask], size=batch.num_graphs)
        else:
            z = self._pool(h, batch.batch, size=batch.num_graphs)   # (N, hidden)
        return self.proj(z)                     # (N, hidden)

    def _contrastive_loss(self, anchor_batch, pos_batch, song_ids=None, dup_ids=None):
        q = self._encode(anchor_batch)
        k = self._encode(pos_batch)
        if self.hparams.loss == "barlow":
            # Barlow Twins needs no negatives at all -- song_ids/dup_ids
            # (used only to build InfoNCE's exclude-mask) are irrelevant here.
            from ramodel.module.barlow_twins import barlow_twins_loss
            return barlow_twins_loss(q, k, lmbda=self.hparams.barlow_lmbda)
        # per-sample transform-aware loss weight (see dataset.py's
        # TRANSFORM_CL_WEIGHT) -- absent (e.g. WholePieceContrastiveDataset,
        # which never sets it) falls back to None, i.e. plain flat InfoNCE.
        weights = getattr(pos_batch, "cl_weight", None)
        if weights is not None:
            weights = weights.view(-1).to(q.device)
        if song_ids is not None:
            mask = _exclude_mask(song_ids, dup_ids, device=q.device) if dup_ids is not None \
                else _same_song_mask(song_ids, device=q.device)
            return (_info_nce_weighted(q, k, tau=self.hparams.tau, exclude_mask=mask, weights=weights)
                    + _info_nce_weighted(k, q, tau=self.hparams.tau, exclude_mask=mask, weights=weights)) / 2
        return (_info_nce_weighted(q, k, tau=self.hparams.tau, weights=weights)
                + _info_nce_weighted(k, q, tau=self.hparams.tau, weights=weights)) / 2

    def _note_correspondence_loss(self, anchor_batch, pos_batch):
        """Stage B: note-level InfoNCE using the KNOWN note-to-note map that
        generating the positive gave us for free (transposition k->k, retrograde
        k->n-1-k, ...). For anchor core note k the positive is its image in the
        transformed view; negatives are the other notes of the same view. This
        directly sharpens the note x note similarity diagonals that alignment /
        diagonal-tracing extraction depends on -- the one place fine-tuning has
        shown an advantage (v19 0.263 vs pretrain 0.212 at diagonal tracing).

        Pairs with corr_code 0 (count-changing transform, raw fallback, or
        two_view) are skipped; corr_code 2 reverses the positive's core order.
        Core nodes are a PREFIX of each graph's nodes (pattern_to_data appends
        pad_notes after the core), so per-graph slices are contiguous.
        """
        codes = getattr(pos_batch, "corr_code", None)
        if codes is None or int((codes > 0).sum()) == 0:
            return None
        ha = self.backbone._shared_step(anchor_batch, infer=True)["h"]
        hp = self.backbone._shared_step(pos_batch, infer=True)["h"]
        tau = self.hparams.tau
        losses = []
        a_ptr = anchor_batch.ptr.tolist()
        p_ptr = pos_batch.ptr.tolist()
        a_core = anchor_batch.core_mask
        p_core = pos_batch.core_mask
        for i in range(pos_batch.num_graphs):
            code = int(codes[i])
            if code == 0:
                continue
            qa = ha[a_ptr[i]:a_ptr[i + 1]][a_core[a_ptr[i]:a_ptr[i + 1]]]
            kp = hp[p_ptr[i]:p_ptr[i + 1]][p_core[p_ptr[i]:p_ptr[i + 1]]]
            n = qa.size(0)
            if n < 2 or kp.size(0) != n:
                continue
            if code == 2:
                kp = kp.flip(0)
            qa = nn.functional.normalize(self.proj(qa), dim=-1)
            kp = nn.functional.normalize(self.proj(kp), dim=-1)
            logits = qa @ kp.t() / tau
            labels = torch.arange(n, device=logits.device)
            losses.append((nn.functional.cross_entropy(logits, labels)
                           + nn.functional.cross_entropy(logits.t(), labels)) / 2)
        if not losses:
            return None
        return torch.stack(losses).mean()

    def training_step(self, batch, batch_idx):
        anchor_batch, pos_batch, song_ids, dup_ids = batch
        loss = self._contrastive_loss(anchor_batch, pos_batch, song_ids, dup_ids)
        w = float(getattr(self.hparams, "note_loss_weight", 0.0) or 0.0)
        if w > 0:
            nl = self._note_correspondence_loss(anchor_batch, pos_batch)
            if nl is not None:
                self.log("train/note_loss", nl, prog_bar=True, on_step=True, on_epoch=True)
                loss = loss + w * nl
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        anchor_batch, pos_batch, song_ids, dup_ids = batch
        loss = self._contrastive_loss(anchor_batch, pos_batch, song_ids, dup_ids)
        w = float(getattr(self.hparams, "note_loss_weight", 0.0) or 0.0)
        if w > 0:
            nl = self._note_correspondence_loss(anchor_batch, pos_batch)
            if nl is not None:
                self.log("val/note_loss", nl, prog_bar=True)
                loss = loss + w * nl
        self.log("val/loss", loss, prog_bar=True)

    def configure_optimizers(self):
        hp = self.hparams
        backbone_params = list(self.backbone.parameters())
        proj_params     = list(self.proj.parameters())
        pool_params     = list(self.pool.parameters()) if self.pool is not None else []
        groups = [{"params": backbone_params, "lr": hp.lr * hp.backbone_lr_scale}]
        if proj_params:  # empty when use_proj_head=False (nn.Identity)
            groups.append({"params": proj_params, "lr": hp.lr})
        if pool_params:  # empty when pool="mean" (parameter-free)
            groups.append({"params": pool_params, "lr": hp.lr})
        optimizer = torch.optim.AdamW(groups, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.trainer.max_epochs, eta_min=hp.lr * 1e-2
        )
        return {"optimizer": optimizer, "lr_scheduler": scheduler}


class GraphSimCLRWholePiece(GraphSimCLR):
    """Whole-piece variant: each batch item is a full song, encoded once per
    view (anchor = real piece, positive = piece with every window's core
    bars independently transformed). Window embeddings are sliced out of the
    resulting per-node embeddings and pooled afterward, so the backbone runs
    exactly twice per song regardless of how many windows it contains --
    encoding once per window (as in the padded-context variants) would be
    quadratic in window count here since every window's context is the
    entire piece.
    """

    def _pool_spans(self, h: torch.Tensor, spans) -> torch.Tensor:
        if self.pool is not None:
            # Same self.pool module/weights as _encode -- build a synthetic
            # per-span batch-index tensor so one call handles every span at
            # once, rather than a separate manual pooling path that could
            # drift from the windowed variant's.
            idx = torch.cat([torch.full((hi - lo,), i, dtype=torch.long, device=h.device)
                              for i, (lo, hi) in enumerate(spans)])
            h_cat = torch.cat([h[lo:hi] for lo, hi in spans], dim=0)
            pooled = self.pool(h_cat, idx, size=len(spans))
        else:
            pooled = torch.stack([h[lo:hi].mean(dim=0) for lo, hi in spans])
        return self.proj(pooled)

    def _step(self, batch):
        anchor_batch, positive_batch, anchor_spans, positive_spans = batch
        h_a = self.backbone._shared_step(anchor_batch, infer=True)["h"]
        h_p = self.backbone._shared_step(positive_batch, infer=True)["h"]
        q = self._pool_spans(h_a, anchor_spans)
        k = self._pool_spans(h_p, positive_spans)
        return (info_nce(q, k, tau=self.hparams.tau) + info_nce(k, q, tau=self.hparams.tau)) / 2

    def training_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log("train/loss", loss, prog_bar=True, on_step=True, on_epoch=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self._step(batch)
        self.log("val/loss", loss, prog_bar=True)
