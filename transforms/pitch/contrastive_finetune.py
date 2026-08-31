import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
from torch_geometric.nn import global_mean_pool

from ramodel.loss.info_nce import info_nce


class ContrastiveFinetune(pl.LightningModule):
    """
    Fine-tunes a pretrained GraphEdgePretrain encoder with NT-Xent (InfoNCE) loss.

    For each graph window, a random pitch transformation is applied to produce a
    positive pair. Graph-level embeddings are obtained via mean pooling over node
    embeddings, then projected and normalized before computing the loss.
    """

    def __init__(
        self,
        encoder,
        proj_dim: int = 128,
        temperature: float = 0.07,
        lr: float = 1e-4,
        weight_decay: float = 0.01,
        freeze_frontend: bool = False,
        freeze_encoder_layers: int = 0,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["encoder"])
        self.encoder = encoder

        hidden = encoder.hparams.hidden
        self.projector = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, proj_dim),
        )

        if freeze_frontend:
            for p in encoder.frontend.parameters():
                p.requires_grad = False
            for p in encoder.edge_pred.parameters():
                p.requires_grad = False

        for i, layer in enumerate(encoder.encoder.layers):
            if i < freeze_encoder_layers:
                for p in layer.parameters():
                    p.requires_grad = False

    def _embed(self, batch):
        outputs = self.encoder._shared_step(batch, infer=True)
        h = outputs["h"]  # [N_total_nodes, hidden]
        z = global_mean_pool(h, batch.batch)  # [B, hidden]
        z = self.projector(z)               # [B, proj_dim]
        return z

    def training_step(self, batch, batch_idx):
        anchor_batch, positive_batch = batch
        z_a = self._embed(anchor_batch)
        z_p = self._embed(positive_batch)
        loss = info_nce(z_a, z_p, tau=self.hparams.temperature)
        self.log("train/loss", loss, prog_bar=True, batch_size=z_a.size(0))
        return loss

    def validation_step(self, batch, batch_idx):
        anchor_batch, positive_batch = batch
        z_a = self._embed(anchor_batch)
        z_p = self._embed(positive_batch)

        loss = info_nce(z_a, z_p, tau=self.hparams.temperature)

        z_a_n = F.normalize(z_a, dim=-1)
        z_p_n = F.normalize(z_p, dim=-1)
        alignment = (z_a_n * z_p_n).sum(dim=-1).mean()

        z_all = F.normalize(torch.cat([z_a, z_p], dim=0), dim=-1)
        uniformity = torch.pdist(z_all, p=2).pow(2).mul(-2).exp().mean().log()

        self.log("val/loss", loss, prog_bar=True, batch_size=z_a.size(0))
        self.log("val/alignment", alignment, prog_bar=True, batch_size=z_a.size(0))
        self.log("val/uniformity", uniformity, prog_bar=True, batch_size=z_a.size(0))

    def configure_optimizers(self):
        trainable = [p for p in self.parameters() if p.requires_grad]
        return torch.optim.AdamW(trainable, lr=self.hparams.lr,
                                 weight_decay=self.hparams.weight_decay)
