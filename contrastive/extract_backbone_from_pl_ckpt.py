#!/usr/bin/env python3
"""
Recovery script: extracts just the backbone state_dict from a full PyTorch
Lightning checkpoint, in the exact {"state_dict": ...} format load_backbone()
expects (i.e. what train_contrastive_m2bert.py / train_contrastive_moemb.py
write at the end of a normal run via
torch.save({"state_dict": model.backbone.state_dict()}, backbone_path)).

Usage:
    python extract_backbone_from_pl_ckpt.py <pl_ckpt_path> <out_path>
"""
import sys
import torch

pl_ckpt_path, out_path = sys.argv[1], sys.argv[2]

ckpt = torch.load(pl_ckpt_path, map_location="cpu", weights_only=False)
sd = ckpt["state_dict"]

prefix = "backbone."
backbone_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}
if not backbone_sd:
    raise RuntimeError(f"no keys with prefix {prefix!r} found in {pl_ckpt_path} -- "
                        f"top-level keys were: {list(sd.keys())[:10]}...")

torch.save({"state_dict": backbone_sd}, out_path)
print(f"[done] extracted {len(backbone_sd)} backbone tensors from {pl_ckpt_path} -> {out_path}")
