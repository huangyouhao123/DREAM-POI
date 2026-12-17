"""Single-network branches for the multi-scale Revisit Expert."""

import torch
from torch import nn
from torch.nn import functional as F

INPUT_WIDTHS = (22, 37, 37)
FUSION_WEIGHTS = (.25, .25, .50)


class OneBranch(nn.Module):
    def __init__(self, width):
        super().__init__()
        h, j, dropout = (48, 24, .10) if width == 22 else (64, 32, .12)
        self.net = nn.Sequential(nn.Linear(width, h), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(h, j), nn.SiLU(), nn.Linear(j, 1))
        self.register_buffer("mean", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    def forward(self, x):
        return self.net(((x - self.mean) / self.scale).clamp(-10, 10)).squeeze(-1)


class Revisit(nn.Module):
    def __init__(self):
        super().__init__()
        self.branches = nn.ModuleList(OneBranch(w) for w in INPUT_WIDTHS)

    def branch_logits(self, features):
        if features.ndim not in (2, 3) or features.shape[-1] != 52:
            raise ValueError("Expected [candidates, 52] or [queries, candidates, 52] features")
        original = features[..., :22]
        views = (original, features[..., :37], torch.cat((original, features[..., 37:]), dim=-1))
        return tuple(branch(view) for branch, view in zip(self.branches, views))

    @staticmethod
    def fuse(logits, valid_mask=None):
        mask = torch.ones_like(logits[0], dtype=torch.bool) if valid_mask is None else valid_mask
        if mask.shape != logits[0].shape or mask.dtype != torch.bool:
            raise ValueError("The Boolean mask must have one entry for each candidate")
        counts = mask.sum(dim=-1, keepdim=True)
        if (counts == 0).any():
            raise ValueError("Each query needs at least one valid candidate")
        scores = torch.zeros_like(logits[0])
        for values, weight in zip(logits, FUSION_WEIGHTS):
            mean = torch.where(mask, values, 0.).sum(dim=-1, keepdim=True) / counts
            centered = torch.where(mask, values - mean, 0.)
            variance = centered.square().sum(dim=-1, keepdim=True) / counts
            scores = scores + weight * (centered / variance.clamp_min(0.25 ** 2).sqrt())
        return scores.masked_fill(~mask, -torch.inf)

    def forward(self, features, valid_mask=None):
        return self.fuse(self.branch_logits(features), valid_mask)

    def loss(self, features, target_index=None, valid_mask=None):
        """Compute group-wise cross-entropy for batches of sampled candidates."""
        if features.ndim != 3:
            raise ValueError("Training expects [queries, candidates, 52] features")
        scores = self(features, valid_mask)
        if target_index is None:
            target_index = torch.zeros(len(scores), dtype=torch.long, device=scores.device)
        return F.cross_entropy(scores, target_index)
