"""Hard-label MLP probe and the eleven feature subsets used for ablation."""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from . import SEED
from .personal import PoiFeatures


COLUMNS = (1, 4, 6, 10, 12, 17, 18, 21, 39, 40, 42, 43, 49)
SHORT, LONG = {0, 1, 2, 13}, {8, 9, 10, 11, 12}
TIME, LOCATION = {1, 3, 5, 6, 7, 8, 9, 10, 11}, {2, 4, 12}
OMIT = (set(), SHORT, {3}, {4}, {5, 6, 7}, LONG, SHORT | LONG,
        SHORT | LONG | {3}, TIME, LOCATION, TIME | LOCATION)


def features(builder, q, context):
    """Compute the 13 personal columns directly, without any population statistics."""
    short, long = context
    p, t = short.pois, short.times
    lp, lt = long.pois, long.times
    now, n = q.model_clock, len(builder.ids)
    cat = builder.category
    age = (now - lt) / 3600.
    gap = np.abs(now % 86400 - t % 86400) / 3600.
    w = np.exp(-np.minimum(gap, 24 - gap) / 2.)
    gap = np.abs(now % 86400 - lt % 86400) / 3600.
    lw = np.exp(-.5 * (np.minimum(gap, 24 - gap) / 1.5) ** 2)
    weekend = (lt // 86400 + 3) % 7 >= 5
    angle = (now % 86400) / 3600. * np.pi / 12.
    x = np.zeros((n, 13), np.float32)
    x[:, 0] = np.log1p(np.bincount(p, minlength=n))
    x[:, 1] = np.bincount(p, w, minlength=n)
    x[:, 2] = builder.ids == p[-1]
    x[:, 3] = np.bincount(cat[p], w, minlength=cat.max() + 1)[cat]
    x[:, 4] = np.log1p(builder.distance(p[-1:], builder.ids)[0])
    x[:, 5:8] = (np.sin(angle), np.cos(angle), np.log1p((now - t[-1]) / 3600.))
    x[:, 8] = np.bincount(lp, lw * (weekend == ((now // 86400 + 3) % 7 >= 5)), minlength=n)
    x[:, 9] = np.bincount(lp, lt // 86400 == now // 86400, minlength=n)
    x[:, 10] = np.bincount(lp, age <= 1440, minlength=n)
    idx, back = np.unique(lp[::-1], return_index=True)
    x[idx, 11] = np.exp(-age[::-1][back] / 96.)
    x[:, 12] = np.bincount(lp[1:][(lp[:-1] == p[-1]) & (np.diff(lt) <= 21600)], minlength=n)
    return x


def augment(x):
    return torch.cat((x, (x[..., :1] > 0).to(x.dtype)), dim=-1)


class Probe(nn.Module):
    def __init__(self, variant=0):
        super().__init__()
        keep = torch.tensor([i for i in range(14) if i not in OMIT[variant]])
        self.register_buffer("index", keep)
        self.register_buffer("mean", torch.zeros(len(keep)))
        self.register_buffer("scale", torch.ones(len(keep)))
        self.layers = nn.Sequential(nn.Linear(len(keep), 64), nn.SiLU(), nn.Dropout(.12),
                                    nn.Linear(64, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x):
        x = augment(x).index_select(-1, self.index)
        return self.layers(((x - self.mean) / self.scale).clamp(-10, 10)).squeeze(-1)


@torch.inference_mode()
def scores(model, data, split, device):
    builder = PoiFeatures(data)
    model.eval()
    for q in data.tables[split].itertuples():
        x = features(builder, q, builder.context(q))
        if data.city != "nyc":
            x = x.astype(np.float16)
        yield model(torch.as_tensor(x, device=device, dtype=torch.float32)).cpu().numpy()


def fit(data, out, device, variant=0):
    builder = PoiFeatures(data)
    train = torch.empty((len(data.tables["train"]), 96, 13))
    for q, context, ids in builder.training_queries():
        train[q.Index] = torch.from_numpy(features(builder, q, context)[ids])
    torch.manual_seed(SEED)
    model = Probe(variant)
    x = augment(train.reshape(-1, 13))
    model.mean.copy_(x.mean(0)[model.index])
    model.scale.copy_(x.std(0, unbiased=False).clamp_min(.05)[model.index])
    del x
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    best = None
    for epoch in range(1, 17):
        model.train()
        for ids in torch.randperm(len(train)).split(128):
            values = model(train[ids].to(device))
            centered = values - values.mean(-1, keepdim=True)
            std = centered.square().mean(-1, keepdim=True).clamp_min(.25 ** 2).sqrt()
            loss = F.cross_entropy(centered / std, torch.zeros(len(ids), dtype=torch.long, device=device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (1, 3, 6, 10, 16):
            rank = []
            for y, v in zip(data.tables["val"].target, scores(model, data, "val", device), strict=True):
                rank.append(1 + (v > v[y]).sum() + (v[:y] == v[y]).sum())
            r = np.asarray(rank)
            quality = (float((r == 1).mean()), float(np.where(r <= 10, 1 / r, 0).mean()))
            print("Probe validation", epoch, quality, flush=True)
            if best is None or quality > best[0]:
                best = quality, epoch, deepcopy(model.state_dict())
    model.load_state_dict(best[2])
    torch.save(model.state_dict(), out / "probe.pt")
    return {"epoch": best[1], "variant": variant, "parameters": sum(p.numel() for p in model.parameters())}
