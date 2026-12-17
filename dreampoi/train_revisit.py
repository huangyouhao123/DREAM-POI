"""Branch pretraining, full-catalog adaptation and visited-pool fine-tuning."""

from copy import deepcopy
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from . import SEED
from .personal import PoiFeatures
from .revisit import Revisit


def collect(data):
    builder = PoiFeatures(data)
    sample = torch.empty(len(data.tables["train"]), 96, 52)
    rows = {}
    for q, ctx, ids in builder.training_queries():
        sample[q.Index] = torch.from_numpy(builder.features(q, ctx, ids))
        pool = data.pools["train"][q.Index]
        if q.group != "new" and len(pool) > 1:
            x = builder.features(q, ctx, pool)
            if data.city != "nyc":
                x = x.astype(np.float16)
            rows[q.Index] = (torch.from_numpy(x).float(), int(pool.searchsorted(q.target)))
    if not rows:
        raise ValueError("No revisit training queries with at least two candidates")
    return builder, sample, [rows[i] for i in sorted(rows)]


def pretrain(model, sample, city, device):
    """Fit each branch independently. Only the long branch adds hard-negative CE."""
    epochs = {"nyc": (10, 36, 36), "tky": (24, 36, 36), "ca": (24, 36, 24)}[city]
    views = (sample[..., :22], sample[..., :37], torch.cat((sample[..., :22], sample[..., 37:]), -1))
    for i, (branch, x, count) in enumerate(zip(model.branches, views, epochs)):
        torch.manual_seed(SEED)
        for layer in branch.net:
            if isinstance(layer, torch.nn.Linear):
                layer.reset_parameters()
        branch.mean.copy_(x.mean((0, 1)))
        branch.scale.copy_(x.std((0, 1), unbiased=False).clamp_min(.05))
        branch.to(device).train()
        opt = torch.optim.AdamW(branch.parameters(), lr=.001, weight_decay=.01)
        for _ in range(count):
            for ids in torch.randperm(len(x)).split(128):
                z = branch(x[ids].to(device))
                label = torch.zeros(len(ids), dtype=torch.long, device=device)
                loss = F.cross_entropy(z, label)
                if i == 2:
                    hard = torch.cat((z[:, :1], z[:, 1:].topk(9).values), 1)
                    loss = .5 * (loss + F.cross_entropy(hard, label))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        print("Pretrained branch", i, count, flush=True)


def validation_rows(data, builder, work):
    """Cache full-catalog validation features once, retaining visited views in memory."""
    visited = []
    paths = []
    for q in data.tables["val"].itertuples():
        x = builder.features(q, builder.context(q), builder.ids)
        if data.city != "nyc":
            x = x.astype(np.float16)
        path = f"{work}/{q.Index}.npy"
        np.save(path, x)
        paths.append((path, q.target))
        if q.group != "new":
            pool = data.pools["val"][q.Index]
            visited.append((x[pool], int(pool.searchsorted(q.target))))
    return paths, visited


@torch.inference_mode()
def validate(model, rows, full, device):
    model.eval()
    ranks = []
    for source, y in rows:
        x = np.load(source) if full else source
        v = model(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
        ranks.append(1 + (v > v[y]).sum() + (v[:y] == v[y]).sum())
    r = np.array(ranks)
    return (float((r == 1).mean()), float(np.where(r <= 10, 1 / r, 0).mean())), r


def tune(model, train, validation, full, device):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
    best = None
    for epoch in range(1, 7):
        model.train()
        order = torch.randperm(len(train)).numpy() if full else rng.permutation(len(train))
        for start in range(0, len(train), 96):
            ids = order[start:start + 96]
            if full:
                loss = model.loss(train[ids].to(device))
            else:
                rows, labels = zip(*(train[i] for i in ids))
                x = pad_sequence(rows, batch_first=True).to(device)
                lengths = torch.tensor([len(row) for row in rows], device=device)
                valid = torch.arange(x.shape[1], device=device) < lengths[:, None]
                loss = model.loss(x, torch.tensor(labels, device=device), valid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (1, 3, 6):
            quality, ranks = validate(model, validation, full, device)
            print("Full" if full else "Revisit", epoch, quality, flush=True)
            if best is None or quality > best[0]:
                best = quality, epoch, deepcopy(model.state_dict()), ranks
    model.load_state_dict(best[2])
    return best[1], best[3]


def fit(data, out, device):
    builder, sample, rows = collect(data)
    torch.manual_seed(SEED)
    model = Revisit()
    pretrain(model, sample, data.city, device)
    with TemporaryDirectory(dir=out) as work:
        full, visited = validation_rows(data, builder, work)
        initial_epoch, ranks = tune(model, sample, full, True, device)
    baseline = float((ranks[data.tables["val"].group.ne("new").to_numpy()] == 1).mean())
    epoch, _ = tune(model, rows, visited, False, device)
    torch.save(model.state_dict(), out / "revisit.pt")
    return dict(initial_epoch=initial_epoch, epoch=epoch, validation_revisit_baseline=baseline,
                parameters=sum(p.numel() for p in model.parameters()), queries=len(rows))
