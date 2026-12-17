"""Exploration Expert with sliced training prefixes and full unvisited-pool CE."""

import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch import nn
from torch.nn.functional import cross_entropy

from . import SEED
from .data import haversine, stats
from .population import Factors, Geography, Population


CHECKPOINT_EPOCHS = (2, 4, 8, 12)
NAMES = (
    "first_route", "first_outgoing", "first_nearby", "first_destination",
    "binary_collaborative", "user_neighbor", "distance_last", "distance_second",
    "distance_history", "activity_area", "log_distance_to_center",
    "log_distance_over_typical_leg", "log_personal_radius", "time_popularity",
    "recent_popularity", "category_frequency", "category_time_frequency",
    "first_category_route", "same_category_as_current", "bearing",
    "log_gap_minutes", "sin_hour", "cos_hour", "weekend",
)


def standardize_top(scores, allowed):
    x = scores[allowed]
    count = min(25, len(x))
    upper = np.partition(x, len(x) - count)[-count:]
    return (scores - upper.max()) / max(float(upper.std()), .3)


class Exploration:
    def __init__(self, prefix, geography, users, factor_weights=None):
        self.prefix_size = len(prefix)
        self.last_event = int(prefix.time.max()) if len(prefix) else None
        self.population = p = Population(prefix, geography, users)
        if factor_weights is None:
            self.factors = Factors(p)
        else:
            self.factors = Factors.from_weights(*factor_weights)
        self.all_ids = geography.indices
        first = p.first & ~prefix.duplicated(["user", "poi"]).to_numpy()
        first_edges = [(edges[first[edges]]) for edges in p.edges]
        self.first_edges = first_edges
        counts = p.count(p.p[first])
        self.first_prior = (counts + 1) / (counts.sum() + p.n)

    def smoothed_route(self, q, last, gap, edges):
        p = self.population
        geo = p.geo
        uid = p.users.get_loc(q.user)
        weekend = q.weekday >= 5
        distance = geo.distance[last]
        exact = edges[last]
        exact = exact[p.u[exact] != uid]
        decay, hour = p.temporal(exact, gap, q.hour, weekend)
        votes = (.5 + hour) * decay
        outgoing = p.count(p.p[exact], votes)
        neighbors = [edges[i] for i in geo.neighbors[last] if i != last]
        near = np.concatenate(neighbors) if neighbors else np.empty(0, dtype=np.int64)
        near = near[p.u[near] != uid]
        decay, hour = p.temporal(near, gap, q.hour, weekend)
        nearby = p.count(p.p[near], decay * (.35 + .65 * hour) *
                         np.exp(-distance[p.p[near - 1]] / .55))
        broad = (nearby + 3.5 * self.first_prior) / (nearby.sum() + 3.5)
        smoothed = (outgoing + 2.8 * broad) / (outgoing.sum() + 2.8)
        lift = np.log1p(smoothed / self.first_prior)
        return lift, outgoing, nearby

    def score(self, data, q, pool):
        assert self.last_event is None or self.last_event < q.cutoff
        times, past, hours = data.history(q)
        p = self.population
        x = p.features(q.user, q.hour, q.weekday, past, hours)
        allowed = np.ones(p.n, dtype=bool)
        allowed[pool] = False
        last = past[-1]
        gap = (q.cutoff - times[-1]) / 60.0
        first, outgoing, nearby = self.smoothed_route(q, last, gap, self.first_edges)
        factor = self.factors.score(past)
        binary = standardize_top(factor, allowed)
        _, _, xy, legs = data.user_features[q.user]
        xy, legs = xy[:q.stop], legs[:q.stop - 1]
        center = xy.mean(axis=0)
        radius = np.sqrt(np.mean(haversine(center, xy)**2))
        typical = np.median(legs) if len(legs) else 0.0
        categories = p.geo.category
        category_route = np.bincount(categories, weights=outgoing + nearby,
                                    minlength=p.geo.category_count)
        angle = 2 * np.pi * q.hour / 24
        features = np.column_stack((
            first, np.log1p(outgoing), np.log1p(nearby), np.log1p(p.n * self.first_prior),
            binary, x[:, :5],
            np.log1p(haversine(center, p.geo.xy)), np.log1p(p.geo.distance[last] / (.1 + typical)),
            np.full(p.n, np.log1p(radius)), x[:, 5:9],
            np.log1p(category_route[categories]), categories == categories[last], x[:, 9],
            np.full(p.n, np.log1p(gap)), np.full(p.n, np.sin(angle)), np.full(p.n, np.cos(angle)),
            np.full(p.n, q.weekday >= 5),
        )).astype(np.float32)
        features[~allowed] = np.nan
        return features


class PrefixDistances:
    def __init__(self, xy, known):
        self.xy, self.known = xy, known

    def __getitem__(self, index):
        sources, targets = index if isinstance(index, tuple) else (index, slice(None))
        sources, targets = np.asarray(sources), np.arange(len(self.xy))[targets]
        if sources.ndim == 0:
            result = haversine(self.xy[sources], self.xy[targets])
            return np.where(self.known[sources] & self.known[targets], result, 50.0)
        return np.stack([self[source, targets] for source in sources])


class PrefixGeography:
    """Estimate location metadata from the same time prefix as group counts."""

    def __init__(self, prefix, size):
        grouped = prefix.groupby("poi")
        idx = pd.RangeIndex(size)
        xy = grouped[["lat", "lon"]].median().reindex(idx).to_numpy()
        known = np.isfinite(xy).all(axis=1)
        xy[~known] = xy[known].mean(axis=0) if known.any() else 0.0
        self.xy = xy
        self.known = known
        self.distance = PrefixDistances(xy, known)
        lat, lon = np.deg2rad(xy).T
        xyz = np.column_stack((np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)))
        known_ids = np.flatnonzero(known)
        if len(known_ids) == 0:
            known_ids = np.arange(min(32, size))
        neighbors = cKDTree(xyz[known_ids]).query(xyz, k=min(32, len(known_ids)))[1]
        self.neighbors = known_ids[neighbors.reshape(size, -1)]
        categories = grouped.category.first().reindex(idx).fillna(-1)
        self.category = pd.factorize(categories, sort=True)[0]
        self.category_count = int(self.category.max()) + 1
        self.indices = np.arange(size)


def write_training(data, out, users):
    table = data.tables["train"]
    rows = table[table.group.eq("new")].sort_values("cutoff", kind="stable")
    path = out / "train_explore_work.npy"
    shape = (len(rows), data.size, len(NAMES))
    needed = np.prod(shape, dtype=np.int64) * 2
    if shutil.disk_usage(out).free < needed:
        raise OSError(f"Need {needed / 2**30:.2f} GiB of free disk space for training")
    features = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=shape)
    bounds = np.unique(np.quantile(rows.cutoff, np.linspace(0, 1, 13)[:-1]).astype(np.int64))
    upper = np.r_[bounds[1:], rows.cutoff.max() + 1]
    ids = rows.index.to_numpy()
    intervals = []
    saved = 0
    for low, high in zip(bounds, upper):
        stop = np.searchsorted(rows.cutoff, high, side="left")
        prefix = data.fit[data.fit.time.lt(low)]
        expert = Exploration(prefix, PrefixGeography(prefix, data.size), users)
        intervals.append({"from": int(low), "until": int(high), "queries": int(stop - saved),
                          "prefix_events": len(prefix), "last_event": expert.last_event})
        for i, q in enumerate(rows.iloc[saved:stop].itertuples(index=False), saved):
            x = expert.score(data, q, data.pools["train"][ids[i]])
            assert np.isfinite(x[q.target]).all()
            features[i] = x
        saved = stop
        print(data.city, "full-catalog training features", int(saved), "/", len(rows), flush=True)
    features.flush()
    assert saved == len(rows)
    return features, rows.target.to_numpy(), intervals


class Ranker(nn.Module):
    def __init__(self):
        super().__init__()
        width = len(NAMES)
        self.network = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Dropout(.1),
                                     nn.Linear(64, 32), nn.SiLU(), nn.Dropout(.1),
                                     nn.Linear(32, 1))
        self.register_buffer("center", torch.zeros(width))
        self.register_buffer("scale", torch.ones(width))

    def forward(self, x):
        valid = torch.isfinite(x[..., 0])
        x = torch.nan_to_num(x)
        x = ((x - self.center) / self.scale).clamp(-10, 10)
        return self.network(x).squeeze(-1).masked_fill(~valid, -torch.inf)


def normalization(features):
    rng = np.random.default_rng(SEED)
    rows = rng.integers(len(features), size=100_000)
    candidates = rng.integers(features.shape[1], size=len(rows))
    values = features[rows, candidates].astype(np.float32)
    return np.nanmean(values, axis=0), np.nanstd(values, axis=0).clip(.05)


@torch.inference_mode()
def predict(model, fields, device):
    model.eval()
    result = np.empty(fields.shape[:2], dtype=np.float32)
    for pos in range(0, len(fields), 24):
        batch = torch.as_tensor(np.array(fields[pos:pos + 24]), device=device, dtype=torch.float32)
        result[pos:pos + len(batch)] = model(batch).cpu().numpy()
    return result


def full_ranks(scores, targets):
    indices = np.arange(scores.shape[1])[None, :]
    gold = scores[np.arange(len(targets)), targets, None]
    better = (scores > gold) | ((scores == gold) & (indices < targets[:, None]))
    return np.where(np.isfinite(gold[:, 0]), 1 + better.sum(axis=1), 0)


def train(name, features, targets, valid, valid_ids, valid_targets, out, device):
    start = perf_counter()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = Ranker().to(device)
    center, scale = normalization(features)
    model.center.copy_(torch.from_numpy(center))
    model.scale.copy_(torch.from_numpy(scale))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    best = None
    history = []
    for epoch in range(1, max(CHECKPOINT_EPOCHS) + 1):
        model.train()
        order = rng.permutation(len(features))
        loss_total = 0.0
        for chunk in range(0, len(order), 24):
            indices = order[chunk:chunk + 24]
            x = torch.as_tensor(features[indices], dtype=torch.float32, device=device)
            target = torch.as_tensor(targets[indices], device=device)
            loss = cross_entropy(model(x), target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            loss_total += loss.detach().item() * len(indices)
        if epoch in CHECKPOINT_EPOCHS:
            ranks = []
            for pos in range(0, len(valid_ids), 128):
                sl = slice(pos, pos + 128)
                logits = predict(model, valid[valid_ids[sl]], device)
                ranks.extend(full_ranks(logits, valid_targets[sl]))
            metric = stats(ranks)
            key = (metric["acc1"], metric["mrr"])
            history.append({"epoch": epoch, "loss": loss_total / len(order), **metric})
            if best is None or key > best[0]:
                best = key, epoch
                torch.save(model.state_dict(), out / f"{name}.pt")
            print(name, epoch, "validation", key, "seconds", perf_counter() - start, flush=True)
    model.load_state_dict(torch.load(out / f"{name}.pt", weights_only=True, map_location=device))
    elapsed = perf_counter() - start
    return model, {"seconds": elapsed, "parameters": sum(p.numel() for p in model.parameters()),
                   "epoch": best[1], "history": history}



def held_out(data, split, expert, path):
    table = data.tables[split]
    fields = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16,
                                      shape=(len(table), data.size, len(NAMES)))
    for q in table.itertuples():
        fields[q.Index] = expert.score(data, q, data.pools[split][q.Index])
    fields.flush()
    return fields


def fit(data, out, device):
    users = pd.Index(sorted(data.streams))
    expert = Exploration(data.fit, Geography(data.corpus), users)
    np.savez_compressed(out / "factors.npz", catalog=data.catalog,
                        embedding=expert.factors.embed, idf=expert.factors.idf)
    with TemporaryDirectory(dir=out) as work:
        work = Path(work)
        valid = held_out(data, "val", expert, work / "val.npy")
        table = data.tables["val"]
        ids = np.flatnonzero(table.group.eq("new").to_numpy())
        features, targets, intervals = write_training(data, work, users)
        model, report = train("explore", features, targets, valid, ids,
                              table.target.to_numpy()[ids], out, device)
        del features
        logits = predict(model, valid, device)
        del valid
    report["intervals"] = intervals
    return report, logits
