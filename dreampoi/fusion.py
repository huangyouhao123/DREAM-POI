"""Validation-only temperature fitting, behavior balancing and full-catalog scoring."""

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from . import gate
from .exploration import Exploration, Geography, Ranker
from .personal import PoiFeatures
from .revisit import Revisit


DELTAS = np.arange(-2., 4.01, .25)


def normalize(values, temperature):
    z = values.astype(np.float64) / temperature
    return z - logsumexp(z)


def temperature(rows):
    def objective(log_t):
        t = np.exp(log_t)
        return float(np.mean([logsumexp(v / t) - v[y] / t for v, y in rows]))

    fit = minimize_scalar(objective, bounds=(np.log(.01), np.log(10)), method="bounded",
                          options={"xatol": 1e-4})
    if not fit.success:
        raise RuntimeError(fit.message)
    return float(np.exp(fit.x))


def merge(r, e, p, tr, te):
    """e has -inf at visited indices. r contains only visited candidates."""
    z = normalize(e, te) + np.log(p)
    z[np.isneginf(e)] = normalize(r, tr) + np.log1p(-p)
    return z


def load_model(model, path, device):
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model.to(device).eval()


@torch.inference_mode()
def revisit_logits(builder, model, q, pool, device):
    x = builder.features(q, builder.context(q), pool)
    if builder.data.city != "nyc":
        x = x.astype(np.float16)
    return model(torch.as_tensor(x, device=device, dtype=torch.float32)).cpu().numpy()


def calibrate(data, out, device, exploration, baseline):
    builder = PoiFeatures(data)
    builder.advance(np.inf)
    model = load_model(Revisit(), out / "revisit.pt", device)
    prob = gate.probabilities(data, "val", out)
    table = data.tables["val"]
    visited = data.pools["val"]
    r, e = [], []
    logits = []
    for q, pool, v in zip(table.itertuples(), visited, exploration, strict=True):
        u = revisit_logits(builder, model, q, pool, device)
        logits.append(u)
        if q.group == "new":
            e.append((v[np.isfinite(v)].astype(float), q.target - pool.searchsorted(q.target)))
        else:
            r.append((u.astype(float), pool.searchsorted(q.target)))
    tr, te = temperature(r), temperature(e)
    hits = []
    for u, v, p, pool, y in zip(logits, exploration, prob, visited, table.target, strict=True):
        z = merge(u, v, p, tr, te)
        i = pool[z[pool].argmax()]
        j = v.argmax()
        explore_wins = (z[j] + DELTAS > z[i]) | ((z[j] + DELTAS == z[i]) & (j < i))
        hits.append(np.where(explore_wins, j, i) == y)
    hits = np.array(hits)
    new = table.group.eq("new").to_numpy()
    rev, fst = hits[~new].mean(0), hits[new].mean(0)
    harmonic = 2 * rev * fst / np.maximum(rev + fst, 1e-12)
    feasible = np.flatnonzero(rev >= baseline - .01)
    choices = feasible if len(feasible) else range(len(DELTAS))
    best = max(choices, key=lambda i: (harmonic[i], rev[i], -abs(DELTAS[i])))
    return dict(tr=tr, te=te, delta=float(DELTAS[best]))


@torch.inference_mode()
def scores(data, out, device, config, split="test"):
    builder = PoiFeatures(data)
    builder.advance(np.inf)
    revisit = load_model(Revisit(), out / "revisit.pt", device)
    ranker = load_model(Ranker(), out / "explore.pt", device)
    with np.load(out / "factors.npz") as f:
        np.testing.assert_array_equal(data.catalog, f["catalog"])
        expert = Exploration(data.fit, Geography(data.corpus), pd.Index(sorted(data.streams)),
                             (f["embedding"], f["idf"]))
    prob = gate.probabilities(data, split, out)
    for q, pool, p in zip(data.tables[split].itertuples(), data.pools[split], prob, strict=True):
        u = revisit_logits(builder, revisit, q, pool, device)
        x = expert.score(data, q, pool).astype(np.float16)
        v = ranker(torch.as_tensor(x, dtype=torch.float32, device=device)).cpu().numpy()
        z = merge(u, v, p, config["tr"], config["te"])
        biased = z.copy()
        biased[np.isfinite(v)] += config["delta"]
        yield biased, z
