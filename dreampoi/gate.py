"""First-visit probability from query context, selected by validation Brier score."""

from copy import deepcopy

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from . import SEED


def network():
    return nn.Sequential(nn.Linear(12, 64), nn.SiLU(), nn.Dropout(.1),
                         nn.Linear(64, 32), nn.SiLU(), nn.Dropout(.1), nn.Linear(32, 1))


def inputs(data, split):
    return np.array([data.gate_features(q) for q in data.tables[split].itertuples()])


def fit(data, out):
    x = inputs(data, "train")
    scaler = StandardScaler().fit(x)
    x = scaler.transform(x)
    val = scaler.transform(inputs(data, "val"))
    y, truth = (data.tables[s].group.eq("new").to_numpy() for s in ("train", "val"))
    best = np.inf
    for c in (.1, 1., 10.):
        lr = LogisticRegression(C=c, max_iter=500, random_state=SEED).fit(x, y)
        err = float(np.mean((lr.predict_proba(val)[:, 1] - truth) ** 2))
        if err < best:
            best = err
            chosen = {"type": "logistic", "C": c, "parameters": 13}
            state = {"weight": torch.tensor(lr.coef_), "bias": torch.tensor(lr.intercept_)}

    torch.manual_seed(SEED)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
    x, val, y = (torch.as_tensor(z, dtype=torch.float32) for z in (x, val, y))
    for epoch in range(1, 17):
        model.train()
        for ids in torch.randperm(len(y)).split(256):
            loss = binary_cross_entropy_with_logits(model(x[ids]).squeeze(-1), y[ids])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        model.eval()
        with torch.inference_mode():
            prob = model(val).sigmoid().numpy().ravel().astype(float)
        err = float(np.mean((prob - truth) ** 2))
        if err < best:
            best = err
            chosen = {"type": "mlp", "epoch": epoch, "parameters": sum(p.numel() for p in model.parameters())}
            state = deepcopy(model.state_dict())
    torch.save(dict(state=state, center=torch.tensor(scaler.mean_), scale=torch.tensor(scaler.scale_),
                    kind=chosen["type"]), out / "gate.pt")
    return dict(chosen, brier=best)


@torch.inference_mode()
def probabilities(data, split, out):
    saved = torch.load(out / "gate.pt", weights_only=True, map_location="cpu")
    x = (torch.from_numpy(inputs(data, split)) - saved["center"]) / saved["scale"]
    if saved["kind"] == "mlp":
        model = network()
        x = x.float()
    else:
        model = nn.Linear(12, 1).double()
    model.load_state_dict(saved["state"])
    return model.eval()(x).sigmoid().numpy().ravel().astype(float).clip(1e-7, 1 - 1e-7)
