"""Train and evaluate DREAM-POI or the personal mobility probe."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from nbdig import evaluate
from . import SEED, exploration, fusion, gate, probe, train_revisit
from .data import City, dump


def train(data, out, device, model, variant):
    if model == "probe":
        return probe.fit(data, out, device, variant)
    revisit = train_revisit.fit(data, out, device)
    explore, logits = exploration.fit(data, out, device)
    behavior = gate.fit(data, out)
    config = fusion.calibrate(data, out, device, logits, revisit["validation_revisit_baseline"])
    count = sum(m["parameters"] for m in (revisit, explore, behavior))
    return dict(revisit=revisit, exploration=explore, gate=behavior, fusion=config, parameters=count)


def results(data, out, device, model, config):
    table = data.tables["test"]
    output = data.keys("test")
    output["visited_n"] = list(map(len, data.pools["test"]))
    output["revisit"] = table.group.ne("new").astype(int)
    if model == "probe":
        net = fusion.load_model(probe.Probe(config["variant"]), out / "probe.pt", device)
        stream = ((z,) for z in probe.scores(net, data, "test", device))
        names = ("rank",)
    else:
        stream = fusion.scores(data, out, device, config["fusion"])
        names = ("rank", "calibrated_rank")
    ranks = {name: [] for name in names}
    top = []
    for target, values in zip(table.target, stream, strict=True):
        for name, scores in zip(names, values, strict=True):
            if not np.isfinite(scores).all():
                raise ValueError("Non-finite prediction")
            ranks[name].append(int(1 + (scores > scores[target]).sum()
                                   + (scores[:target] == scores[target]).sum()))
        order = np.argsort(-values[0], kind="stable")[:20]
        top.append(" ".join(map(str, data.catalog[order])))
    output["top20"] = top
    metrics = {}
    for name, rank in ranks.items():
        output[name] = rank
        metrics[name] = {"MRR": float(100 * np.mean(1 / np.array(rank)))}
        for k in (1, 5, 10):
            metrics[name][f"@{k}"] = evaluate(rank, output.visited_n, output.revisit, data.size, k)
    output.to_csv(out / "predictions.csv", index=False)
    dump(out / "metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("train", "evaluate"))
    parser.add_argument("model", choices=("probe", "dream"))
    parser.add_argument("city", choices=("nyc", "tky", "ca"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--variant", type=int, choices=range(11), default=0, help="Probe ablation ID")
    args = parser.parse_args()
    if args.variant and args.model != "probe":
        parser.error("--variant applies to the probe")
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    name = f"probe_A{args.variant}" if args.variant else args.model
    out = args.out / args.city / name
    data = City(args.data, args.city)
    path = out / "config.json"
    if args.action == "train":
        out.mkdir(parents=True, exist_ok=True)
        config = train(data, out, args.device, args.model, args.variant)
        config.update(seed=SEED, city=args.city, model=args.model)
        dump(path, config)
    else:
        config = json.loads(path.read_text(encoding="utf-8"))
    metrics = results(data, out, args.device, args.model, config)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
