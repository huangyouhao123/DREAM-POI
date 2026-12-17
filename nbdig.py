"""Behavior-balanced information gain for one city (paper, equations 5–8)."""

import argparse
import csv
import json

import numpy as np


def quota_reference(r, e, revisit, k):
    """Expected hit rate of balanced random allocation, including odd K."""
    r, e, revisit = np.broadcast_arrays(r, e, revisit)
    sizes = np.where(revisit, r, e)
    if not isinstance(k, (int, np.integer)) or k < 1 or np.any(r + e < k):
        raise ValueError("K must be a positive integer no larger than the catalog")
    if np.any((r < 0) | (e < 0) | (sizes <= 0)):
        raise ValueError("Invalid pools or empty target pool")
    quota_r = np.minimum(r, np.maximum(k / 2, k - e))
    return np.where(revisit, quota_r, k - quota_r) / sizes


def signed_kl(a, b):
    """Signed Bernoulli KL divergence in bits, with 0 log 0 = 0."""
    a, b = np.broadcast_arrays(a, b)
    if not np.all((a >= 0) & (a <= 1) & (b > 0) & (b < 1)):
        raise ValueError("Observed rates must be in [0,1] and references in (0,1)")
    with np.errstate(divide="ignore", invalid="ignore"):
        success = np.where(a == 0, 0., a * (np.log2(a) - np.log2(b)))
        failure = np.where(a == 1, 0., (1 - a) * (np.log1p(-a) - np.log1p(-b)) / np.log(2))
    return np.sign(a - b) * (success + failure)


def gains(observed, reference):
    """Return NRDIG, NEDIG and NBDIG in percent, ordered revisit then exploration."""
    if np.shape(observed) != (2,) or np.shape(reference) != (2,):
        raise ValueError("Expected two rates per input")
    gain = signed_kl(observed, reference)
    capacity = -np.log2(reference)
    return dict(NRDIG=float(100 * gain[0] / capacity[0]),
                NEDIG=float(100 * gain[1] / capacity[1]),
                NBDIG=float(100 * gain.sum() / capacity.sum()))


def evaluate(ranks, visited_n, revisit, catalog_size, k=1):
    """Use 1-based full-catalog ranks. Rank zero denotes a miss at the requested K."""
    rank, r, rev = map(np.asarray, (ranks, visited_n, revisit))
    if rank.ndim != 1 or rank.shape != r.shape or rank.shape != rev.shape or not len(rank):
        raise ValueError("Expected aligned nonempty vectors")
    if (rank.dtype.kind not in "iu" or r.dtype.kind not in "iu"
            or not isinstance(catalog_size, (int, np.integer))
            or np.any((rank < 0) | (rank > catalog_size) | (r < 0) | (r > catalog_size))):
        raise ValueError("Invalid rank, catalog or pool size")
    if not np.isin(rev, [False, True]).all():
        raise ValueError("revisit must be a binary flag")
    rev = rev.astype(bool)
    if rev.all() or not rev.any():
        raise ValueError("NBDIG requires both revisit and first-visit queries")
    hit = (rank > 0) & (rank <= k)
    base = quota_reference(r, catalog_size - r, rev, k)
    a = [float(hit[m].mean()) for m in (rev, ~rev)]
    b = [float(base[m].mean()) for m in (rev, ~rev)]
    return dict(k=int(k), n=len(rank), n_revisit=int(rev.sum()), acc=100 * float(hit.mean()),
                rev=100 * a[0], fst=100 * a[1], b_R=b[0], b_E=b[1], **gains(a, b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", help="One city, columns rank,visited_n,revisit")
    parser.add_argument("--catalog-size", type=int, required=True)
    parser.add_argument("--k", type=int, nargs="+", default=[1, 10])
    parser.add_argument("--rank-column", default="rank")
    args = parser.parse_args()
    with open(args.csv, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    fields = [[int(row[name]) for row in rows]
              for name in (args.rank_column, "visited_n", "revisit")]
    print(json.dumps([evaluate(*fields, args.catalog_size, k) for k in args.k], indent=2))


if __name__ == "__main__":
    main()
