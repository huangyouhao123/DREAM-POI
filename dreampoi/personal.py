"""Personal histories, training-time prefix statistics and sampled candidates."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from . import SEED


@dataclass(frozen=True)
class History:
    pois: np.ndarray
    times: np.ndarray


def hour(times):
    return times % 86400 / 3600.


def weekday(times):
    return (times // 86400 + 3) % 7



class PoiFeatures:
    """Update training statistics in chronological order, excluding simultaneous events."""

    def __init__(self, data):
        self.data = data
        self.ids = np.arange(data.size)
        self.category = np.unique(data.corpus.metadata.category, return_inverse=True)[1].ravel()
        self.lat, self.lon = np.deg2rad(data.corpus.metadata[["lat", "lon"]].to_numpy()).T
        self.visit = defaultdict(Counter)
        self.total = np.zeros(data.size)
        self.transitions, self.own = defaultdict(Counter), defaultdict(Counter)
        self.category_edges, self.own_category_edges = defaultdict(Counter), defaultdict(Counter)
        self.previous = {}
        events = data.fit.sort_values(["time", "event_id"], kind="stable")
        self.events = events.itertuples(index=False)
        self.next = next(self.events, None)
        self.train_ends = data.fit.groupby("user").size().to_dict()

    def advance(self, cutoff):
        while self.next is not None and self.next.time < cutoff:
            row = self.next
            user, poi = row.user, row.poi
            self.total[poi] += 1
            self.visit[user][poi] += 1
            key = user, row.session
            prev = self.previous.get(key)
            if prev and prev[0] < row.stamp:
                origin = prev[1]
                cat = self.category[origin]
                self.transitions[origin][poi] += 1
                self.own[user][origin, poi] += 1
                self.category_edges[cat][poi] += 1
                self.own_category_edges[user][cat, poi] += 1
            self.previous[key] = row.stamp, poi
            self.next = next(self.events, None)

    def context(self, q):
        _, pois, _ = self.data.history(q)
        wall = self.data.user_features[q.user][0][:q.stop]
        keep = wall < q.model_clock
        short = History(pois[keep][-24:], wall[keep][-24:])
        end = min(q.stop, self.train_ends.get(q.user, 0))
        prefix = set(zip(wall[:end][keep[:end]], pois[:end][keep[:end]]))
        visible = set(zip(short.times, short.pois))
        times, places = np.asarray(sorted(prefix | visible)[-256:], dtype=np.int64).T
        return short, History(places, times)

    def sample(self, q, short, rng):
        """Positive, contextual negatives, then random remaining POIs without replacement."""
        last = short.pois[-1]
        dist = self.distance(np.array([last]), self.ids)[0]
        other = np.zeros(len(dist))
        for dest, count in self.transitions[last].items():
            other[dest] = count - self.own[q.user][last, dest]
        trans = np.argsort(-other, kind="stable")[:16]
        nearest = np.argsort(dist, kind="stable")
        familiar = nearest[np.isin(self.category[nearest], self.category[short.pois])][:20]
        popular = np.argsort(-self.total, kind="stable")[:12]
        fixed = list(dict.fromkeys([q.target, *short.pois, *trans[other[trans] > 0],
                                    *nearest[:22], *familiar, *popular]))
        extra = rng.choice(np.setdiff1d(self.ids, fixed), 96 - len(fixed), replace=False)
        return np.array([*fixed, *extra])

    def training_queries(self):
        if len(self.ids) < 96:
            raise ValueError("Sampled training needs at least 96 training POIs")
        rng = np.random.default_rng(SEED)
        table = self.data.tables["train"].sort_values("cutoff", kind="stable")
        for q in table.itertuples():
            self.advance(q.cutoff)
            context = self.context(q)
            yield q, context, self.sample(q, context[0], rng)
        self.advance(np.inf)

    def features(self, q, context, ids):
        short, long = context
        args = q.user, q.model_clock, short
        return np.column_stack((self.original(*args, ids),
                                self.extra(*args, short, ids),
                                self.extra(*args, long, ids)))

    def distance(self, origins, targets):
        a, b = self.lat[origins, None], self.lon[origins, None]
        c, d = self.lat[targets], self.lon[targets]
        haversine = np.sin((a - c) / 2)**2 + np.cos(a) * np.cos(c) * np.sin((b - d) / 2)**2
        return 12742. * np.arcsin(np.sqrt(np.clip(haversine, 0., 1.)))

    def original(self, user, stamp, recent, pool):
        pois, times = recent.pois, recent.times
        age = (stamp - times) / 3600.
        position = np.exp(-np.arange(len(times))[::-1] / 6.)
        delta = np.abs(hour(stamp) - hour(times))
        hour_weight = np.exp(-np.minimum(delta, 24 - delta) / 2.)
        match = pois[:, None] == pool
        same_category = self.category[pois, None] == self.category[pool]
        dist = self.distance(pois, pool)
        last = pois[-1]
        visits = self.visit[user]
        own, outgoing = self.own[user], self.transitions[last]
        popular = self.total[pool] - np.fromiter((visits[p] for p in pool), dtype=float)
        transition = np.fromiter((outgoing[p] - own[last, p] for p in pool), dtype=float)
        personal = match[1:][pois[:-1] == last].sum(axis=0)
        angle = hour(stamp) * np.pi / 12.
        n = len(pool)
        return np.column_stack((
            match.any(axis=0), np.log1p(match.sum(axis=0)), position @ match,
            np.exp(-age / 48.) @ match, hour_weight @ match,
            (weekday(times) == weekday(stamp)) @ match.astype(float), match[-1],
            np.log1p(personal), np.log1p(same_category.sum(axis=0)), position @ same_category,
            hour_weight @ same_category, same_category[-1], np.log1p(dist[-1]),
            np.log1p(dist.min(axis=0)), np.log1p(dist.mean(axis=0)), np.log1p(popular),
            np.log1p(transition), np.full(n, np.sin(angle)), np.full(n, np.cos(angle)),
            np.full(n, weekday(stamp) >= 5), np.full(n, len(pois) / 24.),
            np.full(n, np.log1p(age[-1])),
        )).astype(np.float32)

    def extra(self, user, stamp, recent, history, pool):
        pois, times = history.pois, history.times
        age = (stamp - times) / 3600.
        delta = np.abs(hour(stamp) - hour(times))
        circular = np.minimum(delta, 24 - delta)
        weekdays, day = weekday(times), weekday(stamp)
        hourly = np.exp(-0.5 * (circular / 1.5)**2)
        match = pois[:, None] == pool
        age_to_visit = np.where(match, age[:, None], np.inf).min(axis=0)
        last_visit = np.argmax(match[::-1], axis=0)
        last_hour = np.where(match.any(axis=0), circular[::-1][last_visit], 12.)
        closest_hour = self.distance(pois[circular <= 2.], pool).min(axis=0, initial=50.)
        position = np.exp(-np.arange(len(recent.pois))[::-1] / 3.)
        dist = self.distance(recent.pois, pool)
        last = recent.pois[-1]
        travel = (pois[:-1] == last) & (np.diff(times) <= 21600)
        category = self.category[last]
        outgoing, own = self.category_edges[category], self.own_category_edges[user]
        other_edges = np.fromiter((outgoing[p] - own[category, p] for p in pool), dtype=float)
        return np.column_stack((
            hourly @ match, (hourly * (weekdays == day)) @ match,
            (hourly * ((weekdays >= 5) == (day >= 5))) @ match,
            ((times // 86400) == (stamp // 86400)) @ match.astype(float),
            (age <= 168) @ match.astype(float), (age <= 1440) @ match.astype(float),
            np.exp(-age_to_visit / 96.), (hourly * np.exp(-np.abs(age - 24.) / 8.)) @ match,
            (hourly * np.exp(-np.abs(age - 168.) / 30.)) @ match, last_hour / 12.,
            np.log1p(position @ dist / position.sum()), np.log1p(closest_hour),
            match[1:][travel].sum(axis=0), np.log1p(other_edges),
            np.full(len(pool), np.log1p(len(pois))),
        )).astype(np.float32)
