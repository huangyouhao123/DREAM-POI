"""Rebuild LLM4POI queries and strictly earlier histories from the released splits."""

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS = ("train", "val", "test")
FILES = ('train_sample.csv', 'validate_sample_with_traj.csv', 'test_sample_with_traj.csv')
RADIUS = 6371.


def haversine(point, others):
    point = np.radians(np.asarray(point))
    others = np.radians(np.asarray(others))
    lat, lon = np.moveaxis((others - point) / 2, -1, 0)
    a = np.sin(lat)**2 + np.cos(point[0]) * np.cos(others[..., 0]) * np.sin(lon)**2
    return 2 * RADIUS * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def distances(points, others):
    left, right = np.radians(points), np.radians(others)
    lat, lon = ((right - left) / 2).T
    a = np.sin(lat)**2 + np.cos(left[:, 0]) * np.cos(right[:, 0]) * np.sin(lon)**2
    return 2 * RADIUS * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class Corpus:
    def __init__(self, directory, city):
        rename = {'UserId': 'user', 'PoiId': 'poi_id', 'PoiCategoryId': 'category',
                  'UTCTimeOffset': 'stamp', 'pseudo_session_trajectory_id': 'session',
                  'Latitude': 'lat', 'Longitude': 'lon', 'check_ins_id': 'event_id'}
        tables = [pd.read_csv(directory / name).rename(columns=rename).assign(split=split)
                  for split, name in zip(SPLITS, FILES)]
        frame = pd.concat(tables, ignore_index=True)
        frame['row'] = np.arange(len(frame))
        wall = pd.to_datetime(frame.stamp)
        if city == 'ca':
            local = wall.dt.tz_localize('UTC').dt.tz_convert('America/Los_Angeles')
            chrono = wall
        elif city == 'nyc':
            raw = directory.parent / 'raw'
            chrono = self.nyc_utc(raw, frame)
            local = wall
        else:
            local = wall
            chrono = wall
        frame['time'] = chrono.to_numpy(dtype='datetime64[s]').astype(np.int64)
        frame['hour'] = local.dt.hour
        frame['weekday'] = local.dt.weekday
        frame = frame.sort_values(['user', 'time', 'event_id', 'row'], kind='stable').reset_index(drop=True)
        catalog = np.sort(frame.loc[frame.split.eq('train'), 'poi_id'].unique())
        indexes = pd.Index(catalog).get_indexer(frame.poi_id)
        assert min(indexes) >= 0 and np.isfinite(frame[['lat', 'lon']]).all(axis=None)
        frame['poi'] = indexes
        self.frame, self.catalog = frame, catalog
        self.xy = (frame.loc[frame.split.eq('train')].groupby('poi')[['lat', 'lon']].median()
                   .reindex(range(len(catalog))).to_numpy())
        assert np.isfinite(self.xy).all()
        self.metadata = (tables[0].groupby('poi_id')[['lat', 'lon', 'category']]
                         .first().reindex(catalog))
        self.users = {u: g for u, g in frame.groupby('user', sort=False)}

    @staticmethod
    def nyc_utc(raw, frame):
        paths = [raw / f'NYC_{name}.csv' for name in SPLITS]
        originals = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        originals = originals.sort_values(['user_id', 'local_time'], kind='stable')
        ids = pd.to_datetime(originals.local_time.str[:19]).rank(ascending=True, method='first').astype(int) - 1
        matched = originals.assign(row_id=ids).set_index('row_id').reindex(frame.event_id)
        assert np.array_equal(matched.local_time.str[:19].to_numpy(), frame.stamp.to_numpy())
        return pd.Series(pd.to_datetime(matched.UTC_time, utc=True).to_numpy(dtype='datetime64[ns]'),
                         index=frame.index).astype('datetime64[ns]')


KEY = ["user", "time", "target"]


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                    encoding="utf-8")


def last_events(frame, split, city):
    rows = frame.loc[frame.split.eq(split)].sort_values(["stamp", "row"], kind="stable")
    last = rows.groupby(["user", "session"], sort=False).tail(1).copy()
    by_user = split != "test" if city == "nyc" else split == "test"
    order = ["user", "session"] if by_user else ["time", "user", "event_id"]
    return last.sort_values(order, kind="stable")


def test_answers(path, catalog):
    pattern = re.compile(r"<answer>:\s*At (.*?), user (\d+) will visit POI id (\d+)\.?\s*$")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            stamp, user, poi = pattern.search(line).groups()
            rows.append((int(user), stamp, int(poi)))
    q = pd.DataFrame(rows, columns=KEY)
    q["target"] = pd.Index(catalog).get_indexer(q.target)
    if (q.target < 0).any():
        raise ValueError("Target outside the training catalog")
    q["cutoff"] = pd.to_datetime(q.time).to_numpy(dtype="datetime64[s]").astype(np.int64)
    return q


class City:
    def __init__(self, root, city):
        self.city = city
        self.pre = Path(root) / city / "preprocessed"
        self.corpus = Corpus(self.pre, city)
        self.catalog = self.corpus.catalog
        self.size = len(self.catalog)
        self.fit = self.corpus.frame[self.corpus.frame.split.eq("train")].copy()
        self.streams = {}
        self.user_features = {}
        for user, g in self.corpus.users.items():
            times, poi, hours = (g[c].to_numpy() for c in ("time", "poi", "hour"))
            self.streams[user] = times, poi, hours
            wall = pd.to_datetime(g.stamp, format="ISO8601").to_numpy(dtype="datetime64[s]").astype(np.int64)
            first = times == g.groupby("poi").time.transform("min").to_numpy()
            xy = g[["lat", "lon"]].to_numpy()
            legs = distances(xy[:-1], xy[1:])
            self.user_features[user] = wall, first, xy, legs
        self.first_time = self.corpus.frame.groupby("user").time.min()
        self.tables = {}
        self.pools = {}

        for split in SPLITS:
            last = last_events(self.corpus.frame, split, city)
            q = last[["user", "stamp", "time", "poi"]].rename(
                columns={"time": "cutoff", "stamp": "time", "poi": "target"})
            if city == "ca" and split == "test":
                q = test_answers(self.pre / "test_qa_pairs_kqt.txt", self.catalog)
            stamp = pd.to_datetime(q.time, format="ISO8601")
            q["model_clock"] = stamp.to_numpy(dtype="datetime64[s]").astype(np.int64)
            local = stamp.dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles") if city == "ca" else stamp
            q["hour"] = local.dt.hour
            q["weekday"] = local.dt.weekday
            groups, stops, pools = [], [], []
            for row in q.itertuples(index=False):
                times, places, _ = self.streams[row.user]
                stop = times.searchsorted(row.cutoff, side="left")
                prior = places[:stop]
                pool = np.unique(prior)
                if not len(pool):
                    if split != "train":
                        raise ValueError("Held-out query without visible history")
                    continue
                if len(pool) == self.size:
                    raise ValueError("No unvisited candidates")
                stops.append(stop)
                pools.append(pool)
                groups.append("recent24" if row.target in prior[-24:] else "older" if row.target in pool else "new")
            q = q.loc[q.cutoff > q.user.map(self.first_time)].reset_index(drop=True)
            q["group"], q["stop"] = groups, stops
            self.tables[split], self.pools[split] = q, pools
        if self.fit.time.max() >= min(self.tables[s].cutoff.min() for s in ("val", "test")):
            raise ValueError("Training events must precede held-out queries")

    def keys(self, split):
        q = self.tables[split][KEY].copy()
        q["target"] = self.catalog[q.target]
        return q

    def history(self, q):
        times, poi, hour = self.streams[q.user]
        return times[:q.stop], poi[:q.stop], hour[:q.stop]

    def gate_features(self, q):
        times, poi, _ = self.history(q)
        _, first, xy, legs = self.user_features[q.user]
        first, xy, legs = first[:q.stop], xy[:q.stop], legs[:q.stop - 1]
        frequency = np.unique(poi, return_counts=True)[1] / q.stop
        last_gap = (q.cutoff - times[np.flatnonzero(first)[-1]]) / 3600
        angle = 2 * np.pi * q.hour / 24
        return [np.log1p(q.stop), np.log1p(len(frequency)), first.mean(), first[-10:].mean(),
                np.log1p(last_gap), -np.dot(frequency, np.log(frequency)),
                np.sin(angle), np.cos(angle), int(q.weekday >= 5),
                np.log1p(haversine(xy[-1], xy.mean(axis=0))),
                np.log1p((q.cutoff - times[-1]) / 3600),
                np.log1p(np.median(legs)) if len(legs) else 0.0]


def stats(ranks):
    r = np.asarray(ranks)
    return {"acc1": float((r == 1).mean()), "mrr": float((1 / r).mean())}
