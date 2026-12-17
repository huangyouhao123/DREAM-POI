"""Prefix-only population context and binary user–POI collaborative factors."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.utils.extmath import randomized_svd

from . import SEED
from .data import haversine


DAY = 86400


class Geography:
    def __init__(self, corpus):
        self.xy = corpus.xy
        n = len(self.xy)
        self.distance = np.empty((n, n), dtype=np.float32)
        for i, point in enumerate(self.xy):
            self.distance[i] = haversine(point, self.xy)
        nearest = np.argsort(self.distance, axis=1, kind="stable")[:, :32].copy()
        self.neighbors = nearest
        categories = (corpus.frame[corpus.frame.split.eq("train")]
                      .groupby("poi").category.first().reindex(range(n)))
        self.category = pd.factorize(categories, sort=True)[0]
        self.category_count = int(self.category.max()) + 1
        self.indices = np.arange(n)


def circular_gap(values, center):
    return np.abs((values - center + 12) % 24 - 12)


class Population:
    def __init__(self, prefix, geography, users):
        self.geo = geography
        self.n = len(geography.indices)
        self.users = users
        p = prefix.poi.to_numpy()
        u = users.get_indexer(prefix.user)
        t = prefix.time.to_numpy()
        h = prefix.hour.to_numpy()
        w = prefix.weekday.to_numpy()
        first = prefix.time.eq(prefix.groupby(["user", "poi"]).time.transform("min")).to_numpy()
        self.recent = np.log1p(self.count(p, np.exp((t - t.max(initial=0)) / (45 * DAY))))
        self.hour = np.array([[np.log1p(self.count(p, np.exp(-circular_gap(h, hour) / 2)
                           * np.where((w >= 5) == weekend, 1, .45))) for hour in range(24)]
                              for weekend in (False, True)])

        user_poi = csr_matrix((np.ones(len(p), dtype=np.float32), (u, p)),
                              shape=(len(users), self.n))
        user_poi.data[:] = 1
        visitors = np.asarray(user_poi.sum(axis=0)).ravel()
        self.visitors = np.log1p(visitors)
        self.idf = np.log1p(len(users) / (1 + visitors))
        self.user_width = np.sqrt(np.asarray(user_poi @ self.idf).ravel()).clip(1)
        self.user_poi = user_poi
        self.poi_user = user_poi.T.tocsr()

        i = np.flatnonzero((u[1:] == u[:-1]) & (t[1:] > t[:-1])) + 1
        ordered = i[np.argsort(p[i - 1], kind="stable")]
        self.edges = np.split(ordered, np.cumsum(np.bincount(p[i - 1], minlength=self.n))[:-1])
        self.p, self.u, self.t, self.h, self.w, self.first = p, u, t, h, w, first

    def count(self, places, weights=None):
        return np.bincount(places, weights=weights, minlength=self.n)

    def temporal(self, edges, gap, hour, weekend):
        edge_gap = (self.t[edges] - self.t[edges - 1]) / 60
        similar_gap = np.exp(-np.abs(np.log((edge_gap + 15) / (gap + 15))) / .9)
        similar_hour = np.exp(-circular_gap(self.h[edges], hour) / 2.5)
        similar_day = np.where((self.w[edges] >= 5) == weekend, 1, .65)
        return similar_gap, similar_hour * similar_day

    def features(self, user, hour, weekday, past, hours):
        last = past[-1]
        second = past[-2] if len(past) >= 2 else last
        weekend = int(weekday >= 5)
        category = self.geo.category
        k = self.geo.category_count
        distance = self.geo.distance
        d = distance[last]
        unique = pd.unique(past[::-1])
        area = distance[unique[:12]]
        history_distance = area.min(axis=0)
        activity = np.exp(-area / 1.5).mean(axis=0)
        personal = np.bincount(category[past], minlength=k)
        hourly = np.bincount(category[past], minlength=k,
                             weights=np.exp(-circular_gap(hours, hour) / 2.5))

        votes = np.asarray(self.poi_user[unique[:64]].T @ self.idf[unique[:64]]).ravel()
        votes /= self.user_width
        uid = self.users.get_loc(user)
        votes[uid] = 0
        neighbors = np.argpartition(votes, -min(48, len(votes)))[-48:]
        collaborative = np.asarray(self.user_poi[neighbors].T @ votes[neighbors] ** 2).ravel()

        lat, lon = (self.geo.xy - self.geo.xy[last]).T
        lon = lon * np.cos(np.radians(self.geo.xy[last, 0]))
        norm = np.hypot(lat, lon)
        bearing = -(lat * lat[second] + lon * lon[second]) / (norm * norm[second] + 1e-9)
        return np.column_stack((
            np.log1p(collaborative), -np.log1p(d), -np.log1p(distance[second]),
            -np.log1p(history_distance), activity, self.hour[weekend, hour], self.recent,
            np.log1p(personal[category]), np.log1p(hourly[category]), bearing,
        )).astype(np.float32)


class Factors:
    def __init__(self, population):
        counts = np.expm1(population.visitors)
        self.idf = np.log1p(len(population.users) / (1 + counts))
        matrix = population.user_poi
        user_norm = 1 / np.sqrt(np.asarray(matrix.sum(axis=1)).ravel().clip(1))
        item_norm = (counts + 4) ** -.25
        matrix = matrix.multiply(user_norm[:, None]).multiply(item_norm[None, :]).tocsr()
        dimension = min(32, *matrix.shape)
        _, values, item = randomized_svd(matrix, n_components=dimension, n_iter=5, random_state=SEED)
        embed = item.T * np.sqrt(values)
        self.embed = (embed / np.maximum(np.linalg.norm(embed, axis=1, keepdims=True), .005)).astype(np.float32)

    @classmethod
    def from_weights(cls, embedding, idf):
        model = cls.__new__(cls)
        model.embed, model.idf = embedding, idf
        return model

    def score(self, history):
        recent = pd.unique(history[::-1])[:48]
        weights = self.idf[recent].astype(np.float32)
        long = np.average(self.embed[recent], weights=weights, axis=0)
        short = np.average(self.embed[recent[:8]], weights=weights[:8]
                           * np.exp(-np.arange(min(8, len(recent)), dtype=np.float32) / 2), axis=0)
        long /= max(np.linalg.norm(long), .01)
        short /= max(np.linalg.norm(short), .01)
        return self.embed @ (.58 * short + .42 * long)
