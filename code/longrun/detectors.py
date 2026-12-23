#!/usr/bin/env python3
"""Learned detectors to compare with, all on the seven features of one second (log scale, as run_unsw.phi).

Forest       Isolation Forest (scikit-learn, 100 trees); usual threshold: the 99.9th percentile on held-out healthy seconds
Autoencoder  decision rule of N-BaIoT (Meidan et al., 2018): threshold = mean + standard deviation of the reconstruction error on
             held-out healthy seconds, and a majority vote over the shortest window that gives no alarm there
KitNET       detector of Kitsune (Mirsky et al., 2018), rewritten in numba; test_detectors.py checks it against the authors' code;
             usual threshold: the largest error on held-out healthy seconds

fit(X) learns from healthy seconds with traffic, score(X) is larger for stranger seconds. A second without a packet is never scored.
"""
import warnings
import numpy as np
from numba import njit
from scipy.cluster.hierarchy import linkage, to_tree


class Forest:
    name = "isolation forest"
    def fit(s, X, seed=0):
        from sklearn.ensemble import IsolationForest
        s.m = IsolationForest(n_estimators=100, random_state=seed).fit(X); return s
    def score(s, X): return -s.m.score_samples(X) if len(X) else np.zeros(0)


class Autoencoder:
    name = "autoencoder"
    def fit(s, X, seed=0):
        from sklearn.neural_network import MLPRegressor
        s.mu, s.sd = X.mean(0), X.std(0) + 1e-3; Z = (X - s.mu) / s.sd
        with warnings.catch_warnings(): warnings.simplefilter("ignore"); s.m = MLPRegressor(hidden_layer_sizes=(5, 3, 5), activation="tanh", early_stopping=True, max_iter=100, random_state=seed).fit(Z, Z)
        return s
    def score(s, X):
        if not len(X): return np.zeros(0)
        Z = (X - s.mu) / s.sd; return ((s.m.predict(Z) - Z) ** 2).mean(1)


# ---------------------------------------------------------------- KitNET
@njit(cache=True)
def _ae_train(X, W, hb, vb, lo, hi, lr):
    """online training of one autoencoder with tied weights; returns the error of every sample during training"""
    n, v = X.shape; h = W.shape[1]; out = np.empty(n); x = np.empty(v); y = np.empty(h); z = np.empty(v); l1 = np.empty(h)
    for i in range(n):
        for a in range(v):
            if X[i, a] > hi[a]: hi[a] = X[i, a]
            if X[i, a] < lo[a]: lo[a] = X[i, a]
            x[a] = (X[i, a] - lo[a]) / (hi[a] - lo[a] + 1e-16)
        for b in range(h):
            q = hb[b]
            for a in range(v): q += x[a] * W[a, b]
            y[b] = 1 / (1 + np.exp(-q))
        e = 0.0
        for a in range(v):
            q = vb[a]
            for b in range(h): q += y[b] * W[a, b]
            z[a] = x[a] - 1 / (1 + np.exp(-q)); e += z[a] ** 2
        for b in range(h):
            q = 0.0
            for a in range(v): q += z[a] * W[a, b]
            l1[b] = q * y[b] * (1 - y[b])
        mh = mv = 0.0
        for b in range(h): mh += l1[b] / h
        for a in range(v): mv += z[a] / v
        for a in range(v):
            for b in range(h): W[a, b] += lr * (x[a] * l1[b] + z[a] * y[b])
        for b in range(h): hb[b] += lr * mh                              # the authors add the mean to every bias
        for a in range(v): vb[a] += lr * mv
        out[i] = np.sqrt(e / v)
    return out


@njit(cache=True)
def _ae_run(X, W, hb, vb, lo, hi):
    n, v = X.shape; h = W.shape[1]; out = np.empty(n); x = np.empty(v); y = np.empty(h)
    for i in range(n):
        for a in range(v): x[a] = (X[i, a] - lo[a]) / (hi[a] - lo[a] + 1e-16)
        for b in range(h):
            q = hb[b]
            for a in range(v): q += x[a] * W[a, b]
            y[b] = 1 / (1 + np.exp(-q))
        e = 0.0
        for a in range(v):
            q = vb[a]
            for b in range(h): q += y[b] * W[a, b]
            e += (x[a] - 1 / (1 + np.exp(-q))) ** 2
        out[i] = np.sqrt(e / v)
    return out


class _AE:
    def __init__(s, v, ratio): h = int(np.ceil(v * ratio)); s.W = np.ascontiguousarray(np.random.RandomState(1234).uniform(-1 / v, 1 / v, (v, h))); s.hb, s.vb, s.lo, s.hi = np.zeros(h), np.zeros(v), np.full(v, np.inf), np.full(v, -np.inf)
    def train(s, X, lr): return _ae_train(np.ascontiguousarray(X), s.W, s.hb, s.vb, s.lo, s.hi, lr)
    def run(s, X): return _ae_run(np.ascontiguousarray(X), s.W, s.hb, s.vb, s.lo, s.hi)


def feature_map(X, size):
    """correlation clusters of at most `size` features (corClust of the authors, running mean included)"""
    n = X.shape[1]; r = X - np.cumsum(X, 0) / np.arange(1, len(X) + 1)[:, None]; C = r.T @ r; q = np.sqrt((r ** 2).sum(0)); Q = np.outer(q, q); Q[Q == 0] = 1e-100; D = 1 - C / Q; D[D < 0] = 0

    def cut(t): return [t.pre_order()] if t.count <= size else cut(t.get_left()) + cut(t.get_right())
    return cut(to_tree(linkage(D[np.triu_indices(n, 1)])))


class KitNET:
    name = "KitNET"
    def __init__(s, size=3, lr=.1, ratio=.75, share=.1): s.size, s.lr, s.ratio, s.share = size, lr, ratio, share
    def fit(s, X, seed=0):
        """the first tenth of the seconds, in order of time, finds the feature map, the others train the autoencoders"""
        X = np.asarray(X, float); k = max(int(len(X) * s.share), 2); s.v = feature_map(X[:k], s.size); s.e = [_AE(len(v), s.ratio) for v in s.v]; s.o = _AE(len(s.v), s.ratio); S = np.column_stack([a.train(X[k:][:, v], s.lr) for a, v in zip(s.e, s.v)]); s.o.train(S, s.lr); return s
    def score(s, X): X = np.asarray(X, float); return s.o.run(np.column_stack([a.run(X[:, v]) for a, v in zip(s.e, s.v)])) if len(X) else np.zeros(0)


# ---------------------------------------------------------------- usual thresholds
def vote(hit, w):
    """alarm at every second with traffic where most of the last w seconds with traffic were strange"""
    c = np.r_[0, np.cumsum(hit)]; i = np.arange(1, len(hit) + 1); return (i >= w) & (2 * (c[i] - c[np.maximum(i - w, 0)]) > w)


WINDOWS = [*range(1, 31), *range(35, 101, 5), *range(120, 501, 20)]


def usual(name, z):
    """(threshold, window of the majority vote) from the scores z of held-out healthy seconds"""
    if name == "autoencoder":
        th = z.mean() + z.std(); hit = z > th; return th, next((w for w in WINDOWS if not vote(hit, w).any()), WINDOWS[-1])
    return (np.quantile(z, .999) if name == "isolation forest" else z.max()), 1


ALL = (Forest, Autoencoder, KitNET)
