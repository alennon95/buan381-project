"""
Replication script (Python) for the BUAN/ECON 381 model-selection activity (index.html).

Re-estimates every model on the page from the cleaned data and the page's exported
partition, then prints this script's value, the page's value and the difference for
every number, flagging any difference beyond three significant digits.

  Regression (Parts 1-4):  County Health Rankings 2025, output life expectancy
    - descriptive statistics and correlations
    - polynomials of degree 1-4 in income, natural cubic spline (3 knots),
      linear regression on five inputs, CART regression tree (depth 4)
    - expected in-sample, cross-validated (K = 5) and holdout RMSE
    - ridge and lasso on the optimal polynomial and the linear model (lambda tuned by CV),
      spline knots 1-10 and tree depth 1-10 tuned by CV
  Classification (Parts 5-8):  UCI student dropout, output dropout (1/0)
    - LPM, logit, probit, k-nearest neighbors (k = 15)
    - accuracy (50% threshold) and AUC in-sample, cross-validated and on the holdout,
      holdout confusion matrices
    - ridge and lasso on the LPM and the logit, k tuned for kNN

Defaults (the page's defaults): seed 381, exact 70/30 split, K = 5 folds, spline with
SPLINE_KNOTS = 3 interior knots (Part 3; Part 4 tunes 1-10), tree depth 4, kNN k = 15.

Where the files are found. Each file is looked for, in order, in
  (1) the repository layout:  <repo>/data/clean/, <repo>/data/partitions/, <repo>/data/
      where <repo> is the folder above scripts/ (buan381-project/), then
  (2) the folder this script is in (a flat folder holding everything), then
  (3) the folder you run it from.
  Cleaned data:   county_health_clean.csv, dropout_clean.csv                  (required)
  Partitions:     regression_partition*.csv, classification_partition*.csv     (optional)
                  The page's download buttons (Parts 3 and 7) name them like
                  regression_partition_exact_seed381_train70_K5.csv; any name starting with
                  regression_partition / classification_partition is accepted (newest wins).
                  K is read from the fold column. Leave-one-out is not supported here.
                  If none is found, the default partition is rebuilt with the page's own
                  random number generator, which reproduces the same rows and folds.
  Page values:    page_values*.csv from "Download every number on this page" (optional)
Output: output/replication_python.csv next to the data (or next to this script in a flat
folder); compared with output/replication_R.csv if that exists.

Requires numpy and pandas.  Run:  python scripts/replication.py
"""
from itertools import accumulate
from operator import add, sub
from pathlib import Path
import math
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
BASES = [HERE.parent, HERE, Path.cwd()]      # repository root (above scripts/), the script's folder, the current folder
SEED, SHARE, K = 381, 0.70, 5                # page defaults; K is replaced by the fold count in a partition file
SPLINE_KNOTS = 3                             # default interior knots for the Part 3 spline (the page's default)


def find_file(pattern, subdirs):
    """First match for `pattern` (a glob) in BASES x subdirs; with several matches in one folder, the newest."""
    for base in BASES:
        for sub in subdirs:
            folder = base / sub if sub else base
            hits = sorted(folder.glob(pattern), key=lambda f: f.stat().st_mtime, reverse=True) if folder.is_dir() else []
            if hits:
                return hits[0]
    return None


def need(name):
    f = find_file(name, ["data/clean", ""])
    if f is None:
        sys.exit(f"Cannot find {name}. Put it in data/clean/ (repository layout) or next to this script.")
    return f


# ----------------------------------------------------------------------------- helpers
def seqsum(v):
    """Left-to-right sum, the same order of additions as the page's JavaScript."""
    s = 0.0
    for x in v:
        s += x
    return s


def seqmean(v):
    v = list(v)
    return seqsum(v) / len(v)


def sd1(v):
    v = np.asarray(v, float)
    return float(np.sqrt(np.sum((v - v.mean()) ** 2) / (len(v) - 1)))


def rmse(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def lstsq(X, y):
    """Least squares by QR, as on the page."""
    Q, R = np.linalg.qr(np.asarray(X, float))
    return np.linalg.solve(R, Q.T @ np.asarray(y, float))


# ----------------------------------------------------------------------------- the page's random number generator
def mulberry32(seed):
    a = seed & 0xFFFFFFFF

    def imul(x, y):
        return (x * y) & 0xFFFFFFFF

    def rng():
        nonlocal a
        a = (a + 0x6D2B79F5) & 0xFFFFFFFF
        t = a
        t = imul(t ^ (t >> 15), t | 1)
        t ^= (t + imul(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF
        return ((t ^ (t >> 14)) & 0xFFFFFFFF) / 4294967296
    return rng


def shuffle(arr, rng):
    a = list(arr)
    for i in range(len(a) - 1, 0, -1):
        j = math.floor(rng() * (i + 1))
        a[i], a[j] = a[j], a[i]
    return a


def page_partition(n, share=SHARE, seed=SEED, k=K):
    """Exact split: shuffle 0..n-1, first round(share*n) are training. Folds: seed + 1."""
    perm = shuffle(range(n), mulberry32(seed))
    n_train = int(math.floor(share * n + 0.5))
    train = sorted(perm[:n_train])
    hold = sorted(perm[n_train:])
    order = shuffle(range(len(train)), mulberry32(seed + 1))
    fold = [0] * len(train)
    for p, pos in enumerate(order):
        fold[pos] = (p % k) + 1
    return np.array(train), np.array(hold), np.array(fold)


def load_partition(name, n):
    """Training rows, holdout rows, folds and K. Rows in the file are numbered from 1."""
    f = find_file(f"{name}_partition*.csv", ["data/partitions", ""])
    if f is not None:
        p = pd.read_csv(f)
        tr = p[p["set"] == "train"].sort_values("row")
        ho = p[p["set"] == "holdout"].sort_values("row")
        fold = tr["fold"].astype(int).to_numpy()
        if fold.max() == len(tr):
            sys.exit(f"{f.name} uses leave-one-out; the scripts replicate K-fold partitions only.")
        return tr["row"].to_numpy() - 1, ho["row"].to_numpy() - 1, fold, int(fold.max()), str(f)
    train, hold, fold = page_partition(n)
    return train, hold, fold, K, "rebuilt with the page's generator (seed 381, 70%, K = 5)"


def fold_split(train, fold, k):
    return train[fold != k], train[fold == k]


# ----------------------------------------------------------------------------- regression models
def fit_poly(x, y, d):
    mu, s = float(np.mean(x)), sd1(x)
    feats = lambda xx: np.column_stack([((np.asarray(xx) - mu) / s) ** p for p in range(d + 1)])
    beta = lstsq(feats(x), y)
    return {"beta": beta, "mu": mu, "s": s, "predict": lambda xx: feats(xx) @ beta}


def quantile7(sorted_v, q):
    h = (len(sorted_v) - 1) * q
    lo = math.floor(h)
    return sorted_v[lo] + (h - lo) * (sorted_v[lo + 1] - sorted_v[lo]) if lo + 1 < len(sorted_v) else sorted_v[lo]


def ns_knots(x, m):
    sv = sorted(x)
    return [quantile7(sv, j / (m + 1)) for j in range(1, m + 1)], (sv[0], sv[-1])


def ns_basis(x, interior, boundary):
    """Natural cubic spline basis (ESL eq. 5.4-5.5): 1, x, d_k(x) - d_(K-1)(x)."""
    x = np.asarray(x, float)
    xi = [boundary[0], *interior, boundary[1]]
    KK = len(xi)
    c3 = lambda t: np.where(t > 0, t ** 3, 0.0)
    dk = lambda k: (c3(x - xi[k]) - c3(x - xi[KK - 1])) / (xi[KK - 1] - xi[k])
    cols = [np.ones_like(x), x]
    dK1 = dk(KK - 2)
    cols += [dk(k) - dK1 for k in range(KK - 2)]
    return np.column_stack(cols)


def fit_spline(x, y, m):
    interior, boundary = ns_knots(x, m)
    beta = lstsq(ns_basis(x, interior, boundary), y)
    return {"beta": beta, "knots": interior, "predict": lambda xx: ns_basis(xx, interior, boundary) @ beta}


def fit_linear(X, y):
    beta = lstsq(np.column_stack([np.ones(len(X)), X]), y)
    return {"beta": beta, "predict": lambda XX: beta[0] + np.asarray(XX) @ beta[1:]}


def fit_tree(X, y, max_depth, min_leaf=5):
    """CART regression tree with the page's rules: SSE criterion, midpoint thresholds,
    at least min_leaf rows per side, ties to the first input and the lowest threshold.
    Sums are accumulated left to right so near-ties break exactly as on the page."""
    X = [list(map(float, r)) for r in np.asarray(X)]
    y = [float(v) for v in y]
    p = len(X[0])
    leaves = [0]

    def build(idx, depth):
        n = len(idx)
        m = seqsum(y[i] for i in idx) / n
        sse = seqsum((y[i] - m) ** 2 for i in idx)
        leaf = {"leaf": True, "value": m}
        if depth >= max_depth or n < 2 * min_leaf or sse <= 1e-12:
            leaves[0] += 1
            return leaf
        best_sse, best_j, best_t = sse - 1e-9 * (1 + sse), -1, 0.0
        for j in range(p):
            order = sorted(idx, key=lambda i: (X[i][j], i))
            d = [y[i] - m for i in order]
            d2 = [v * v for v in d]
            sr0 = seqsum(d)
            sr20 = seqsum(d2)
            sl = list(accumulate(d, add))
            sl2 = list(accumulate(d2, add))
            sr = list(accumulate(d, sub, initial=sr0))[1:]
            sr2 = list(accumulate(d2, sub, initial=sr20))[1:]
            for k in range(n - 1):
                nl, nr = k + 1, n - k - 1
                if nl < min_leaf or nr < min_leaf:
                    continue
                xa, xb = X[order[k]][j], X[order[k + 1]][j]
                if xa == xb:
                    continue
                s = (sl2[k] - sl[k] * sl[k] / nl) + (sr2[k] - sr[k] * sr[k] / nr)
                if s < best_sse:
                    best_sse, best_j, best_t = s, j, (xa + xb) / 2
        if best_j < 0:
            leaves[0] += 1
            return leaf
        L = [i for i in idx if X[i][best_j] <= best_t]
        R = [i for i in idx if X[i][best_j] > best_t]
        return {"leaf": False, "j": best_j, "t": best_t, "left": build(L, depth + 1), "right": build(R, depth + 1)}

    root = build(list(range(len(X))), 0)

    def predict(XX):
        out = []
        for r in np.asarray(XX, float):
            nd = root
            while not nd["leaf"]:
                nd = nd["left"] if r[nd["j"]] <= nd["t"] else nd["right"]
            out.append(nd["value"])
        return np.array(out)
    return {"root": root, "leaves": leaves[0], "predict": predict}


def cv_rmse(train, fold, k, fit, pred, y):
    errs = []
    for f in range(1, k + 1):
        fi, vi = fold_split(train, fold, f)
        mdl = fit(fi)
        errs.append(rmse(y[vi], pred(mdl, vi)))
    return seqmean(errs)


# ----------------------------------------------------------------------------- ridge and lasso (standardized features, intercept unpenalized)
def solve_small(A, c):
    return np.linalg.solve(np.asarray(A, float), np.asarray(c, float))


def prepare_pen(F, y):
    F, y = np.asarray(F, float), np.asarray(y, float)
    mu = F.mean(axis=0)
    sdv = np.sqrt(((F - mu) ** 2).sum(axis=0) / (len(F) - 1))
    Z = (F - mu) / sdv
    yb = float(y.mean())
    n = len(y)
    return {"mu": mu, "sd": sdv, "yb": yb, "A": Z.T @ Z / n, "c": Z.T @ (y - yb) / n}


def lasso_cd(A, c, lam, init=None):
    p = len(c)
    b = np.zeros(p) if init is None else np.array(init, float)
    for _ in range(100000):
        maxd = 0.0
        for j in range(p):
            u = c[j] - (A[j] @ b - A[j, j] * b[j])
            nb = math.copysign(max(abs(u) - lam / 2, 0.0), u) / A[j, j]
            maxd = max(maxd, abs(nb - b[j]))
            b[j] = nb
        if maxd < 1e-12:
            break
    return b


def solve_pen(P, method, lam, init=None):
    if lam == 0:
        bs = solve_small(P["A"], P["c"])
    elif method == "ridge":
        bs = solve_small(P["A"] + lam * np.eye(len(P["c"])), P["c"])
    else:
        bs = lasso_cd(P["A"], P["c"], lam, init)
    bo = bs / P["sd"]
    b0 = P["yb"] - float(bo @ P["mu"])
    return {"bs": bs, "orig": np.concatenate([[b0], bo]), "predict": lambda F: b0 + np.asarray(F, float) @ bo}


def lambda_grid(method, c):
    lmax = 2 * float(np.max(np.abs(c)))
    lo, hi = (1e-4, 100.0) if method == "ridge" else (1e-4 * lmax, lmax)
    return [0.0] + [lo * (hi / lo) ** (k / 39) for k in range(40)]


# ----------------------------------------------------------------------------- classification models
def norm_cdf(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def norm_pdf(x):
    return math.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def fit_glm(X, y, link):
    """Logit or probit by IRLS (Fisher scoring) from zero, stopping at relative change < 1e-10."""
    A = np.column_stack([np.ones(len(X)), np.asarray(X, float)])
    y = np.asarray(y, float)
    beta = np.zeros(A.shape[1])
    cdf = np.vectorize(norm_cdf)
    for it in range(1, 101):
        eta = A @ beta
        if link == "logit":
            mu = 1 / (1 + np.exp(-eta)); dmu = mu * (1 - mu)
        else:
            mu = cdf(eta); dmu = np.exp(-0.5 * eta ** 2) / math.sqrt(2 * math.pi)
        mu = np.clip(mu, 1e-15, 1 - 1e-15)
        w = dmu ** 2 / (mu * (1 - mu))
        z = eta + (y - mu) / dmu
        nb = np.linalg.solve(A.T @ (A * w[:, None]), A.T @ (w * z))
        change = np.max(np.abs(nb - beta) / (np.abs(nb) + 1e-8))
        beta = nb
        if change < 1e-10:
            break
    F = (lambda e: 1 / (1 + np.exp(-e))) if link == "logit" else cdf
    return {"beta": beta, "iterations": it, "prob": lambda XX: F(beta[0] + np.asarray(XX, float) @ beta[1:])}


def confusion(y, p, thr=0.5):
    y, c = np.asarray(y), (np.asarray(p) >= thr).astype(int)
    tp = int(((c == 1) & (y == 1)).sum()); tn = int(((c == 0) & (y == 0)).sum())
    fp = int(((c == 1) & (y == 0)).sum()); fn = int(((c == 0) & (y == 1)).sum())
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "acc": (tp + tn) / len(y), "sens": tp / (tp + fn), "spec": tn / (tn + fp)}


def auc(y, p):
    """Mann-Whitney AUC: ties count one half."""
    y = np.asarray(y)
    r = pd.Series(np.asarray(p, float)).rank(method="average").to_numpy()
    n1 = int(y.sum()); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


class KNN:
    """k-nearest neighbors: inputs standardized with the fitting rows; squared distances
    rounded to 1e-10; ties go to the fitting row that comes first; nearest max_k kept."""
    def __init__(self, X, y, max_k=51):
        X = np.asarray(X, float)
        self.mu = X.mean(axis=0)
        self.sd = np.sqrt(((X - self.mu) ** 2).sum(axis=0) / (len(X) - 1))
        self.Z = (X - self.mu) / self.sd
        self.y = np.asarray(y, float)
        self.max_k = min(max_k, len(X))

    def neighbors(self, XX):
        Q = (np.asarray(XX, float) - self.mu) / self.sd
        out = np.empty((len(Q), self.max_k), dtype=int)
        idx = np.arange(len(self.Z))
        for a in range(0, len(Q), 256):
            q = Q[a:a + 256]
            d2 = ((q[:, None, :] - self.Z[None, :, :]) ** 2).sum(axis=2)
            d2 = np.floor(d2 * 1e10 + 0.5) / 1e10
            for r in range(len(q)):
                out[a + r] = np.lexsort((idx, d2[r]))[: self.max_k]
        return out

    def prob(self, nb, k):
        return self.y[nb[:, :k]].sum(axis=1) / k


def prepare_logit(F, y):
    F, y = np.asarray(F, float), np.asarray(y, float)
    mu = F.mean(axis=0)
    sdv = np.sqrt(((F - mu) ** 2).sum(axis=0) / (len(F) - 1))
    return {"Z": (F - mu) / sdv, "mu": mu, "sd": sdv, "y": y}


def solve_pen_logit(P, method, lam, init=None):
    """Penalized logit by Newton steps (IRLS). Each step minimizes
    (1/2n) sum w (u - b0 - z'b)^2 + lam * P(b); ridge exactly, lasso by coordinate descent."""
    Z, y = P["Z"], P["y"]
    n, p = Z.shape
    X = np.column_stack([np.ones(n), Z])
    if init is None:
        b = np.zeros(p + 1); b[0] = math.log(y.mean() / (1 - y.mean()))
    else:
        b = np.array(init, float)
    for _ in range(200):
        eta = X @ b
        pi = 1 / (1 + np.exp(-eta))
        w = np.maximum(pi * (1 - pi), 1e-10)
        u = eta + (y - pi) / w
        M = X.T @ (X * w[:, None]) / n
        c = X.T @ (w * u) / n
        if method == "ridge" or lam == 0:
            D = np.eye(p + 1); D[0, 0] = 0
            nb = np.linalg.solve(M + (2 * lam * D if method == "ridge" else 0), c)
        else:
            nb = b.copy()
            for _ in range(100000):
                maxd = 0.0
                nb0 = (c[0] - M[0, 1:] @ nb[1:]) / M[0, 0]
                maxd = abs(nb0 - nb[0]); nb[0] = nb0
                for j in range(1, p + 1):
                    rho = c[j] - (M[j] @ nb - M[j, j] * nb[j])
                    v = math.copysign(max(abs(rho) - lam, 0.0), rho) / M[j, j]
                    maxd = max(maxd, abs(v - nb[j])); nb[j] = v
                if maxd < 1e-13:
                    break
        change = np.max(np.abs(nb - b))
        b = nb
        if change < 1e-10:
            break
    bo = b[1:] / P["sd"]
    c0 = b[0] - float(bo @ P["mu"])
    return {"bs": b[1:], "b0": b[0], "full": b, "prob": lambda F: 1 / (1 + np.exp(-(c0 + np.asarray(F, float) @ bo)))}


def logit_lambda_grid(method, P):
    yb = P["y"].mean()
    lmax = float(np.max(np.abs(P["Z"].T @ (P["y"] - yb) / len(P["y"]))))
    lo, hi = (1e-4, 10.0) if method == "ridge" else (1e-4 * lmax, lmax)
    return [0.0] + [lo * (hi / lo) ** (k / 39) for k in range(40)]


def pick_best(cv_acc, cv_auc):
    b = 0
    for i in range(1, len(cv_acc)):
        if cv_acc[i] > cv_acc[b] + 1e-12:
            b = i
        elif abs(cv_acc[i] - cv_acc[b]) <= 1e-12 and cv_auc[i] >= cv_auc[b] - 1e-12:
            b = i
    return b


# ============================================================================= REGRESSION
V = {}
REG_FILE = need("county_health_clean.csv")
reg = pd.read_csv(REG_FILE, dtype={"fips": str})
REG_IN = ["income_k", "some_college", "uninsured", "unemployment", "rural"]
for k in ["life_exp"] + REG_IN:
    v = reg[k].to_numpy(float)
    V[f"reg_desc.{k}.mean"] = v.mean(); V[f"reg_desc.{k}.median"] = float(np.median(v)); V[f"reg_desc.{k}.sd"] = sd1(v)
for k in REG_IN:
    V[f"reg_desc.corr_life_exp.{k}"] = float(np.corrcoef(reg[k], reg["life_exp"])[0, 1])

y_r = reg["life_exp"].to_numpy(float)
x_r = reg["income_k"].to_numpy(float)
X_r = reg[REG_IN].to_numpy(float)
tr, ho, fold, K, src_r = load_partition("regression", len(reg))
K_REG = K
V["reg.n_train"], V["reg.n_hold"] = len(tr), len(ho)

defs = {f"deg{d}": (lambda idx, d=d: fit_poly(x_r[idx], y_r[idx], d), lambda m, idx: m["predict"](x_r[idx])) for d in range(1, 5)}
defs["spline"] = (lambda idx: fit_spline(x_r[idx], y_r[idx], SPLINE_KNOTS), lambda m, idx: m["predict"](x_r[idx]))
defs["linear"] = (lambda idx: fit_linear(X_r[idx], y_r[idx]), lambda m, idx: m["predict"](X_r[idx]))
defs["tree"] = (lambda idx: fit_tree(X_r[idx], y_r[idx], 4), lambda m, idx: m["predict"](X_r[idx]))
RES = {}
for mid, (fit, pred) in defs.items():
    m = fit(tr)
    RES[mid] = {"model": m, "ins": rmse(y_r[tr], pred(m, tr)), "ho": rmse(y_r[ho], pred(m, ho)),
                "cv": cv_rmse(tr, fold, K, fit, pred, y_r)}
    if "beta" in m:
        for kk, b in enumerate(m["beta"]):
            V[f"reg.{mid}.beta{kk}"] = b
    V[f"reg.{mid}.e_in"], V[f"reg.{mid}.e_cv"], V[f"reg.{mid}.e_out"] = RES[mid]["ins"], RES[mid]["cv"], RES[mid]["ho"]
V["reg.poly_mean"], V["reg.poly_sd"] = RES["deg1"]["model"]["mu"], RES["deg1"]["model"]["s"]
for j, t in enumerate(RES["spline"]["model"]["knots"]):
    V[f"reg.spline.knot{j + 1}"] = t
tree = RES["tree"]["model"]
V["reg.tree.leaves"] = tree["leaves"]
V["reg.tree.root_input"] = REG_IN[tree["root"]["j"]]
V["reg.tree.root_threshold"] = tree["root"]["t"]
cvs = [RES[f"deg{d}"]["cv"] for d in range(1, 5)]
opt = next(d for d in range(1, 5) if cvs[d - 1] <= min(cvs) * 1.01)
V["reg.optimal_degree"] = opt
best = f"deg{opt}"
for mid in ["spline", "linear", "tree"]:
    if RES[mid]["cv"] < RES[best]["cv"]:
        best = mid
V["reg.selected"] = best

# Part 4: tuning
pm = RES[f"deg{opt}"]["model"]
poly_feats = lambda idx: np.column_stack([((x_r[idx] - pm["mu"]) / pm["s"]) ** p for p in range(1, opt + 1)])
feat_fns = {"poly": poly_feats, "linear": lambda idx: X_r[idx]}
TUNE = {}
for model in ["poly", "linear"]:
    F = feat_fns[model]
    for method in ["ridge", "lasso"]:
        Pall = prepare_pen(F(tr), y_r[tr])
        grid = lambda_grid(method, Pall["c"])
        fits, ins, hos, prev = [], [], [], None
        for lam in grid:
            m = solve_pen(Pall, method, lam, prev); prev = m["bs"]; fits.append(m)
            ins.append(rmse(y_r[tr], m["predict"](F(tr)))); hos.append(rmse(y_r[ho], m["predict"](F(ho))))
        fold_err = [[] for _ in grid]
        for f in range(1, K + 1):
            fi, vi = fold_split(tr, fold, f)
            P = prepare_pen(F(fi), y_r[fi]); pv = None
            for g, lam in enumerate(grid):
                m = solve_pen(P, method, lam, pv); pv = m["bs"]
                fold_err[g].append(rmse(y_r[vi], m["predict"](F(vi))))
        cv = [seqmean(e) for e in fold_err]
        b = int(np.argmin(cv))
        pre = f"reg_tune.{model}.{method}"
        V[f"{pre}.lambda"], V[f"{pre}.e_in"], V[f"{pre}.e_cv"], V[f"{pre}.e_out"] = grid[b], ins[b], cv[b], hos[b]
        for j, v in enumerate(fits[b]["bs"]):
            V[f"{pre}.bstd{j + 1}"] = v
        for j, v in enumerate(fits[b]["orig"]):
            V[f"{pre}.borig{j}"] = v
        TUNE[(model, method)] = {"grid": grid, "fits": fits}
        # acceptance test 4: lambda = 0 reproduces the unregularized coefficients
        ols = RES[f"deg{opt}"]["model"]["beta"] if model == "poly" else RES["linear"]["model"]["beta"]
        gap = float(np.max(np.abs(fits[0]["orig"] - ols)))   # same features, so directly comparable
        print(f"lambda = 0 check, {model} {method}: largest difference from least squares = {gap:.2e}")

for model, setting_fit, pred in [
        ("spline", lambda idx, v: fit_spline(x_r[idx], y_r[idx], v), lambda m, idx: m["predict"](x_r[idx])),
        ("tree", lambda idx, v: fit_tree(X_r[idx], y_r[idx], v), lambda m, idx: m["predict"](X_r[idx]))]:
    cvl = []
    for g in range(1, 11):
        m = setting_fit(tr, g)
        cvv = cv_rmse(tr, fold, K, lambda idx: setting_fit(idx, g), pred, y_r)
        V[f"reg_tune.{model}.{g}.e_in"] = rmse(y_r[tr], pred(m, tr))
        V[f"reg_tune.{model}.{g}.e_cv"] = cvv
        V[f"reg_tune.{model}.{g}.e_out"] = rmse(y_r[ho], pred(m, ho))
        cvl.append(cvv)
    V[f"reg_tune.{model}.best"] = int(np.argmin(cvl)) + 1
print("Regression done.")

# ============================================================================= CLASSIFICATION
CLS_FILE = need("dropout_clean.csv")
cls = pd.read_csv(CLS_FILE)
CLS_IN = ["age", "admission_grade", "prev_grade", "scholarship", "male", "displaced", "daytime"]
for k in ["dropout"] + CLS_IN:
    v = cls[k].to_numpy(float)
    V[f"cls_desc.{k}.mean"] = v.mean(); V[f"cls_desc.{k}.median"] = float(np.median(v)); V[f"cls_desc.{k}.sd"] = sd1(v)
for k in CLS_IN:
    V[f"cls_desc.corr_dropout.{k}"] = float(np.corrcoef(cls[k], cls["dropout"])[0, 1])

y_c = cls["dropout"].to_numpy(int)
X_c = cls[CLS_IN].to_numpy(float)
tr, ho, fold, K, src_c = load_partition("classification", len(cls))
K_CLS = K
V["cls.n_train"], V["cls.n_hold"] = len(tr), len(ho)


def scores(y, p):
    s = confusion(y, p); s["auc"] = auc(y, p); return s


fitters = {"lpm": lambda X, y: (lambda m: {"beta": m["beta"], "prob": m["predict"]})(fit_linear(X, y)),
           "logit": lambda X, y: fit_glm(X, y, "logit"), "probit": lambda X, y: fit_glm(X, y, "probit")}
CR = {}
for mid, fit in fitters.items():
    m = fit(X_c[tr], y_c[tr])
    accs, aucs = [], []
    for f in range(1, K + 1):
        fi, vi = fold_split(tr, fold, f)
        mm = fit(X_c[fi], y_c[fi]); pv = mm["prob"](X_c[vi])
        accs.append(confusion(y_c[vi], pv)["acc"]); aucs.append(auc(y_c[vi], pv))
    CR[mid] = {"model": m, "ins": scores(y_c[tr], m["prob"](X_c[tr])), "ho": scores(y_c[ho], m["prob"](X_c[ho])),
               "cvAcc": seqmean(accs), "cvAuc": seqmean(aucs)}
    for kk, b in enumerate(m["beta"]):
        V[f"cls.{mid}.beta{kk}"] = b
    if mid != "lpm":
        print(f"{mid}: converged in {m['iterations']} IRLS iterations")

knn = KNN(X_c[tr], y_c[tr])
nb_tr, nb_ho = knn.neighbors(X_c[tr]), knn.neighbors(X_c[ho])
cv_nb = []
for f in range(1, K + 1):
    fi, vi = fold_split(tr, fold, f)
    mm = KNN(X_c[fi], y_c[fi]); cv_nb.append((y_c[vi], mm.neighbors(X_c[vi]), mm))


def knn_scores(k):
    accs = [confusion(yv, mm.prob(nbv, k))["acc"] for yv, nbv, mm in cv_nb]
    aucs = [auc(yv, mm.prob(nbv, k)) for yv, nbv, mm in cv_nb]
    return {"ins": scores(y_c[tr], knn.prob(nb_tr, k)), "ho": scores(y_c[ho], knn.prob(nb_ho, k)),
            "cvAcc": seqmean(accs), "cvAuc": seqmean(aucs)}


CR["knn"] = knn_scores(15)
for mid in ["lpm", "logit", "probit", "knn"]:
    x = CR[mid]
    V[f"cls.{mid}.in.acc"], V[f"cls.{mid}.in.auc"] = x["ins"]["acc"], x["ins"]["auc"]
    V[f"cls.{mid}.cv.acc"], V[f"cls.{mid}.cv.auc"] = x["cvAcc"], x["cvAuc"]
    V[f"cls.{mid}.out.acc"], V[f"cls.{mid}.out.auc"] = x["ho"]["acc"], x["ho"]["auc"]
    for q in ["tp", "tn", "fp", "fn", "sens", "spec"]:
        V[f"cls.{mid}.out.{q}"] = x["ho"][q]
sel = "lpm"
for mid in ["logit", "probit", "knn"]:
    if CR[mid]["cvAcc"] > CR[sel]["cvAcc"] + 1e-12:
        sel = mid
V["cls.selected"] = sel

# Part 8: tuning
for model in ["lpm", "logit"]:
    for method in ["ridge", "lasso"]:
        is_logit = model == "logit"
        prep = prepare_logit if is_logit else prepare_pen
        solve = (lambda P, lam, init: solve_pen_logit(P, method, lam, init)) if is_logit else (lambda P, lam, init: solve_pen(P, method, lam, init))
        prob = (lambda m, F: m["prob"](F)) if is_logit else (lambda m, F: m["predict"](F))
        Pall = prep(X_c[tr], y_c[tr])
        grid = logit_lambda_grid(method, Pall) if is_logit else lambda_grid(method, Pall["c"])
        fits, ins, hos, hoauc, prev = [], [], [], [], None
        for lam in grid:
            m = solve(Pall, lam, prev); prev = m["full"] if is_logit else m["bs"]; fits.append(m)
            ph = prob(m, X_c[ho])
            hos.append(confusion(y_c[ho], ph)["acc"]); hoauc.append(auc(y_c[ho], ph))
        cva, cvu = [[] for _ in grid], [[] for _ in grid]
        for f in range(1, K + 1):
            fi, vi = fold_split(tr, fold, f)
            P = prep(X_c[fi], y_c[fi]); pv = None
            for g, lam in enumerate(grid):
                m = solve(P, lam, pv); pv = m["full"] if is_logit else m["bs"]
                p_ = prob(m, X_c[vi]); cva[g].append(confusion(y_c[vi], p_)["acc"]); cvu[g].append(auc(y_c[vi], p_))
        cv_acc, cv_auc = [seqmean(a) for a in cva], [seqmean(a) for a in cvu]
        b = pick_best(cv_acc, cv_auc)
        pre = f"cls_tune.{model}.{method}"
        V[f"{pre}.lambda"], V[f"{pre}.cv.acc"], V[f"{pre}.cv.auc"] = grid[b], cv_acc[b], cv_auc[b]
        V[f"{pre}.out.acc"], V[f"{pre}.out.auc"] = hos[b], hoauc[b]
        for j, v in enumerate(fits[b]["bs"]):
            V[f"{pre}.bstd{j + 1}"] = v
        base = CR[model]["model"]["beta"]
        gap = float(np.max(np.abs((fits[0]["bs"] / Pall["sd"]) - base[1:])))
        print(f"lambda = 0 check, {model} {method}: largest slope difference from the unpenalized fit = {gap:.2e}")
K_GRID = list(range(1, 52, 2))
ks = [knn_scores(k) for k in K_GRID]
b = pick_best([s["cvAcc"] for s in ks], [s["cvAuc"] for s in ks])
V["cls_tune.knn.k"] = K_GRID[b]
V["cls_tune.knn.cv.acc"], V["cls_tune.knn.cv.auc"] = ks[b]["cvAcc"], ks[b]["cvAuc"]
V["cls_tune.knn.out.acc"], V["cls_tune.knn.out.auc"] = ks[b]["ho"]["acc"], ks[b]["ho"]["auc"]
print("Classification done.\n")


# ============================================================================= COMPARISON
def agree(a, b):
    """Within three significant digits: relative difference at most 5e-4 (or both essentially zero)."""
    if isinstance(a, str) or isinstance(b, str):
        return str(a) == str(b)
    return abs(a - b) <= 5e-4 * abs(b) or abs(a - b) < 1e-9


def as_value(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return s


out_dir = REG_FILE.parent.parent.parent / "output" if REG_FILE.parent.name == "clean" else REG_FILE.parent / "output"
out_dir.mkdir(exist_ok=True)
mine = pd.DataFrame({"name": list(V), "value": [v if isinstance(v, str) else float(v) for v in V.values()]})
mine.to_csv(out_dir / "replication_python.csv", index=False, float_format="%.12g")
print("Files used:")
print(f"  data:       {REG_FILE}\n              {CLS_FILE}")
print(f"  partitions: regression from {src_r} (K = {K_REG})\n              classification from {src_c} (K = {K_CLS})")
print(f"  spline:     {SPLINE_KNOTS} interior knots (Part 3 default)")
print(f"Wrote {len(V)} values to output/replication_python.csv\n")

pv_file = find_file("page_values*.csv", ["data", ""])
if pv_file is not None:
    print(f"  page values: {pv_file}\n")
    page = dict(pd.read_csv(pv_file, dtype=str).values)
    rows, bad, missing = [], 0, 0
    for name, v in V.items():
        if name not in page:
            missing += 1; continue
        pval = as_value(page[name])
        ok = agree(v, pval)
        diff = "" if isinstance(v, str) or isinstance(pval, str) else f"{v - pval:.2e}"
        rows.append((name, v, pval, diff, "" if ok else "<-- DIFFERS"))
        bad += not ok
    w = max(len(r[0]) for r in rows)
    print(f"{'name':<{w}}  {'python':>14}  {'page':>14}  {'difference':>11}")
    for name, a, p_, d, flag in rows:
        fa = a if isinstance(a, str) else f"{a:.6g}"; fp = p_ if isinstance(p_, str) else f"{p_:.6g}"
        print(f"{name:<{w}}  {fa:>14}  {fp:>14}  {d:>11}  {flag}")
    print(f"\nCompared {len(rows)} values with the page: {bad} differ beyond three significant digits"
          + (f"; {missing} not on the page" if missing else "") + ".")
else:
    print("data/page_values.csv not found: download it from Part 9 of the page to compare.")

r_file = out_dir / "replication_R.csv"
if r_file.exists():
    rv = dict(pd.read_csv(r_file, dtype=str).values)
    shared = [n for n in V if n in rv]
    nd = sum(not agree(V[n], as_value(rv[n])) for n in shared)
    print(f"Compared {len(shared)} values with the R script: {nd} differ beyond three significant digits.")
