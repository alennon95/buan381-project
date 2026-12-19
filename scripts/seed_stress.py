"""Seed stress test (guide Step 4: "Change the seed several times. Note whether the ranking of the
candidates changes.").

Reruns the Part 3 regression benchmark and the Part 7 classification benchmark at seeds 1..N with
exactly the same procedure as the page: the page's random number generator and 70/30 partition,
5-fold cross-validation on the training rows, the same model fits and the same selection rules.
It reuses the functions in replication.py (read, not changed), so nothing is re-implemented.

Usage:  python3 scripts/seed_stress.py [N]        (default N = 300; about 3 minutes)
Output: a summary on screen, and one row per seed in output/seed_stress.csv
"""
import collections, math, sys, time
from itertools import accumulate
from operator import add, sub
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
src = (HERE / "replication.py").read_text()
ns = {"np": np, "pd": pd, "math": math, "accumulate": accumulate, "add": add, "sub": sub, "SEED": 381, "SHARE": 0.70, "K": 5}
start = src.index("# ----------------------------------------------------------------------------- helpers")
a = src.index("# ----------------------------------------------------------------------------- classification models")
end = src.index("# =============================================================================", a)
exec(src[start:end], ns)   # helper, partition and model-fitting functions only

N = int(sys.argv[1]) if len(sys.argv) > 1 else 300
SHARE, K = 0.70, 5

reg = pd.read_csv(ROOT / "data/clean/county_health_clean.csv")
REG_IN = ["income_k", "some_college", "uninsured", "unemployment", "rural"]
yr = reg["life_exp"].to_numpy(float); xr = reg["income_k"].to_numpy(float); Xr = reg[REG_IN].to_numpy(float)

cls = pd.read_csv(ROOT / "data/clean/dropout_clean.csv")
CLS_IN = ["age", "admission_grade", "prev_grade", "scholarship", "male", "displaced", "daytime"]
yc = cls["dropout"].to_numpy(int); Xc = cls[CLS_IN].to_numpy(float)


def fit_lpm(X_, y_):
    beta = ns["lstsq"](np.column_stack([np.ones(len(X_)), X_]), y_.astype(float))
    return lambda Z: np.column_stack([np.ones(len(Z)), Z]) @ beta


def regression(seed):
    tr, ho, fold = ns["page_partition"](len(reg), SHARE, seed, K)
    cv = lambda fit, pred: ns["cv_rmse"](tr, fold, K, fit, pred, yr)
    deg = [cv(lambda i, d=d: ns["fit_poly"](xr[i], yr[i], d), lambda m, i: m["predict"](xr[i])) for d in range(1, 5)]
    d_opt = next(d for d in range(1, 5) if deg[d - 1] <= min(deg) * 1.01)          # page rule: 1% near-tie, simplest wins
    res = {f"poly{d_opt}": deg[d_opt - 1],
           "spline": cv(lambda i: ns["fit_spline"](xr[i], yr[i], 3), lambda m, i: m["predict"](xr[i])),
           "linear": cv(lambda i: ns["fit_linear"](Xr[i], yr[i]), lambda m, i: m["predict"](Xr[i])),
           "tree": cv(lambda i: ns["fit_tree"](Xr[i], yr[i], 4), lambda m, i: m["predict"](Xr[i]))}
    best = min(res, key=res.get)
    return d_opt, best, res


def classification(seed):
    tr, ho, fold = ns["page_partition"](len(cls), SHARE, seed, K)
    fits = {"lpm": fit_lpm,
            "logit": lambda X_, y_: ns["fit_glm"](X_, y_, "logit")["prob"],
            "probit": lambda X_, y_: ns["fit_glm"](X_, y_, "probit")["prob"]}
    acc, au = {}, {}
    for m in ["lpm", "logit", "probit", "knn"]:
        A_, U_ = [], []
        for k in range(1, K + 1):
            fi, vi = ns["fold_split"](tr, fold, k)
            if m == "knn":
                mm = ns["KNN"](Xc[fi], yc[fi]); p = mm.prob(mm.neighbors(Xc[vi]), 15)
            else:
                p = fits[m](Xc[fi], yc[fi])(Xc[vi])
            A_.append(ns["confusion"](yc[vi], p)["acc"]); U_.append(ns["auc"](yc[vi], p))
        acc[m], au[m] = ns["seqmean"](A_), ns["seqmean"](U_)
    sel = "lpm"                                                                     # page rule: highest CV accuracy, M1 first on ties
    for m in ["logit", "probit", "knn"]:
        if acc[m] > acc[sel] + 1e-12: sel = m
    return sel, max(au, key=au.get), sorted(acc, key=acc.get, reverse=True), acc, au


rows, t0 = [], time.time()
deg_c, reg_c, acc_c, auc_c = (collections.Counter() for _ in range(4))
knn_last = 0
for seed in range(1, N + 1):
    d_opt, rbest, rres = regression(seed)
    csel, cauc, order, acc, au = classification(seed)
    deg_c[d_opt] += 1; reg_c[rbest] += 1; acc_c[csel] += 1; auc_c[cauc] += 1; knn_last += order[-1] == "knn"
    rows.append({"seed": seed, "reg_optimal_degree": d_opt, "reg_winner": rbest, **{f"reg_cv_{k}": v for k, v in rres.items()},
                 "cls_winner_cv_accuracy": csel, "cls_winner_cv_auc": cauc, "cls_order_cv_accuracy": " > ".join(order),
                 **{f"cls_cv_acc_{m}": acc[m] for m in acc}, **{f"cls_cv_auc_{m}": au[m] for m in au}})
    if seed % 25 == 0: print(f"  {seed}/{N} seeds ({time.time() - t0:.0f}s)", flush=True)

(ROOT / "output").mkdir(exist_ok=True)
pd.DataFrame(rows).to_csv(ROOT / "output/seed_stress.csv", index=False)
share = lambda c: ", ".join(f"{k} {v} ({100 * v / N:.0f}%)" for k, v in c.most_common())
print(f"\nSeeds 1 to {N} ({time.time() - t0:.0f}s). The default seed 381 is covered by the page and replication.py.")
print("Regression")
print(f"  optimal polynomial degree (1% near-tie rule): {share(deg_c)}")
print(f"  winner by lowest CV RMSE: {share(reg_c)}")
print("Classification")
print(f"  winner by highest CV accuracy: {share(acc_c)}")
print(f"  winner by highest CV AUC:      {share(auc_c)}")
print(f"  kNN last by CV accuracy: {knn_last} of {N} seeds")
print("Per-seed results: output/seed_stress.csv")
