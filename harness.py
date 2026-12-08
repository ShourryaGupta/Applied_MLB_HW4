"""harness.py: historical versions of the three tests, run on 2025 data only.

A model is a function fit(snapshot_date) -> score matrix (200 x 197, rows=managers, cols=stocks)
built only from holdings with filing_date < snapshot_date (plus dated text).

Test 1/2 analogue: every 2025H2 listing with >=3 holders among investors that filed for the first
quarter-end on/after its listing date. Its scores come from the latest refit date <= listing date,
so a listing never sees filings made on or after its own listing day.
Test 3 analogue: snapshot after quarter q is public; candidates = established stocks not held at q;
outcome = held two quarter-ends later (as Dec 2025 -> Jun 2026). Stocks with <3 new holders dropped;
four popularity groups by number of holders at q; AUC within group, mean over groups, then investors.
"""
import itertools
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, "data")
H = pd.read_csv(os.path.join(D, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
F = pd.read_csv(os.path.join(D, "filings.csv"))
C = pd.read_csv(os.path.join(D, "companies.csv"), dtype=str)
M = pd.read_csv(os.path.join(D, "manager_info.csv"), dtype=str)
MIDS = M.manager_id.tolist()
SIDS = C.stock_id.tolist()
mi = {m: k for k, m in enumerate(MIDS)}
si = {s: k for k, s in enumerate(SIDS)}
QS = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31"]

REFITS = ["2025-07-01", "2025-08-01", "2025-08-16", "2025-09-01", "2025-10-01",
          "2025-11-01", "2025-11-15", "2025-12-01"]


def held(q):
    x = H[H.quarter_end == q]
    Y = np.zeros((len(MIDS), len(SIDS)), bool)
    Y[x.manager_id.map(mi), x.stock_id.map(si)] = True
    return Y


def filers(q):
    return np.array([m in set(F[F.quarter_end == q].manager_id) for m in MIDS])


def first_qe(date):
    return next(q for q in QS if q >= date)


def ipo_targets():
    out = []
    for _, c in C[C.status == "ipo_2025H2"].iterrows():
        q = first_qe(c.listing_date)
        y = held(q)[:, si[c.stock_id]]
        f = filers(q)
        if y[f].sum() >= 3:
            refit = max(r for r in REFITS if r <= c.listing_date) if c.listing_date >= REFITS[0] else None
            out.append(dict(sid=c.stock_id, q=q, y=y, f=f, refit=refit, tick=c.ticker))
    return out


def test12(score_by_refit, targets):
    """score_by_refit: dict refit_date -> score matrix."""
    aucs, rec, late = [], {}, []
    for t in targets:
        if t["refit"] is None:
            continue
        s = score_by_refit[t["refit"]][:, si[t["sid"]]]
        rec[t["sid"]] = s
        aucs.append(roc_auc_score(t["y"][t["f"]], s[t["f"]]))
        if t["refit"] >= "2025-11-01":
            late.append(aucs[-1])
    # Test 2: pairs of listings; i held only A (of the pair), j held only B
    pair_scores = []
    tt = [t for t in targets if t["refit"] is not None]
    for A, B in itertools.combinations(tt, 2):
        f = A["f"] & B["f"]
        yA, yB = A["y"] & f, B["y"] & f
        I = np.where(yA & ~yB)[0]
        J = np.where(yB & ~yA)[0]
        if len(I) == 0 or len(J) == 0:
            continue
        sA, sB = rec[A["sid"]], rec[B["sid"]]
        d = (sA[I] - sB[I])[:, None] - (sA[J] - sB[J])[None, :]  # cos(i,A)+cos(j,B)-cos(i,B)-cos(j,A)
        pair_scores.append(((d > 0) + 0.5 * (d == 0)).mean())
    return float(np.mean(aucs)), float(np.mean(pair_scores)), len(aucs), len(pair_scores), float(np.mean(late))


T3_FOLDS = [("2025-05-16", "2025-03-31", "2025-09-30"), ("2025-09-01", "2025-06-30", "2025-12-31")]


def test3(score, q0, q2):
    Y0, Y2 = held(q0), held(q2)
    est = np.array([s == "established" for s in C.status])
    newh = (~Y0 & Y2)[:, est].sum(0)
    keep = np.where(est)[0][newh >= 3]
    pop = Y0[:, keep].sum(0)
    grp = pd.qcut(pd.Series(pop).rank(method="first"), 4, labels=False).to_numpy()
    f = filers(q2)
    res = []
    for m in np.where(f)[0]:
        ga = []
        for g in range(4):
            cols = keep[(grp == g) & ~Y0[m, keep]]
            if len(cols) < 3:
                continue
            y = Y2[m, cols]
            if y.all() or not y.any():
                continue
            ga.append(roc_auc_score(y, score[m, cols]))
        if ga:
            res.append(np.mean(ga))
    return float(np.mean(res)), len(res)


def evaluate(fit, verbose=True):
    """fit(snapshot_date) -> score matrix."""
    targets = ipo_targets()
    by_refit = {r: fit(r) for r in REFITS}
    t1, t2, n1, n2, t1late = test12(by_refit, targets)
    t3 = [test3(fit(sd), q0, q2)[0] for sd, q0, q2 in T3_FOLDS]
    out = dict(T1=round(t1, 4), T1late=round(t1late, 4), T2=round(t2, 4), T3a=round(t3[0], 4), T3b=round(t3[1], 4),
               n_listings=n1, n_pairs=n2)
    if verbose:
        print(out)
    return out


def visible(snapshot):
    """Holdings public strictly before snapshot."""
    return H[H.filing_date < snapshot]


if __name__ == "__main__":
    for t in ipo_targets():
        print(t["sid"], t["tick"], t["q"], int(t["y"][t["f"]].sum()), t["refit"])
