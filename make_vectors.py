"""make_vectors.py: build stocks.csv and managers.csv offline from data/ and external.parquet.

Usage (from the repository root, with data/ beside this file):  python make_vectors.py
Needs numpy, pandas, pyarrow and torch (CPU). No network access. Every random draw is seeded,
training runs single-threaded in float64, so reruns agree far inside 1e-5.

Vectors (16 numbers each; the bank scores a pair by their cosine):
  dims 1-15  learned two-tower factors
             investor i : free vector u_i
             stock s    : W x_s + e_s if s has holdings by the cutoff, W x_s if it does not
                          (x_s = whitened text-embedding PCs + SIC division + listing flag + IPO deal size)
  dim 16     reserved "new-listing" axis
             investor i : standardised smoothed log-odds that i holds a recent listing
             stock s    : 1 for 2025-H2 and 2026 listings, 0 for established stocks
"""
import os

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CUTOFF = "2026-03-03"          # holdings with filing_date <= 2026-03-02, i.e. < 2026-03-03
K_LEARNED = 15
CFG = dict(n_pc=24, decay=0.5, steps=600, lr=0.05, lam_cold=1.0, l2_W=1e-2, l2_e=1e-2,
           pos_w=3.0, tau0=5.0, gamma=1.0, delta=1.0, prior=1.0, seed=0)


# ---------------------------------------------------------------- content features
def division(sic):
    x = int(str(sic).zfill(4)[:2])
    for lo, hi, d in [(1, 9, "A"), (10, 14, "B"), (15, 17, "C"), (20, 39, "D"), (40, 49, "E"),
                      (50, 51, "F"), (52, 59, "G"), (60, 67, "H"), (70, 89, "I"), (90, 99, "J")]:
        if lo <= x <= hi:
            return d
    return "Z"


def content_matrix(comp, ext, n_pc):
    """Intercept, whitened PCs of the bge-base text embedding, SIC-division one-hots, listing flag, deal size.
    The PCA basis is fit on the established stocks' 10-K/20-F texts only (all filed before 2025-07-01)."""
    E = ext[[f"bge_{j}" for j in range(768)]].to_numpy(np.float64)
    est = (comp.status == "established").to_numpy()
    mu = E[est].mean(0)
    _, s, vt = np.linalg.svd(E[est] - mu, full_matrices=False)
    vt = vt[:n_pc] * np.sign(vt[:n_pc][np.arange(n_pc), np.abs(vt[:n_pc]).argmax(1)])[:, None]  # fixed signs
    P = (E - mu) @ vt.T / s[:n_pc] * np.sqrt(est.sum())
    divs = ext.sic.map(division)
    D = np.stack([(divs == d).to_numpy(float) for d in sorted(divs.unique())], 1)
    # IPO deal size from the prospectus cover, on a fixed log scale (no fitting, so no look-ahead):
    # 0 at ~$316m, +-1 per half-decade, capped at +-3; established stocks 0, unparsed listings flagged.
    deal = ext.deal_musd.to_numpy(np.float64)
    miss = ~est & np.isnan(deal)
    zd = np.where(est | miss, 0.0, np.clip((np.log10(np.where(np.isnan(deal), 1, deal)) - 2.5) / 0.5, -3, 3))
    return np.hstack([np.ones((len(comp), 1)), P, D, (~est).astype(float)[:, None], zd[:, None], miss[:, None]])


# ---------------------------------------------------------------- targets
def targets(H, F, comp, mids, sids, snapshot, decay):
    """Y: soft labels (1 for the latest visible report, decay**age for earlier ones).
    O: observed pairs (investor filed, stock already listed at that quarter-end)."""
    mi = {m: k for k, m in enumerate(mids)}
    si = {s: k for k, s in enumerate(sids)}
    Fv = F[F.filing_date < snapshot]
    Hv = H[H.filing_date < snapshot]
    Y = np.zeros((len(mids), len(sids)))
    O = np.zeros_like(Y, dtype=bool)
    listing = comp.listing_date.fillna("1900-01-01").to_numpy()
    byq = {k: g.stock_id.map(si).to_numpy() for k, g in Hv.groupby(["manager_id", "quarter_end"])}
    for m, g in Fv.groupby("manager_id"):
        i = mi[m]
        for age, q in enumerate(sorted(g.quarter_end, reverse=True)):
            O[i] |= listing <= q
            idx = byq.get((m, q), np.array([], int))
            Y[i, idx] = np.maximum(Y[i, idx], decay ** age)
    return Y, O


def ipo_propensity(H, F, comp, mids, snapshot, prior):
    """Standardised smoothed log-odds of holding a listing the investor could have reported."""
    Hv = H[H.filing_date < snapshot]
    Fv = F[F.filing_date < snapshot]
    ipo = comp[comp.status != "established"]
    held = set(zip(Hv.manager_id, Hv.stock_id))
    last = Fv.groupby("manager_id").quarter_end.max()
    n_av = np.zeros(len(mids))
    n_h = np.zeros(len(mids))
    for k, m in enumerate(mids):
        if m not in last.index:
            continue
        for s, ld in zip(ipo.stock_id, ipo.listing_date):
            if ld <= last[m]:
                n_av[k] += 1
                n_h[k] += (m, s) in held
    if n_av.sum() == 0:            # no listing visible yet (early backtest snapshots)
        return np.zeros(len(mids))
    base = n_h.sum() / n_av.sum()
    p = (n_h + prior * base) / (n_av + prior)
    z = np.log(p / (1 - p))
    return (z - z.mean()) / z.std()


# ---------------------------------------------------------------- model
def fit(X, Y, O, warm, k, steps, lr, lam_cold, l2_W, l2_e, pos_w, tau0, seed):
    """Minimise  sum w_is BCE(y_is, sigma(tau cos(u_i, Wx_s + e_s) + b))
               + lam_cold sum w_is BCE(y_is, sigma(tau cos(u_i, Wx_s) + b))
               + l2_W ||W||^2 + l2_e ||E||^2 / S    (w_is: pos_w on positives, 0 on unobserved)."""
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rs = np.random.RandomState(seed)
    M, S = Y.shape
    t = lambda a: torch.tensor(a, dtype=torch.float64)
    Xt, Yt = t(X), t(Y)
    Wt = t(O * (1 + (pos_w - 1) * (Y > 0)))
    Wt = Wt / Wt.sum()
    wm = t(warm.astype(float))[:, None]
    U = torch.nn.Parameter(t(0.1 * rs.randn(M, k)))
    W = torch.nn.Parameter(t(0.1 * rs.randn(X.shape[1], k)))
    E = torch.nn.Parameter(t(0.1 * rs.randn(S, k)))
    b = torch.nn.Parameter(t(np.zeros(1)))
    lt = torch.nn.Parameter(t(np.log(tau0)))
    opt = torch.optim.Adam([U, W, E, b, lt], lr=lr)
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def cos(A, B):
        A = A / (A.norm(dim=1, keepdim=True) + 1e-9)
        B = B / (B.norm(dim=1, keepdim=True) + 1e-9)
        return A @ B.T

    for _ in range(steps):
        opt.zero_grad()
        Vc = Xt @ W
        Vw = Vc + E * wm
        tau = lt.exp()
        loss = (Wt * bce(tau * cos(U, Vw) + b, Yt, reduction="none")).sum() \
            + lam_cold * (Wt * bce(tau * cos(U, Vc) + b, Yt, reduction="none")).sum() \
            + l2_W * (W ** 2).sum() + l2_e * (E ** 2).sum() / S
        loss.backward()
        opt.step()
    with torch.no_grad():
        V = Xt @ W + E * wm
    return U.detach().numpy(), V.numpy()


def build(data_dir, ext_path, snapshot=CUTOFF, cfg=CFG):
    H = pd.read_csv(os.path.join(data_dir, "holdings.csv"), dtype={"manager_id": str, "stock_id": str})
    F = pd.read_csv(os.path.join(data_dir, "filings.csv"), dtype=str)
    comp = pd.read_csv(os.path.join(data_dir, "companies.csv"), dtype=str)
    mgr = pd.read_csv(os.path.join(data_dir, "manager_info.csv"), dtype=str)
    mids, sids = mgr.manager_id.tolist(), comp.stock_id.tolist()
    ext = pd.read_parquet(ext_path).set_index("stock_id").loc[sids].reset_index()

    X = content_matrix(comp, ext, cfg["n_pc"])
    Y, O = targets(H, F, comp, mids, sids, snapshot, cfg["decay"])
    warm = O.any(0)                                   # stocks with holdings data by the snapshot
    U, V = fit(X, Y, O, warm, K_LEARNED, cfg["steps"], cfg["lr"], cfg["lam_cold"], cfg["l2_W"],
               cfg["l2_e"], cfg["pos_w"], cfg["tau0"], cfg["seed"])
    z = ipo_propensity(H, F, comp, mids, snapshot, cfg["prior"])
    listing = (comp.status != "established").to_numpy()
    U = np.c_[U / np.linalg.norm(U, axis=1, keepdims=True), cfg["gamma"] * z]
    V = np.c_[V / np.linalg.norm(V, axis=1, keepdims=True), cfg["delta"] * listing]
    return mids, U, sids, V


def main():
    mids, U, sids, V = build(os.path.join(HERE, "data"), os.path.join(HERE, "external.parquet"))
    cols = [f"d{j}" for j in range(1, 17)]
    s = pd.DataFrame(V, columns=cols)
    s.insert(0, "stock_id", sids)
    m = pd.DataFrame(U, columns=cols)
    m.insert(0, "manager_id", mids)
    s.to_csv(os.path.join(HERE, "stocks.csv"), index=False, float_format="%.10f")
    m.to_csv(os.path.join(HERE, "managers.csv"), index=False, float_format="%.10f")
    print(f"wrote stocks.csv {s.shape} and managers.csv {m.shape}")


if __name__ == "__main__":
    main()
