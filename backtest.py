"""backtest.py: run make_vectors.build at historical snapshots through harness.py (2025 data only).
Ablations: no text (content = intercept + listing flag), no reserved listing axis, both."""
import os, sys, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import harness as hs, make_vectors as mv
HERE = os.path.dirname(os.path.abspath(__file__))
D, EXT = os.path.join(HERE, "data"), os.path.join(HERE, "external.parquet")

def scorer(text=True, axis=True):
    orig = mv.content_matrix
    def f(sd):
        if not text:
            mv.content_matrix = lambda comp, ext, n_pc: np.c_[np.ones(len(comp)), (comp.status != "established").to_numpy(float)]
        cfg = dict(mv.CFG, gamma=mv.CFG["gamma"] if axis else 0.0)
        _, U, _, V = mv.build(D, EXT, snapshot=sd, cfg=cfg)
        mv.content_matrix = orig
        U = U / np.linalg.norm(U, axis=1, keepdims=True); V = V / np.linalg.norm(V, axis=1, keepdims=True)
        return U @ V.T
    return f

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    print("random     ", hs.evaluate(lambda sd: rng.random((200, 197)), verbose=False))
    for name, kw in [("final      ", {}), ("no text    ", dict(text=False)), ("no axis    ", dict(axis=False)),
                     ("neither    ", dict(text=False, axis=False))]:
        print(name, hs.evaluate(scorer(**kw), verbose=False), flush=True)
