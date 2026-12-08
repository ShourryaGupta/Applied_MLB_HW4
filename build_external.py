"""build_external.py: raw/ (from fetch_edgar.py) -> external.parquet. Needs sentence-transformers.

For each stock: dated filing text -> three best business-description windows (extract.py) ->
each 250-word window embedded locally with BAAI/bge-base-en-v1.5 at the pinned revision ->
unit vectors averaged and renormalised. Writes stock_id, form, filing_date, accession, sic,
deal_musd (listings only), bge_0..bge_767, passage.
"""
import os
import numpy as np
import pandas as pd
import extract as ex

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, REV = "BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7"


def main():
    from sentence_transformers import SentenceTransformer
    raw = os.path.join(HERE, "raw")
    meta = pd.read_csv(os.path.join(raw, "meta.csv"), dtype=str)
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype=str)
    m = comp[["stock_id"]].merge(meta, on="stock_id")
    model = SentenceTransformer(REPO, revision=REV, device="cpu")
    rows, embs = [], []
    for _, r in m.iterrows():
        text = ex.html_text(open(os.path.join(raw, r.stock_id + ".html"), "rb").read())
        p = ex.passage(text)
        w = p.split()
        chunks = [" ".join(w[i:i + 250]) for i in range(0, len(w), 250)]
        e = model.encode(chunks, normalize_embeddings=True, batch_size=8).mean(0)
        embs.append(e / np.linalg.norm(e))
        deal = ex.deal_size(text) if r.form not in ("10-K", "20-F", "40-F") else float("nan")
        rows.append(dict(stock_id=r.stock_id, form=r.form, filing_date=r.filing_date,
                         accession=r.accession, sic=r.sic, deal_musd=deal, passage=p))
    d = pd.DataFrame(rows)
    E = pd.DataFrame(np.array(embs, dtype=np.float32), columns=[f"bge_{j}" for j in range(768)])
    out = pd.concat([d.drop(columns="passage"), E, d[["passage"]]], axis=1)
    out.to_parquet(os.path.join(HERE, "external.parquet"), index=False)
    print("wrote external.parquet", out.shape)


if __name__ == "__main__":
    main()
