"""fetch_edgar.py: download dated public documents for the 197 stocks from SEC EDGAR.

Rule (all dates strict, so nothing published on or after the decision date is used):
  * IPOs (ipo_2025H2, ipo_2026): last S-1/F-1 (or amendment, or Form 1-A / 10-12B fallback)
    filed BEFORE the listing date whose main document is a full prospectus (>= 400 kB; amendments
    that only add exhibits are skipped in favour of the previous one). The 424B4 final prospectus is filed on/after pricing, so it is excluded.
  * Established stocks: last 10-K / 20-F / 40-F filed BEFORE 2025-07-01, i.e. before the earliest
    simulated decision date used in the 2025 backtests (and well before the 2 March 2026 cutoff).
SIC is read from that same filing's EDGAR index page, so it is the code as of the filing date.

Writes raw/<stock_id>.html and raw/meta.csv. Needs network; make_vectors.py does not.
SEC asks automated requests to carry a User-Agent with a name and email (set in UA below).
"""
import json
import os
import re
import sys
import time

import pandas as pd
import requests

UA = "Shourrya Gupta Shourrya.Gupta.ug24@plaksha.edu.in"  # SEC User-Agent: name + email 
HDR = {"User-Agent": UA, "Accept-Encoding": "gzip, deflate"}
HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "raw")
EST_CUTOFF = "2025-07-01"
IPO_FORMS = ["S-1", "S-1/A", "F-1", "F-1/A", "S-11", "S-11/A"]
IPO_FALLBACK = ["1-A", "1-A/A", "10-12B", "10-12B/A", "20-F", "10-K", "S-4", "S-4/A", "F-4", "F-4/A"]
EST_FORMS = ["10-K", "20-F", "40-F", "10-K405"]

_last = [0.0]


def get(url):
    wait = 0.15 - (time.time() - _last[0])  # stay well below 10 requests per second
    if wait > 0:
        time.sleep(wait)
    for k in range(4):
        r = requests.get(url, headers=HDR, timeout=60)
        _last[0] = time.time()
        if r.status_code == 200:
            return r
        time.sleep(2 * (k + 1))
    r.raise_for_status()


def all_filings(cik):
    d = get(f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json").json()
    frames = [pd.DataFrame(d["filings"]["recent"])]
    for f in d["filings"].get("files", []):
        frames.append(pd.DataFrame(get("https://data.sec.gov/submissions/" + f["name"]).json()))
    df = pd.concat(frames, ignore_index=True)
    return df[["form", "filingDate", "accessionNumber", "primaryDocument"]]


def pick(df, forms, before):
    """Candidate filings of the given forms filed strictly before `before`, newest first."""
    x = df[df.form.isin(forms) & (df.filingDate < before)]
    return x.sort_values(["filingDate"], ascending=False)


MIN_BYTES = 400_000  # an amendment that only adds exhibits is far smaller than a full prospectus


def main():
    os.makedirs(RAW, exist_ok=True)
    comp = pd.read_csv(os.path.join(HERE, "data", "companies.csv"), dtype=str)
    meta_path = os.path.join(RAW, "meta.csv")
    done = pd.read_csv(meta_path, dtype=str) if os.path.exists(meta_path) else pd.DataFrame()
    rows = done.to_dict("records")
    have = set(done.stock_id) if len(done) else set()
    for _, c in comp.iterrows():
        if c.stock_id in have:
            continue
        try:
            fl = all_filings(c.sec_cik)
            if c.status == "established":
                before, forms, fb = EST_CUTOFF, EST_FORMS, []
            else:
                before, forms, fb = c.listing_date, IPO_FORMS, IPO_FALLBACK
            cands = pick(fl, forms, before)
            if cands.empty and fb:
                cands = pick(fl, fb, before)
            f, html = None, None
            for _, cand in cands.iterrows():  # newest filing whose main document is a full prospectus/report
                acc = cand.accessionNumber.replace("-", "")
                base = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc}/"
                html = get(base + cand.primaryDocument).content
                f = cand
                if len(html) >= MIN_BYTES:
                    break
            if f is None:
                print(c.stock_id, c.company_name, "NO FILING", file=sys.stderr)
                rows.append(dict(stock_id=c.stock_id, form="", filing_date="", accession="", doc="", sic=""))
                continue
            acc = f.accessionNumber.replace("-", "")
            base = f"https://www.sec.gov/Archives/edgar/data/{int(c.sec_cik)}/{acc}/"
            idx = get(base + f.accessionNumber + "-index.htm").text
            m = re.search(r"SIC=(\d{3,4})", idx)
            sic = m.group(1) if m else ""
            with open(os.path.join(RAW, c.stock_id + ".html"), "wb") as fh:
                fh.write(html)
            rows.append(dict(stock_id=c.stock_id, form=f.form, filing_date=f.filingDate,
                             accession=f.accessionNumber, doc=f.primaryDocument, sic=sic))
            print(c.stock_id, c.ticker, f.form, f.filingDate, sic, len(html) // 1000, "kB")
        except Exception as e:  # keep going; report at the end
            print(c.stock_id, c.company_name, "ERROR", e, file=sys.stderr)
        pd.DataFrame(rows).to_csv(meta_path, index=False)


if __name__ == "__main__":
    main()
