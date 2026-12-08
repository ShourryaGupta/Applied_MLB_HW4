# HW4: Who Should Be in the Room — embedding submission

Reproduce the two tables offline:

```
pip install -r requirements.txt      # numpy, pandas, pyarrow, torch (CPU)
# copy the four supplied CSVs into data/ (holdings, filings, manager_info, companies)
python make_vectors.py               # writes stocks.csv and managers.csv (~5 s, deterministic)
python check_tables.py stocks.csv managers.csv
```

| file | role |
|---|---|
| `make_vectors.py` | builds the 16-d vectors from `data/` + `external.parquet`; no network |
| `external.parquet` | the one extra data file: dated EDGAR passage, SIC, accession and bge-base embedding per stock |
| `stocks.csv`, `managers.csv` | the submitted tables |
| `fetch_edgar.py` | downloads the dated filings (uses the SEC User-Agent set in the script) |
| `extract.py`, `build_external.py` | passage extraction and local embedding -> `external.parquet` |
| `harness.py`, `backtest.py` | 2025-only historical versions of Tests 1-3 and the ablations in `design.md` |
| `design.md`, `answers.md` | write-ups (also uploaded to Moodle) |
