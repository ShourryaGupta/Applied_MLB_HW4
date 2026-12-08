# Design

## 1. Data and cutoffs

**Holdings.** All four 2025 quarters, all filed by 27 February 2026. For each investor, its latest report gets label 1 and older reports get 0.5^age. A pair counts only if the investor filed that quarter and the stock was listed. Other pairs are left out, not treated as negatives: holdings are implicit feedback (Hu, Koren & Volinsky, 2008).

**External data.** One dated SEC EDGAR filing per company (`fetch_edgar.py`):
- 2025 and 2026 listings: the last full S-1/F-1 prospectus filed before the listing date (not the 424B4, filed at pricing).
- Established stocks: the last 10-K/20-F filed before 1 July 2025, earlier than every backtest date.
- SIC code: read from that same filing.

`extract.py` keeps the three 250-word windows that read most like a business description. Each is embedded locally with `bge-base-en-v1.5` (given revision) and averaged. Neighbours make sense (MiniMed near Medtronic, Cerebras near NVIDIA). `external.parquet` stores passage, accession, SIC, deal size and embedding, so every input traces to a filing.

## 2. Building the vectors

Each stock's content vector x_s holds an intercept, 24 whitened PCA components of the embedding (fit only on the established 10-Ks, so valid at every backtest date), SIC-division dummies, a new-listing flag and IPO deal size. The finance intuition: a $5B deal like Medline needs big generalist funds, while a $150M biotech is filled by specialists. It is shares offered × price-range midpoint from the prospectus cover (84 of 97 parsed; the rest flagged), on a fixed log scale capped at ± 3, so nothing is fitted on future deals. 

**Dimensions 1–15** come from a two-tower model. Each investor has a free vector u_i. A stock with holdings gets v_s = W x_s + e_s, where e_s is learned from who holds it. A 2026 listing has no holdings, so it only gets W x_s. The loss is weighted binary cross-entropy on τ·cos(u_i, v_s) + b. I add the same loss a second time using W x_s alone for every stock. This forces W to predict holders from the description alone, exactly the new-IPO situation (the idea behind DropoutNet, Volkovs et al., 2017). Positives weigh 3×; L2 penalties; Adam, 600 steps, fixed seed.

**Dimension 16** is kept for IPO appetite. A few funds buy most IPOs and keep doing so: counting an investor's earlier 2025 IPOs gave AUCs of 0.71–0.98 on the six Q4 listings. The learned factors diluted this, so it gets its own axis. Investor i gets z_i, the standardised smoothed log-odds of holding a listing it could have reported. Listings get 1 on this axis and established stocks 0. The first 15 dimensions are normalised first, so for established stocks the axis only rescales an investor's cosines and leaves their order unchanged.

## 3. Testing

`harness.py` copies the tests on 2025 data only:
- **Tests 1–2:** each 2025-H2 listing with at least 3 holders (22 listings, 230 pairs) is scored by a model refit only on filings made before its listing date, PCA and IPO axis included.
- **Test 3:** a model fit after Q1 (or Q2) predicts new holdings two quarters later, like December to June, with the same filter and four popularity groups.

| backtest | T1 (22) | T1 Nov–Dec (6) | T2 | T3 Q1→Q3 | T3 Q2→Q4 |
|---|---|---|---|---|---|
| random | 0.46 | 0.47 | 0.51 ± 0.04* | 0.51 | 0.48 |
| final | **0.64** | 0.85 | **0.63** | 0.61 | **0.64** |
| no prospectus info | 0.53 | 0.86 | 0.46 | 0.61 | 0.62 |
| no IPO axis | 0.63 | 0.82 | 0.65 | 0.61 | 0.64 |

\*Over 30 random draws T2 has SD 0.04, so gaps below about 0.05 are noise.

Test 3 benchmarks: SVD-16 0.615/0.611, item-kNN 0.554/0.559, popularity 0.550/0.534. On Test 1, holding many top stocks scored 0.40: big diversified holders aren't the IPO buyers.

Text is what makes Test 2 work (0.46 to 0.63) and lifts Test 1. The IPO axis helps once IPO history exists, as in 2026 (late-2025 listings: 0.85 vs 0.82), though that column has only six listings. Over four seeds, deal size added about 0.006 to T1 and T2.

Dropped (no gain): text-neighbour averaging, all-mpnet-base-v2, extra IPO loss weight, a 5-seed ensemble, shrinking the IPO axis for large deals.

## 4. Why 15 + 1

SVD with 8 vs 16 factors (0.609/0.597 vs 0.615/0.611) shows little left after about 15 factors for 200 investors, so the last dimension is worth more as IPO appetite. For the text, 8 and 48 PCA components did no better than 24 in the backtest, so I kept 24.

## 5. Limits

Deal size counts only primary shares, so deals with many selling shareholders look smaller than they are. 13F shows quarter-end holdings, not interest.
