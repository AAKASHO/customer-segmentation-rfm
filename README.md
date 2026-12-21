# Customer Segmentation (RFM + k-means)

Segments customers by Recency (days since last order), Frequency (orders) and Monetary value (total spend), then profiles each segment.

> **Data note:** the data is **synthetic**: 8,000 customers generated from 4 hidden behaviour groups (`segment.py`). The clustering never sees the group labels; they are used afterwards only as a sanity check.

## Run
```bash
pip install -r requirements.txt
python segment.py   # saves customers.csv, choose_k.png, segments.png and prints segment profiles
```

## Results (see `results.txt`)
| Segment | Customers | Avg recency (days) | Avg orders | Avg spend (INR) | Share of revenue |
|---|---|---|---|---|---|
| Champions | 985 | 12 | 27.4 | 48,827 | 64.9% |
| Regulars | 2,667 | 35 | 10.9 | 7,578 | 27.3% |
| At risk / occasional | 2,282 | 103 | 4.3 | 1,938 | 6.0% |
| Lapsed | 2,066 | 210 | 1.7 | 655 | 1.8% |

- About 12% of customers bring about 65% of revenue, so retaining Champions is the top priority.
- Suggested actions: reward Champions, upsell Regulars, nudge the at-risk group with offers, run a win-back campaign for Lapsed.
- The 4 clusters recover the hidden groups well (see the cross-tab in `results.txt`); the occasional and lapsed groups overlap most.
- **Choosing k:** silhouette score is highest at k=2 (0.56, active vs inactive) but too coarse to act on. k=4 (silhouette 0.47) was chosen for business usefulness.
