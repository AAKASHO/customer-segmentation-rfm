# How this project works (for interviews)

1. **RFM**: Recency, Frequency and Monetary are the three classic features for customer value.
2. **Log transform**: spend and frequency are right-skewed; `log1p` stops a few huge customers dominating distances.
3. **StandardScaler**: k-means uses distances, so features must be on the same scale.
4. **k-means**: groups points around k centres by minimising within-cluster squared distance. `n_init=10` reruns from different starts and keeps the best.
5. **Choosing k**: elbow plot (inertia) and silhouette score (how well separated clusters are, from -1 to 1). Silhouette favoured k=2; we picked k=4 for usefulness. Saying this out loud shows judgement.
6. **Profiling**: average R, F, M and revenue share per cluster turn numbers into named segments and actions.
7. **Validation**: the hidden groups let us check the clusters. With real data there are no labels, so you validate with stability across seeds and business sense.

## Questions you may be asked
- *Limits of k-means?* Assumes round clusters of similar size, sensitive to outliers and scaling.
- *Alternatives?* Gaussian mixtures, hierarchical clustering, or scoring RFM quintiles.
