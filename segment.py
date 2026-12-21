"""RFM customer segmentation with k-means on a synthetic retail/payments dataset."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

rng = np.random.default_rng(3)
# 1) Synthetic customers drawn from 4 hidden behaviour groups (the model does not see the labels)
groups = {  # name: (share, recency mean days, frequency mean orders, spend mean INR/order)
    "loyal_high_value": (.12, 12, 28, 1800), "regular": (.33, 35, 11, 700),
    "occasional": (.30, 90, 4, 450), "lapsed": (.25, 230, 2, 400)}
rows = []
for g, (share, r, f, s) in groups.items():
    n = int(8000 * share)
    rows.append(pd.DataFrame({"true_group": g,
        "recency_days": np.clip(rng.normal(r, r * .35, n), 1, 365).round(),
        "frequency": np.clip(rng.poisson(f, n), 1, None),
        "avg_order_inr": np.clip(rng.normal(s, s * .3, n), 50, None).round(1)}))
cust = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=0).reset_index(drop=True)
cust["monetary"] = (cust.frequency * cust.avg_order_inr).round(0)
cust.to_csv("customers.csv", index=False)

# 2) Features: log-transform the skewed R/F/M values, then standardise so no feature dominates distances
X = np.log1p(cust[["recency_days", "frequency", "monetary"]])
Xs = StandardScaler().fit_transform(X)

# 3) Choose k with the elbow (inertia) and silhouette score
ks = range(2, 9); inertia, sil = [], []
for k in ks:
    km = KMeans(k, n_init=10, random_state=0).fit(Xs)
    inertia.append(km.inertia_); sil.append(silhouette_score(Xs, km.labels_, sample_size=4000, random_state=0))
print("silhouette by k:", {k: round(s, 3) for k, s in zip(ks, sil)})
# Silhouette alone favours k=2 (active vs inactive), which is too coarse to act on.
# We choose k=4 for business usefulness: still a clear elbow, and four distinct actions (reward, grow, nudge, win back).
best_k = 4
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].plot(list(ks), inertia, marker="o"); ax[0].set(title="Elbow (inertia)", xlabel="k")
ax[1].plot(list(ks), sil, marker="o"); ax[1].set(title="Silhouette score", xlabel="k")
fig.tight_layout(); fig.savefig("choose_k.png", dpi=130)

# 4) Final model, profile each segment and name it from its averages
cust["cluster"] = KMeans(best_k, n_init=10, random_state=0).fit_predict(Xs)
prof = cust.groupby("cluster").agg(customers=("cluster", "size"), recency_days=("recency_days", "mean"),
                                   frequency=("frequency", "mean"), monetary=("monetary", "mean")).round(1)
prof["share_of_revenue_pct"] = (100 * cust.groupby("cluster").monetary.sum() / cust.monetary.sum()).round(1)
print("\n", prof.sort_values("monetary", ascending=False).to_string())
print("\nCluster vs hidden true group (sanity check):\n", pd.crosstab(cust.cluster, cust.true_group).to_string())

fig, ax = plt.subplots(figsize=(7, 5))
sc = ax.scatter(cust.frequency, cust.recency_days, c=cust.cluster, s=6, cmap="viridis", alpha=.6)
ax.set(xlabel="Frequency (orders)", ylabel="Recency (days since last order)", title="Customer segments")
fig.colorbar(sc, label="cluster"); fig.tight_layout(); fig.savefig("segments.png", dpi=130)
