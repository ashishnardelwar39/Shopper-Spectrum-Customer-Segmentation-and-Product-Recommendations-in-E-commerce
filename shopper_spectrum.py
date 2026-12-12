"""
Shopper Spectrum: Customer Segmentation & Product Recommendations in E-Commerce
==============================================================================
Run:   python shopper_spectrum.py --data online_retail.csv
Also works as a notebook: each "# %%" block is a cell in VS Code / Jupytext / Spyder.

Outputs
  figures/*.png          all EDA + clustering charts
  models/*.pkl           files used by the Streamlit app (app.py)
"""

# %% ---------------------------------------------------------------------------
# Imports & configuration
# ------------------------------------------------------------------------------
import argparse
import os
import pickle
import warnings

import matplotlib
matplotlib.use("Agg")           # remove this line if you run inside Jupyter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42

parser = argparse.ArgumentParser()
parser.add_argument("--data", default="online_retail.csv", help="path to dataset CSV")
parser.add_argument("--k", type=int, default=4, help="number of clusters (4 = High-Value/Regular/Occasional/At-Risk)")
parser.add_argument("--max-products", type=int, default=3000,
                    help="keep the N most-purchased products for the similarity matrix")
args, _ = parser.parse_known_args()   # parse_known_args keeps notebooks happy

FIG_DIR, MODEL_DIR = "figures", "models"
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"{FIG_DIR}/{name}.png", dpi=130)
    plt.close()


# %% ---------------------------------------------------------------------------
# STEP 1: Dataset collection & understanding
# ------------------------------------------------------------------------------
# Dataset: the Online Retail transaction data from the project brief.
try:
    df = pd.read_csv(args.data, encoding="utf-8")
except UnicodeDecodeError:           # the original UCI file is latin-1 encoded
    df = pd.read_csv(args.data, encoding="latin-1")

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
df["InvoiceNo"] = df["InvoiceNo"].astype(str)

print("Shape:", df.shape)
print("\nColumn types:\n", df.dtypes)
print("\nHead:\n", df.head())
print("\nMissing values:\n", df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())
print("Cancelled invoices (start with 'C'):", df["InvoiceNo"].str.startswith("C").sum())
print("Quantity <= 0:", (df["Quantity"] <= 0).sum(), "| UnitPrice <= 0:", (df["UnitPrice"] <= 0).sum())
print("\nSummary stats:\n", df[["Quantity", "UnitPrice"]].describe())

# %% ---------------------------------------------------------------------------
# STEP 2: Data preprocessing
# ------------------------------------------------------------------------------
n0 = len(df)
df = df.dropna(subset=["CustomerID"])                              # 1) missing CustomerID
df = df[~df["InvoiceNo"].str.startswith("C")]                      # 2) cancelled invoices
df = df[(df["Quantity"] > 0) & (df["UnitPrice"] > 0)]             # 3) bad qty / price
df = df.drop_duplicates()                                          # exact duplicate rows
df = df.dropna(subset=["Description"])
df["Description"] = df["Description"].str.strip().str.upper()
df["CustomerID"] = df["CustomerID"].astype(float).astype(int)
df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]
print(f"Rows: {n0:,} -> {len(df):,} after cleaning")

# %% ---------------------------------------------------------------------------
# STEP 3: Exploratory Data Analysis
# ------------------------------------------------------------------------------
# 3.1 Transaction volume by country
plt.figure(figsize=(9, 5))
df.groupby("Country")["InvoiceNo"].nunique().sort_values(ascending=False).head(10)[::-1].plot.barh(color="steelblue")
plt.title("Top 10 countries by number of transactions"); plt.xlabel("Transactions")
save_fig("eda_01_country_volume")

# 3.2 Top-selling products
plt.figure(figsize=(9, 6))
df.groupby("Description")["Quantity"].sum().sort_values(ascending=False).head(10)[::-1].plot.barh(color="darkorange")
plt.title("Top 10 products by quantity sold"); plt.xlabel("Units sold")
save_fig("eda_02_top_products")

# 3.3 Purchase trend over time
monthly = df.set_index("InvoiceDate").resample("MS").agg(
    Revenue=("TotalAmount", "sum"), Transactions=("InvoiceNo", "nunique"))
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
monthly["Revenue"].plot(ax=ax[0], marker="o"); ax[0].set_title("Monthly revenue")
monthly["Transactions"].plot(ax=ax[1], marker="o", color="green"); ax[1].set_title("Monthly transactions")
save_fig("eda_03_time_trend")

# 3.4 Monetary distribution per transaction (invoice) and per customer
invoice_value = df.groupby("InvoiceNo")["TotalAmount"].sum()
customer_value = df.groupby("CustomerID")["TotalAmount"].sum()
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
sns.histplot(np.log10(invoice_value), bins=50, ax=ax[0]); ax[0].set_title("Invoice value (log10)")
sns.histplot(np.log10(customer_value), bins=50, ax=ax[1], color="purple"); ax[1].set_title("Customer total spend (log10)")
save_fig("eda_04_monetary_distribution")

# %% ---------------------------------------------------------------------------
# STEP 4: Clustering methodology
# ------------------------------------------------------------------------------
# 4.1 Feature engineering: RFM
snapshot = df["InvoiceDate"].max()
rfm = df.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (snapshot - x.max()).days),   # days since last purchase
    Frequency=("InvoiceNo", "nunique"),                             # number of transactions
    Monetary=("TotalAmount", "sum"),                                # total spend
)
print(rfm.describe())

# RFM distributions
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a, c in zip(ax, rfm.columns):
    sns.histplot(rfm[c], bins=50, ax=a); a.set_title(f"{c} distribution")
save_fig("eda_05_rfm_distributions")

# 4.2 Standardise. RFM is heavily right-skewed, so log-transform first, then scale.
#     (app.py applies the exact same two steps to user input.)
rfm_log = np.log1p(rfm)
scaler = StandardScaler()
X = scaler.fit_transform(rfm_log)

# 4.3 / 4.4 Choose k with the Elbow method + Silhouette score
ks = range(2, 11)
inertias, sils = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(X, km.labels_, sample_size=min(5000, len(X)), random_state=RANDOM_STATE))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(list(ks), inertias, "o-"); ax[0].set_title("Elbow curve"); ax[0].set_xlabel("k"); ax[0].set_ylabel("Inertia")
ax[1].plot(list(ks), sils, "o-", color="crimson"); ax[1].set_title("Silhouette score"); ax[1].set_xlabel("k")
save_fig("clustering_01_elbow_silhouette")
print(pd.DataFrame({"k": list(ks), "inertia": inertias, "silhouette": sils}).round(3))
print(f"Best silhouette at k={list(ks)[int(np.argmax(sils))]}; using k={args.k} "
      "(the brief defines four segments).")

# Optional comparison with Hierarchical clustering at the same k
from sklearn.cluster import AgglomerativeClustering
hc_labels = AgglomerativeClustering(n_clusters=args.k).fit_predict(X)
print("Hierarchical silhouette:", round(silhouette_score(X, hc_labels), 3))

# 4.5 Final KMeans
kmeans = KMeans(n_clusters=args.k, n_init=20, random_state=RANDOM_STATE).fit(X)
rfm["Cluster"] = kmeans.labels_
print("KMeans silhouette:", round(silhouette_score(X, kmeans.labels_), 3), "| inertia:", round(kmeans.inertia_, 1))

# 4.6 Label clusters from their average RFM (original units)
profile = rfm.groupby("Cluster").agg(Recency=("Recency", "mean"), Frequency=("Frequency", "mean"),
                                     Monetary=("Monetary", "mean"), Customers=("Recency", "size"))


def label_clusters(profile):
    """Map cluster id -> segment name using the rules in the brief's table."""
    p = profile.copy()
    # value score: rank high on F and M, low on R
    p["score"] = p["Frequency"].rank() + p["Monetary"].rank() + p["Recency"].rank(ascending=False)
    labels, left = {}, list(p.index)
    hv = p.loc[left, "score"].idxmax();            labels[hv] = "High-Value";  left.remove(hv)
    ar = p.loc[left, "Recency"].idxmax();          labels[ar] = "At-Risk";     left.remove(ar)
    if left:
        # of what remains: the stronger F+M group is "Regular", the weaker "Occasional"
        order = (p.loc[left, "Frequency"].rank() + p.loc[left, "Monetary"].rank()).sort_values(ascending=False).index
        for i, c in enumerate(order):
            labels[c] = "Regular" if i == 0 else ("Occasional" if i == len(order) - 1 else f"Regular-{i}")
    return labels


cluster_labels = label_clusters(profile)
profile["Segment"] = profile.index.map(cluster_labels)
rfm["Segment"] = rfm["Cluster"].map(cluster_labels)
print("\nCluster profiles:\n", profile.round(1))

# Cluster profile chart
fig, ax = plt.subplots(1, 3, figsize=(14, 4))
for a, c in zip(ax, ["Recency", "Frequency", "Monetary"]):
    sns.barplot(x=profile["Segment"], y=profile[c], ax=a, palette="viridis")
    a.set_title(f"Average {c}"); a.set_xlabel("")
save_fig("clustering_02_cluster_profiles")

# 4.7 Visualise clusters: 2D (Frequency vs Monetary) and 3D
plt.figure(figsize=(8, 6))
sns.scatterplot(data=rfm, x="Frequency", y="Monetary", hue="Segment", alpha=0.6, s=25)
plt.xscale("log"); plt.yscale("log"); plt.title("Customer segments (log scale)")
save_fig("clustering_03_scatter")

fig = plt.figure(figsize=(9, 7)); ax = fig.add_subplot(111, projection="3d")
for seg, g in rfm.groupby("Segment"):
    ax.scatter(np.log1p(g["Recency"]), np.log1p(g["Frequency"]), np.log1p(g["Monetary"]), s=8, label=seg)
ax.set_xlabel("log Recency"); ax.set_ylabel("log Frequency"); ax.set_zlabel("log Monetary"); ax.legend()
save_fig("clustering_04_3d")

# 4.8 Save the model artefacts for Streamlit
with open(f"{MODEL_DIR}/kmeans_model.pkl", "wb") as f: pickle.dump(kmeans, f)
with open(f"{MODEL_DIR}/scaler.pkl", "wb") as f: pickle.dump(scaler, f)
with open(f"{MODEL_DIR}/cluster_labels.pkl", "wb") as f: pickle.dump(cluster_labels, f)
rfm.to_csv("rfm_segments.csv")

# %% ---------------------------------------------------------------------------
# STEP 5: Item-based collaborative filtering
# ------------------------------------------------------------------------------
# Customer x Product matrix (rows = customers, columns = product descriptions).
top_products = df.groupby("Description")["CustomerID"].nunique().nlargest(args.max_products).index
sub = df[df["Description"].isin(top_products)]
cust_idx = pd.Categorical(sub["CustomerID"]); prod_idx = pd.Categorical(sub["Description"])
mat = sparse.csr_matrix((sub["Quantity"].astype(float), (cust_idx.codes, prod_idx.codes)),
                        shape=(len(cust_idx.categories), len(prod_idx.categories)))
mat.sum_duplicates()
products = list(prod_idx.categories)

# Product x Product cosine similarity (compare columns, so transpose)
similarity = pd.DataFrame(cosine_similarity(mat.T.tocsr()).astype("float32"), index=products, columns=products)
print("Similarity matrix:", similarity.shape)


def recommend(product_name, n=5):
    """Return the n most similar products to product_name (case-insensitive, partial match)."""
    q = product_name.strip().upper()
    if q not in similarity.index:
        hits = [p for p in similarity.index if q in p]
        if not hits:
            return []
        q = hits[0]
    return similarity[q].drop(q).nlargest(n).index.tolist()


demo = products[0]
print(f"\nRecommendations for '{demo}':", recommend(demo))

# Similarity heatmap of the 20 most popular products
top20 = df.groupby("Description")["Quantity"].sum().nlargest(20).index.intersection(similarity.index)
plt.figure(figsize=(11, 9))
sns.heatmap(similarity.loc[top20, top20], cmap="YlGnBu", xticklabels=True, yticklabels=True)
plt.title("Product similarity (top 20 products)")
save_fig("recommendation_heatmap")

similarity.to_pickle(f"{MODEL_DIR}/product_similarity.pkl")
print("\nDone. Figures in ./figures, models in ./models. Now run:  streamlit run app.py")
