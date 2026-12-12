"""Shopper Spectrum - Streamlit app.   Run:  streamlit run app.py
Requires the files created by shopper_spectrum.py in ./models"""
import pickle

import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Shopper Spectrum", page_icon="🛒", layout="centered")


@st.cache_resource
def load_models():
    with open("models/kmeans_model.pkl", "rb") as f: kmeans = pickle.load(f)
    with open("models/scaler.pkl", "rb") as f: scaler = pickle.load(f)
    with open("models/cluster_labels.pkl", "rb") as f: labels = pickle.load(f)
    similarity = pd.read_pickle("models/product_similarity.pkl")
    return kmeans, scaler, labels, similarity


try:
    kmeans, scaler, cluster_labels, similarity = load_models()
except FileNotFoundError:
    st.error("Model files not found. Run `python shopper_spectrum.py --data <csv>` first.")
    st.stop()

SEGMENT_INFO = {
    "High-Value": ("🌟", "Recent, frequent, big spenders. Reward and retain them."),
    "Regular": ("🙂", "Steady purchasers. Nudge them with upsell and loyalty offers."),
    "Occasional": ("🕒", "Rare, low-spend purchases. Engage with promotions."),
    "At-Risk": ("⚠️", "Haven't purchased in a long time. Run win-back campaigns."),
}

st.title("🛒 Shopper Spectrum")
tab1, tab2 = st.tabs(["Product Recommendation", "Customer Segmentation"])

# ---- Module 1: product recommendation --------------------------------------
with tab1:
    st.subheader("Find similar products")
    name = st.text_input("Product name", placeholder="e.g. WHITE HANGING HEART T-LIGHT HOLDER")
    if st.button("Get Recommendations"):
        q = name.strip().upper()
        if not q:
            st.warning("Please enter a product name.")
        else:
            match = q if q in similarity.index else next((p for p in similarity.index if q in p), None)
            if match is None:
                st.error("Product not found. Try a different or shorter name.")
            else:
                if match != q:
                    st.info(f"Showing results for closest match: **{match}**")
                recs = similarity[match].drop(match).nlargest(5)
                st.success("Customers who bought this also bought:")
                for i, (prod, score) in enumerate(recs.items(), 1):
                    st.markdown(f"**{i}. {prod}**  \nSimilarity: `{score:.2f}`")

# ---- Module 2: customer segmentation ---------------------------------------
with tab2:
    st.subheader("Predict customer segment")
    c1, c2, c3 = st.columns(3)
    recency = c1.number_input("Recency (days)", min_value=0, value=30, step=1)
    frequency = c2.number_input("Frequency (purchases)", min_value=1, value=5, step=1)
    monetary = c3.number_input("Monetary (total spend)", min_value=0.0, value=500.0, step=50.0)
    if st.button("Predict Cluster"):
        x = scaler.transform(np.log1p(pd.DataFrame([[recency, frequency, monetary]],
                                                   columns=["Recency", "Frequency", "Monetary"])))
        seg = cluster_labels[int(kmeans.predict(x)[0])]
        icon, tip = SEGMENT_INFO.get(seg, ("👤", ""))
        st.success(f"{icon} Segment: **{seg}**")
        st.caption(tip)
