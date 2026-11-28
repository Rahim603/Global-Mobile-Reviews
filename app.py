import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

# ---------------------------------------------------------
# PAGE CONFIGURATION
# ---------------------------------------------------------
st.set_page_config(
    page_title="MobileMatch | Recommendation Studio",
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ---------------------------------------------------------
# CUSTOM STYLING
# ---------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: linear-gradient(135deg, #f6f7ff 0%, #eef5ff 55%, #f8f0ff 100%); }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; max-width: 1500px; }
.hero {
    padding: 28px 32px; border-radius: 22px; color: white;
    background: linear-gradient(115deg, #3925a7 0%, #6254e8 48%, #b44ce2 100%);
    box-shadow: 0 12px 35px rgba(77, 62, 190, .22); margin-bottom: 22px;
}
.hero h1 { font-size: 2.25rem; margin: 0; font-weight: 800; color: white; }
.hero p { margin: 8px 0 0 0; color: #eeeaff; font-size: 1rem; }
.metric-card {
    background: white; padding: 18px 20px; border-radius: 18px;
    border: 1px solid #e7e8fb; box-shadow: 0 5px 18px rgba(42,45,100,.06);
}
.metric-label { color: #74789a; font-size: .83rem; font-weight: 600; }
.metric-value { color: #29245f; font-size: 1.7rem; font-weight: 800; margin-top: 4px; }
.phone-card {
    background: white; border: 1px solid #e8e8f6; border-radius: 18px;
    padding: 17px; height: 100%; box-shadow: 0 5px 18px rgba(42,45,100,.06);
}
.phone-brand { color: #7165d9; font-weight: 700; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em; }
.phone-name { color: #25234d; font-size: 1.12rem; font-weight: 800; margin: 5px 0; }
.phone-price { color: #3925a7; font-size: 1.3rem; font-weight: 800; }
.small-muted { color: #777b98; font-size: .83rem; }
.section-title { color: #29245f; font-weight: 800; margin: 12px 0 5px; }
div[data-testid="stMetric"] {
    background: white; padding: 15px 18px; border-radius: 16px;
    border: 1px solid #e7e8fb; box-shadow: 0 5px 18px rgba(42,45,100,.05);
}
.stButton > button {
    border-radius: 12px; border: 0; font-weight: 700;
    background: linear-gradient(100deg, #5546cf, #a34bd8); color: white;
}
.stButton > button:hover { color: white; border: 0; filter: brightness(1.08); }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# LOAD PROJECT OUTPUT FILES
# Place these files inside the model_files folder.
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "model_files")

@st.cache_data
def load_products(path):
    return pd.read_csv(path)

@st.cache_data
def load_reviews(path):
    return pd.read_csv(path)

@st.cache_resource
def load_similarity(path):
    with open(path, "rb") as f:
        return pickle.load(f)

required_files = {
    "Product data": os.path.join(MODEL_DIR, "product_data.csv"),
    "Similarity matrix": os.path.join(MODEL_DIR, "similarity_matrix.pkl"),
}
missing = [name for name, path in required_files.items() if not os.path.exists(path)]

if missing:
    st.error("Some model files are missing: " + ", ".join(missing))
    st.markdown("""
    **Expected project structure**
    ```text
    Project 4-Mobile recommendation/
    ├── app.py
    └── model_files/
        ├── product_data.csv
        ├── similarity_matrix.pkl
        └── mobile_clustered.csv   (optional, for analytics)
    ```
    Run the model-saving cells in your notebook first, then place `app.py` beside `model_files`.
    """)
    st.stop()

try:
    products = load_products(required_files["Product data"])
    similarity = load_similarity(required_files["Similarity matrix"])
    reviews_path = os.path.join(MODEL_DIR, "mobile_clustered.csv")
    reviews = load_reviews(reviews_path) if os.path.exists(reviews_path) else None
except Exception as exc:
    st.error(f"Could not load project files: {exc}")
    st.stop()

# Keep similarity-matrix positions aligned with product_data.csv row order.
if len(products) != similarity.shape[0] or similarity.shape[0] != similarity.shape[1]:
    st.error("The similarity matrix dimensions do not match product_data.csv. Re-run the recommendation model export cells.")
    st.stop()

# ---------------------------------------------------------
# HEADER + SIDEBAR NAVIGATION
# ---------------------------------------------------------
st.markdown("""
<div class="hero">
  <h1>📱 MobileMatch</h1>
  <p>Discover your next smartphone with data-driven recommendations.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## ✨ MobileMatch")
    st.caption("Recommendation & customer insights")
    page = st.radio("Navigate", ["🏠 Recommendation Studio", "📊 Analytics Dashboard", "ℹ️ About Project"])
    st.divider()
    st.markdown("**Recommendation engine**")
    st.caption("Hybrid product similarity using price, ratings, review behaviour and brand signals.")
    st.markdown("**Dataset**")
    st.caption(f"{len(products):,} mobile models in product catalogue")
    if reviews is not None:
        st.caption(f"{len(reviews):,} customer review records")

# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
def money(value):
    return f"${float(value):,.0f}"

def get_recommendations(selected_index, count=5, brand_filter=None, min_price=None, max_price=None):
    scores = np.asarray(similarity[selected_index]).astype(float)
    ranked = np.argsort(scores)[::-1]
    ranked = [int(i) for i in ranked if int(i) != int(selected_index)]
    results = products.iloc[ranked].copy()
    results["similarity_score"] = [float(scores[i]) for i in ranked]
    if brand_filter and brand_filter != "All brands":
        results = results[results["brand"] == brand_filter]
    if min_price is not None:
        results = results[results["usd_price"] >= min_price]
    if max_price is not None:
        results = results[results["usd_price"] <= max_price]
    return results.head(count)

def phone_card(row, score=None):
    score_html = f'<div class="small-muted">Similarity match: <b>{score:.1%}</b></div>' if score is not None else ""
    st.markdown(f"""
    <div class="phone-card">
      <div class="phone-brand">{row['brand']}</div>
      <div class="phone-name">{row['model']}</div>
      <div class="phone-price">{money(row['usd_price'])}</div>
      <div class="small-muted">Average rating: ⭐ {float(row['avg_rating']):.2f}/5</div>
      <div class="small-muted">Reviews: {int(row['num_reviews']):,}</div>
      {score_html}
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------
# PAGE 1: RECOMMENDATION STUDIO
# ---------------------------------------------------------
if page == "🏠 Recommendation Studio":
    st.markdown("### 🎯 Find a phone that matches your choice")
    st.write("Choose a mobile model and set your preferences. MobileMatch will find similar devices using your trained similarity matrix.")

    col1, col2, col3 = st.columns([1.25, 1, 1])
    with col1:
        brand_options = ["All brands"] + sorted(products["brand"].dropna().unique().tolist())
        chosen_brand = st.selectbox("Filter starting phone by brand", brand_options)
    available = products if chosen_brand == "All brands" else products[products["brand"] == chosen_brand]
    with col2:
        selected_model = st.selectbox("Choose a mobile model", available["model"].tolist())
    with col3:
        recommendation_count = st.select_slider("Number of recommendations", options=[3, 4, 5, 6, 8], value=5)

    selected_row = products[products["model"] == selected_model].iloc[0]
    selected_index = int(products.index[products["model"] == selected_model][0])

    st.markdown("#### Your selected smartphone")
    a, b, c, d = st.columns(4)
    a.metric("Brand", selected_row["brand"])
    b.metric("Model", selected_row["model"])
    c.metric("Price", money(selected_row["usd_price"]))
    d.metric("Average rating", f"⭐ {selected_row['avg_rating']:.2f}/5")

    st.divider()
    st.markdown("### 💜 Recommended for you")
    left, right = st.columns([1, 1])
    with left:
        max_budget = st.slider(
            "Maximum recommendation price (USD)",
            min_value=180, max_value=1500, value=1500, step=25
        )
    with right:
        rec_brand = st.selectbox("Recommendation brand preference", ["All brands"] + sorted(products["brand"].dropna().unique().tolist()))

    recs = get_recommendations(
        selected_index,
        count=recommendation_count,
        brand_filter=rec_brand,
        min_price=180,
        max_price=max_budget
    )
    if recs.empty:
        st.warning("No similar phones match these filters. Increase your budget or select All brands.")
    else:
        cards = st.columns(3)
        for pos, (_, row) in enumerate(recs.iterrows()):
            with cards[pos % 3]:
                phone_card(row, float(row["similarity_score"]))
                st.write("")

    with st.expander("How are recommendations generated?"):
        st.write(
            "The notebook creates a product profile for each brand/model, scales the selected product and review features, "
            "and calculates cosine similarity. The app ranks other phones by their similarity score. "
            "This is a product-similarity recommender, not a live inventory or real-time price service."
        )

# ---------------------------------------------------------
# PAGE 2: ANALYTICS DASHBOARD
# ---------------------------------------------------------
elif page == "📊 Analytics Dashboard":
    st.markdown("### 📊 Mobile market & customer insights")
    if reviews is None:
        st.warning("The optional file model_files/mobile_clustered.csv is missing. Recommendation Studio will still work. Re-run the notebook export cell to enable this dashboard.")
    else:
        total_reviews = len(reviews)
        avg_rating = reviews["rating"].mean()
        avg_price = reviews["price_usd"].mean()
        total_models = reviews["model"].nunique()
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Customer reviews", f"{total_reviews:,}")
        k2.metric("Average rating", f"{avg_rating:.2f}/5")
        k3.metric("Average price", money(avg_price))
        k4.metric("Mobile models", f"{total_models}")

        st.divider()
        left, right = st.columns(2)
        with left:
            st.markdown("#### Brand review volume")
            brand_counts = reviews["brand"].value_counts().rename_axis("Brand").reset_index(name="Reviews")
            fig = px.bar(brand_counts, x="Brand", y="Reviews", color="Brand",
                         color_discrete_sequence=px.colors.qualitative.Bold)
            fig.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Customer sentiment distribution")
            if "sentiment" in reviews.columns:
                sent = reviews["sentiment"].value_counts().rename_axis("Sentiment").reset_index(name="Reviews")
                fig = px.pie(sent, names="Sentiment", values="Reviews", hole=.52,
                             color="Sentiment",
                             color_discrete_map={"Positive":"#22c55e","Neutral":"#f59e0b","Negative":"#ef4444"})
                fig.update_layout(paper_bgcolor="rgba(0,0,0,0)")
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("Sentiment column not found in the review export.")

        left, right = st.columns(2)
        with left:
            st.markdown("#### Average price by brand")
            price_brand = reviews.groupby("brand", as_index=False)["price_usd"].mean().sort_values("price_usd", ascending=False)
            fig = px.bar(price_brand, x="brand", y="price_usd", color="brand",
                         color_discrete_sequence=px.colors.qualitative.Pastel)
            fig.update_layout(showlegend=False, xaxis_title="Brand", yaxis_title="Average price (USD)",
                              plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("#### Customer rating distribution")
            rating_counts = reviews["rating"].value_counts().sort_index().rename_axis("Rating").reset_index(name="Reviews")
            fig = px.bar(rating_counts, x="Rating", y="Reviews", color="Rating",
                         color_continuous_scale="Purples")
            fig.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

        if "cluster" in reviews.columns:
            st.markdown("#### Customer segments from K-Means")
            cluster_summary = reviews.groupby("cluster").agg(
                customers=("cluster", "size"),
                average_rating=("rating", "mean"),
                average_price=("price_usd", "mean")
            ).reset_index()
            cluster_summary["Segment"] = cluster_summary["cluster"].map({0: "Cluster 0 – lower rating segment", 1: "Cluster 1 – higher rating segment"})
            st.dataframe(cluster_summary[["Segment", "customers", "average_rating", "average_price"]].round(2),
                         use_container_width=True, hide_index=True)
            fig = px.bar(cluster_summary, x="Segment", y="customers", color="Segment",
                         color_discrete_sequence=["#8067e8", "#22b8a7"])
            fig.update_layout(showlegend=False, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)

# ---------------------------------------------------------
# PAGE 3: ABOUT
# ---------------------------------------------------------
else:
    st.markdown("### ℹ️ About this project")
    st.markdown("""
    **MobileMatch – Mobile Recommendation System** is a machine-learning project built from mobile customer review data.

    **Machine-learning methods**
    - **K-Means clustering:** segments customer reviews into two groups.
    - **StandardScaler:** scales selected clustering and product features.
    - **Elbow method:** used during model exploration to choose the cluster count.
    - **Cosine similarity:** ranks mobile products by similarity.
    - **Hybrid product signals:** price, average rating, sub-ratings, review volume, helpful votes,
      positive-review signal, verified-purchase rate and brand indicators.

    **Notebook results**
    - 47,550 customer review records after preprocessing.
    - 22 mobile models across 7 brands.
    - Cluster 0: 22,017 records, average rating about 2.07.
    - Cluster 1: 25,533 records, average rating about 4.01.

    **Important:** The recommendations are based on the saved notebook model outputs. Prices and product data are from your dataset and are not live market prices.
    """)
    st.info("Project output files are loaded locally from the model_files folder. No customer data is sent to an external recommendation API.")

st.markdown("---")
st.markdown("<div style='text-align:center;color:#777b98;font-size:.82rem;'>MobileMatch • Machine Learning Recommendation System • Built with Streamlit</div>", unsafe_allow_html=True)
