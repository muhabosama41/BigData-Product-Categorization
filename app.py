import json
import os
from pathlib import Path

import pandas as pd
import plotly.express as px
import pyarrow.parquet as pq
import streamlit as st

# -------------------- PAGE --------------------
st.set_page_config(
    page_title="Product Intelligence Dashboard",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "processed_data_test.parquet"
MODEL_PATH = BASE_DIR / "models" / "product_classifier"

# -------------------- STYLE --------------------
st.markdown("""
<style>
.stApp {background: radial-gradient(circle at 10% 0%, #20264a 0, #101321 38%, #0b1020 100%);}
.block-container {padding-top: 1.7rem; padding-bottom: 2rem;}
.hero {padding: 24px 28px; border: 1px solid #39456b; border-radius: 20px;
       background: linear-gradient(115deg,#222b55,#3b1e58 55%,#163c56);}
.hero h1 {font-size: 2.45rem; margin: 0; color: white;}
.hero p {color:#d5def7; margin:8px 0 0 0; font-size:1.05rem;}
div[data-testid="stMetric"] {background:linear-gradient(135deg,#202c50,#392552);
 border:1px solid #52618b; padding:16px; border-radius:16px;}
div[data-testid="stMetricLabel"] {color:#d9e2ff;}
div[data-testid="stMetricValue"] {color:white;}
.stButton>button {border-radius:10px; font-weight:650;}
</style>
""", unsafe_allow_html=True)

# -------------------- DATA --------------------
# cache_resource (not cache_data): with millions of rows, cache_data would copy the
# whole DataFrame on every rerun. The app never modifies `df`, so sharing it is safe.
@st.cache_resource(show_spinner="Loading product dataset...")
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    wanted = ["product_title", "store", "brand", "L0_category", "L1_category",
              "L2_category", "L3_category", "L4_category"]
    available = pq.read_schema(DATA_PATH).names
    data = pd.read_parquet(DATA_PATH, columns=[c for c in wanted if c in available])
    # Repeated labels (categories, brands, stores) as 'category' dtype use far less RAM
    for col in data.columns:
        data[col] = data[col].fillna("Unknown").astype(str)
        if col != "product_title":
            data[col] = data[col].astype("category")
    required = {"product_title", "brand", "L0_category"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")
    return data


def count_values(series, name, top=None):
    """value_counts as a DataFrame, without the empty categories a 'category' dtype keeps."""
    counts = series.value_counts()
    counts = counts[counts > 0]
    if top:
        counts = counts.head(top)
    return counts.rename_axis(name).reset_index(name="Products")


def load_metrics():
    path = BASE_DIR / "models" / "metrics.json"
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}

try:
    df = load_data()
except Exception as exc:
    st.error(f"Could not load the processed dataset: {exc}")
    st.stop()

# -------------------- SPARK MODEL --------------------
@st.cache_resource(show_spinner="Loading trained Spark model (first load may take a moment)...")
def load_spark_model():
    # Set Hadoop paths before creating the Spark session.
    hadoop_home = BASE_DIR / "hadoop-3.5.0" / "hadoop-3.5.0"
    if (hadoop_home / "bin" / "winutils.exe").exists():
        os.environ["HADOOP_HOME"] = str(hadoop_home)
        os.environ["PATH"] = str(hadoop_home / "bin") + os.pathsep + os.environ.get("PATH", "")
    os.environ["PYSPARK_PYTHON"] = str(BASE_DIR / ".venv" / "Scripts" / "python.exe")
    os.environ["PYSPARK_DRIVER_PYTHON"] = os.environ["PYSPARK_PYTHON"]

    from pyspark.sql import SparkSession
    from pyspark.ml import PipelineModel

    spark = (
        SparkSession.builder
        .appName("ProductDashboardPrediction")
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    model = PipelineModel.load(str(MODEL_PATH))
    return spark, model

def predict_product(product_text: str):
    from pyspark.sql import Row
    from pyspark.sql.functions import lit
    from pyspark.ml.feature import StringIndexerModel

    if not product_text.strip():
        raise ValueError("Please enter a product name or description.")

    spark, model = load_spark_model()

    # The training pipeline contains StringIndexer(inputCol='label').
    # At inference time there is no true label, so provide a valid placeholder
    # label to let that fitted stage run; it is NOT used as the prediction.
    label_indexer = next(
        (
            stage for stage in model.stages
            if isinstance(stage, StringIndexerModel)
            and stage.getInputCol() == "label"
        ),
        None,
    )
    if label_indexer is None or not label_indexer.labels:
        raise RuntimeError("Could not find the fitted label StringIndexer in the saved model.")

    placeholder_label = label_indexer.labels[0]
    row = spark.createDataFrame([Row(product_text=product_text.strip())])
    row = row.withColumn("label", lit(placeholder_label))

    result = model.transform(row).select("prediction", "probability").first()
    if result is None:
        raise RuntimeError("The Spark model returned no prediction.")

    predicted_index = int(result["prediction"])
    labels = list(label_indexer.labels)
    if predicted_index < 0 or predicted_index >= len(labels):
        raise RuntimeError(f"Predicted class index {predicted_index} is outside the label list.")

    probabilities = result["probability"].toArray()
    confidence = float(probabilities[predicted_index]) * 100
    ranked_indices = sorted(
        range(len(probabilities)), key=lambda i: float(probabilities[i]), reverse=True
    )[:3]
    ranked = [(labels[i], float(probabilities[i]) * 100) for i in ranked_indices]
    return labels[predicted_index], confidence, ranked

# -------------------- HEADER --------------------
st.markdown("""
<div class="hero">
  <h1>📦 Product Intelligence Dashboard</h1>
  <p>Big Data Analytics • Apache Spark • NLP • Machine Learning</p>
</div>
""", unsafe_allow_html=True)
st.write("")

# -------------------- SIDEBAR FILTERS --------------------
st.sidebar.title("🎛️ Dashboard Controls")
st.sidebar.caption("Filters apply to analytics and the Product Explorer.")
categories = sorted(df["L0_category"].unique().tolist())
selected_categories = st.sidebar.multiselect(
    "Product categories", categories, default=categories
)
brand_search = st.sidebar.text_input("🏷️ Search brand", placeholder="Type a brand...")
product_search = st.sidebar.text_input("🔎 Search product", placeholder="Type a product...")
top_n = st.sidebar.slider("Top results", 5, 30, 10)

filtered = df[df["L0_category"].isin(selected_categories)]
if brand_search:
    filtered = filtered[filtered["brand"].str.contains(brand_search, case=False, na=False, regex=False)]
if product_search:
    filtered = filtered[filtered["product_title"].str.contains(product_search, case=False, na=False, regex=False)]

# -------------------- KPIs --------------------
k1, k2, k3, k4 = st.columns(4)
k1.metric("📦 Products (filtered)", f"{len(filtered):,}")
k2.metric("🗂️ Main categories", f"{filtered['L0_category'].nunique():,}")
k3.metric("🏷️ Unique brands", f"{filtered['brand'].nunique():,}")
_accuracy = load_metrics().get("accuracy")
k4.metric("🤖 Model accuracy", f"{_accuracy * 100:.2f}%" if _accuracy else "Run 06_spark_ml.py")
st.divider()

# -------------------- TABS --------------------
tab_overview, tab_categories, tab_brands, tab_explorer, tab_ai = st.tabs([
    "🌍 Overview", "📊 Categories Analysis", "🏆 Brands Analysis",
    "🔎 Product Explorer", "🤖 AI Prediction"
])

if filtered.empty:
    st.warning("No products match the selected filters. Adjust the sidebar filters.")

category_counts = (
    count_values(filtered["L0_category"], "Category")
) if not filtered.empty else pd.DataFrame(columns=["Category", "Products"])
brand_counts = (
    count_values(filtered["brand"], "Brand", top=top_n)
) if not filtered.empty else pd.DataFrame(columns=["Brand", "Products"])

# -------------------- OVERVIEW --------------------
with tab_overview:
    st.subheader("🌐 Dataset Overview")
    if not filtered.empty:
        left, right = st.columns(2)
        with left:
            fig = px.pie(
                category_counts, names="Category", values="Products", hole=0.52,
                title="Category Market Share", color="Category",
                color_discrete_sequence=px.colors.qualitative.Alphabet,
            )
            fig.update_traces(textposition="inside", textinfo="percent+label")
            fig.update_layout(template="plotly_dark", height=480, margin=dict(t=55,b=20,l=10,r=10))
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig = px.treemap(
                category_counts, path=["Category"], values="Products",
                color="Products", color_continuous_scale="Turbo",
                title="Category Treemap",
            )
            fig.update_layout(template="plotly_dark", height=480, margin=dict(t=55,b=10,l=10,r=10))
            st.plotly_chart(fig, use_container_width=True)
        st.caption("Hover for details. Click chart segments to explore the interactive visualization.")
    else:
        st.info("No data to visualize.")

# -------------------- CATEGORY ANALYSIS --------------------
with tab_categories:
    st.subheader("📊 Category Performance")
    if not category_counts.empty:
        fig = px.bar(
            category_counts.sort_values("Products"), x="Products", y="Category",
            orientation="h", color="Category",
            color_discrete_sequence=px.colors.qualitative.Vivid,
            text="Products", title="Products per Category",
        )
        fig.update_layout(template="plotly_dark", height=max(520, len(category_counts)*27),
                          showlegend=False, yaxis_title="", xaxis_title="Products")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(category_counts.sort_values("Products", ascending=False),
                     use_container_width=True, hide_index=True)
        if len(category_counts) >= 2:
            st.markdown("#### Compare two categories")
            c1, c2 = st.columns(2)
            names = category_counts["Category"].tolist()
            a = c1.selectbox("First category", names, index=0, key="compare_a")
            b = c2.selectbox("Second category", names, index=min(1, len(names)-1), key="compare_b")
            compare = category_counts[category_counts["Category"].isin([a,b])]
            fig = px.bar(compare, x="Category", y="Products", color="Category",
                         color_discrete_sequence=px.colors.qualitative.Bold,
                         text="Products", title="Category Comparison")
            fig.update_layout(template="plotly_dark", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

# -------------------- BRAND ANALYSIS --------------------
with tab_brands:
    st.subheader("🏆 Brand Intelligence")
    if not brand_counts.empty:
        fig = px.bar(
            brand_counts.sort_values("Products"), x="Products", y="Brand",
            orientation="h", color="Brand",
            color_discrete_sequence=px.colors.qualitative.Bold,
            text="Products", title=f"Top {top_n} Brands",
        )
        fig.update_layout(template="plotly_dark", height=600, showlegend=False,
                          xaxis_title="Products", yaxis_title="")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(brand_counts.sort_values("Products", ascending=False),
                     use_container_width=True, hide_index=True)
        brand_dist = count_values(filtered["brand"], "Brand", top=15)
        fig = px.pie(brand_dist, names="Brand", values="Products", hole=0.45,
                     title="Brand Distribution — Top 15",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(template="plotly_dark", height=500)
        st.plotly_chart(fig, use_container_width=True)

# -------------------- PRODUCT EXPLORER --------------------
with tab_explorer:
    st.subheader("🔎 Product Explorer")
    st.write(f"Found **{len(filtered):,}** products using the current filters.")
    if not filtered.empty:
        available_l1 = sorted(filtered["L1_category"].dropna().unique()) if "L1_category" in filtered else []
        if available_l1:
            chosen_l1 = st.selectbox("Filter by subcategory (L1)", ["All"] + available_l1)
            view = filtered if chosen_l1 == "All" else filtered[filtered["L1_category"] == chosen_l1]
        else:
            view = filtered
        cols = [c for c in ["product_title","brand","store","L0_category","L1_category","L2_category","L3_category","L4_category"] if c in view.columns]
        st.dataframe(view[cols].head(1000), use_container_width=True, height=520, hide_index=True)
        # A CSV of millions of rows would freeze the browser, so export at most 100,000 rows
        st.download_button(
            "📥 Download filtered products as CSV (first 100,000 rows)",
            data=view.head(100_000).to_csv(index=False).encode("utf-8-sig"),
            file_name="filtered_products.csv", mime="text/csv",
        )

# -------------------- AI PREDICTION --------------------
with tab_ai:
    st.subheader("🤖 AI Product Category Prediction")
    st.write("Enter a new product title or description. The saved Spark ML model will predict its main category.")
    with st.form("prediction_form"):
        product_text = st.text_area(
            "Product name / description",
            placeholder="e.g. Apple iPhone 15 Pro Max 256GB Smartphone",
            height=100,
        )
        submitted = st.form_submit_button("✨ Predict product category", use_container_width=True)
    if submitted:
        if not product_text.strip():
            st.warning("Please enter a product title or description first.")
        else:
            try:
                with st.spinner("Running the trained Spark model..."):
                    predicted, confidence, ranked = predict_product(product_text.strip())
                st.success("Prediction completed successfully.")
                p1, p2 = st.columns(2)
                p1.metric("Predicted category", predicted)
                p2.metric("Prediction confidence", f"{confidence:.2f}%")
                st.markdown("#### Top category matches")
                rank_df = pd.DataFrame(ranked, columns=["Category", "Confidence (%)"])
                fig = px.bar(rank_df, x="Confidence (%)", y="Category", orientation="h",
                             color="Category", text_auto=".2f",
                             color_discrete_sequence=px.colors.qualitative.Vivid)
                fig.update_layout(template="plotly_dark", yaxis={"categoryorder":"total ascending"},
                                  showlegend=False, xaxis_range=[0,100])
                st.plotly_chart(fig, use_container_width=True)
            except Exception as exc:
                st.error("Prediction failed while loading or running the saved Spark model.")
                st.exception(exc)

# -------------------- FOOTER --------------------
st.divider()
st.markdown(
    "<div style='text-align:center;color:#9aa8c7;padding:12px'>"
    "Product Intelligence Dashboard • Powered by Apache Spark, PySpark, Plotly & Streamlit"
    "</div>", unsafe_allow_html=True
)
