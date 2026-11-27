"""Streamlit app entrypoint for the synthetic NLP complaint intelligence demo.

Run locally: python -m streamlit run complaint_intelligence_dashboard.py
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from nlp_engine import clean_text, train_engine

PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "data" / "complaints.csv"

st.set_page_config(
    page_title="ComplaintIQ | NLP Intelligence",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
.stApp { background: #f7f9fc; }
.block-container { padding-top: 1.6rem; max-width: 1300px; }
.hero {
    border-radius: 20px;
    padding: 27px 32px;
    color: #ffffff;
    background: linear-gradient(110deg, #14213d 0%, #254a84 58%, #286da1 100%);
    box-shadow: 0 10px 25px rgba(20,33,61,0.12);
    margin-bottom: 12px;
}
.hero h1 { color: white; font-size: 2.15rem; margin: 0 0 3px 0; }
.hero p { color: #e7eefb; font-size: 1rem; margin-bottom: 0; }
.kicker { color: #b8d7ff; font-size: 0.72rem; letter-spacing: 0.15em; font-weight: 700; }
.note {padding: 0.7rem 1rem; border-left: 3px solid #668ed1; background: #eaf1fc; border-radius: 8px; }
[data-testid="stMetric"] { background: #ffffff; border: 1px solid #e1e8f1; border-radius: 12px; padding: 13px 17px; }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner="Training a small demonstration model…")
def get_engine():
    return train_engine(DATA_FILE)


try:
    engine = get_engine()
except Exception as exc:
    st.error(f"Cannot initialize application: {exc}")
    st.stop()

classes = engine.categories
counts = engine.dataset["category"].value_counts().sort_index()

st.markdown("""
<div class="hero">
  <div class="kicker">ENTERPRISE NLP · WORKING DEMONSTRATION</div>
  <h1>ComplaintIQ</h1>
  <p>Customer complaint classification, similar-case retrieval, and actionable text analytics.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("⚙️ Application controls")
    confidence_threshold = st.slider(
        "Human-review threshold", min_value=0.30, max_value=0.95,
        value=0.60, step=0.05,
        help="Demo-only threshold on uncalibrated model scores. Validate before routing real tickets.",
    )
    top_k = st.slider("Similar cases to retrieve", 1, 10, 5)
    st.divider()
    st.markdown("**Included NLP methods**")
    st.caption("Lowercasing · TF-IDF · Unigrams & bigrams · Logistic regression · Cosine similarity")
    st.divider()
    st.info("Synthetic training data. Demo predictions and benchmark results are not production performance claims.")
    st.caption("Runs locally and on Streamlit Community Cloud. No API key or paid service required.")

overview, analyze, similarity, batch, evaluation = st.tabs([
    "📊 Overview", "🧠 Classify a complaint", "🔎 Similar cases", "📁 Batch analysis", "📈 Model evaluation"
])

with overview:
    st.subheader("Enterprise complaint intelligence")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Demo historical cases", f"{len(engine.dataset):,}")
    c2.metric("Issue categories", len(classes))
    c3.metric("Holdout accuracy", f"{engine.evaluation['accuracy']:.1%}")
    c4.metric("Holdout macro-F1", f"{engine.evaluation['macro_f1']:.2f}")
    st.caption("Holdout scores are measured on a small, synthetic 25% test partition; they are not indicative of production accuracy.")
    left, right = st.columns([1.1, 1])
    with left:
        counts_df = counts.rename_axis("Category").reset_index(name="Complaints")
        fig = px.bar(
            counts_df, x="Complaints", y="Category", orientation="h",
            title="Historical sample by issue category",
            color="Category", color_discrete_sequence=px.colors.qualitative.Safe,
        )
        fig.update_layout(showlegend=False, margin=dict(t=55, l=5, r=10, b=5), height=340)
        st.plotly_chart(fig, width="stretch")
    with right:
        st.markdown("#### How the application works")
        st.markdown("""
        **1. Ingest:** Customer complaints from CSV or one-at-a-time input.  
        **2. Extract:** TF-IDF features with unigrams and bigrams.  
        **3. Classify:** Supervised machine learning suggests the issue type.  
        **4. Retrieve:** Cosine similarity finds related historical cases.  
        **5. Support decisions:** Review related issue-resolution guidance.
        """)
        st.info("Intended for learning, portfolio demonstration and controlled pilots—not unattended financial or customer decisions.")
    st.markdown("#### Explore sample complaints")
    st.dataframe(engine.dataset[["ticket_id", "complaint_text", "category"]],
                 width="stretch", hide_index=True, height=260)

with analyze:
    st.subheader("Classify one complaint")
    sample_queries = {
        "Choose a sample or enter your own": "",
        "Delivery delay": "My package is still missing and the courier has not delivered it",
        "Double payment": "My credit card was charged twice for one order",
        "Product defect": "The new appliance stopped working after two days",
        "Refund delay": "My returned item was approved but my refund never arrived",
        "Login trouble": "I cannot access my account after resetting my password",
    }
    sample_name = st.selectbox("Sample complaint", list(sample_queries.keys()))
    message = st.text_area(
        "Customer complaint text", value=sample_queries[sample_name], height=120,
        placeholder="Enter a complaint such as: I returned the item but my money has not come back",
    )
    if st.button("Analyze complaint", type="primary", key="analyze_btn"):
        if not clean_text(message):
            st.warning("Enter a complaint before analyzing.")
        else:
            outcome = engine.predict(message, confidence_threshold)
            c1, c2, c3 = st.columns([2, 1, 1])
            c1.metric("Predicted category", outcome["category"])
            c2.metric("Model score", f"{outcome['score']:.0%}")
            c3.metric("Suggested next step", outcome["action"])
            st.caption("The displayed model score is uncalibrated, not a verified probability of correctness.")
            score_df = pd.DataFrame({
                "Category": list(outcome["category_scores"].keys()),
                "Model score": list(outcome["category_scores"].values()),
            })
            chart = px.bar(
                score_df, x="Model score", y="Category", orientation="h",
                range_x=[0, 1], title="Classifier category scores",
                color="Category", color_discrete_sequence=px.colors.qualitative.Safe,
            )
            chart.update_layout(showlegend=False, height=330)
            st.plotly_chart(chart, width="stretch")
            st.markdown("#### Most similar historical complaints")
            matches = engine.similar_cases(message, top_k=top_k)
            matches["similarity_score"] = matches["similarity_score"].round(3)
            st.dataframe(matches, width="stretch", hide_index=True)
            st.caption("Historical resolutions are generic, synthetic reference guidance and require human verification.")

with similarity:
    st.subheader("Search similar historical documents")
    st.write("TF-IDF cosine similarity compares weighted word overlap. It does not guarantee that issues have identical meaning or causes.")
    search_query = st.text_area(
        "Describe the new issue", height=110,
        placeholder="Example: My refund is pending even though the product was returned",
        key="similarity_query",
    )
    scope_choice = st.selectbox("Limit results to category", ["All categories"] + classes)
    if st.button("Find similar cases", type="primary", key="similarity_btn"):
        if not clean_text(search_query):
            st.warning("Enter a search query.")
        else:
            scope = None if scope_choice == "All categories" else scope_choice
            matches = engine.similar_cases(search_query, top_k, scope)
            if matches.empty:
                st.warning("No matching historical complaints were found.")
            else:
                matches["similarity_score"] = matches["similarity_score"].round(3)
                st.dataframe(matches, width="stretch", hide_index=True)
                st.download_button("Download similarity matches", data=matches.to_csv(index=False),
                                   file_name="similar_cases.csv", mime="text/csv")

with batch:
    st.subheader("Batch-classify new complaints from CSV")
    st.write("Upload a CSV with a **complaint_text** column. New complaints are analyzed in memory; they are not added to the training dataset.")
    st.code("complaint_text\nMy delivery is delayed\nI need help resetting my password", language="csv")
    uploaded = st.file_uploader("Choose CSV file", type="csv")
    if uploaded is not None:
        try:
            incoming = pd.read_csv(uploaded)
            if "complaint_text" not in incoming.columns:
                st.error("The CSV must contain a column named complaint_text.")
            elif len(incoming) > 10000:
                st.error("For this demo, upload no more than 10,000 complaints per batch.")
            elif len(incoming) == 0:
                st.warning("The CSV has no rows.")
            else:
                predictions = engine.predict_batch(incoming["complaint_text"], confidence_threshold)
                result = pd.concat([incoming.reset_index(drop=True).drop(columns=["complaint_text"]), predictions], axis=1)
                st.success(f"Analyzed {len(result)} uploaded rows.")
                st.dataframe(result, hide_index=True, width="stretch")
                st.download_button("Download classified CSV", result.to_csv(index=False).encode("utf-8"),
                                   "classified_complaints.csv", "text/csv", type="primary")
        except (UnicodeDecodeError, pd.errors.ParserError, ValueError) as exc:
            st.error(f"Unable to read this CSV: {exc}")

with evaluation:
    st.subheader("Honest model evaluation")
    st.write(
        f"The model was evaluated on a stratified holdout of **{engine.evaluation['test_size']} synthetic complaints** "
        f"after training on **{engine.evaluation['train_size']} complaints**. "
        "The app then refits its demonstration classifier on the entire synthetic corpus for predictions."
    )
    e1, e2 = st.columns(2)
    e1.metric("Holdout accuracy", f"{engine.evaluation['accuracy']:.1%}")
    e2.metric("Holdout macro-F1", f"{engine.evaluation['macro_f1']:.2f}")
    labels = engine.evaluation["labels"]
    conf = engine.evaluation["confusion"]
    matrix = px.imshow(
        conf, x=labels, y=labels, text_auto=True,
        labels={"x":"Predicted category", "y":"Actual category", "color":"Cases"},
        color_continuous_scale="Blues", title="Holdout confusion matrix"
    )
    matrix.update_layout(height=480, margin=dict(l=5, r=5, b=5, t=50))
    st.plotly_chart(matrix, width="stretch")
    report = engine.evaluation["report"]
    report_df = pd.DataFrame({
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1-score": report[name]["f1-score"],
            "support": int(report[name]["support"]),
        }
        for name in labels
    }).T
    st.markdown("#### Per-category report")
    st.dataframe(report_df.round(3), width="stretch")
    st.warning(
        "This is a synthetic-data demonstration. Real-world evaluation should use sufficiently large, "
        "human-reviewed datasets, class-aware error analysis, temporal validation and confidence calibration."
    )

st.divider()
st.caption("ComplaintIQ · Streamlit + scikit-learn · Synthetic sample data · No external AI API calls")
