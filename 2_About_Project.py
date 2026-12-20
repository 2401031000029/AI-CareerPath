"""
AI CareerPath - About Project Page (Step 5)

Explains the project architecture, tech stack, exact features used by the
trained pipeline, live evaluation metrics computed read-only on the held-out
test split, and clear disclaimers about the synthetic educational dataset.
"""

import pandas as pd
import streamlit as st

from career_utils import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    SKILL_LABELS,
    TARGET_COLUMN,
    evaluate_existing_model,
    inject_custom_css,
    load_dataset,
    load_trained_model,
    render_synthetic_disclaimer,
)

st.set_page_config(
    page_title="About Project — AI CareerPath",
    page_icon="📘",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()

st.title("📘 About AI CareerPath")
st.write(
    "**AI CareerPath** is a college and internship machine learning project that "
    "demonstrates how a Random Forest classification pipeline can recommend career "
    "tracks inside an interactive Streamlit web application."
)

# ---------------------------------------------------------------------------
# Project Architecture & Tech Stack
# ---------------------------------------------------------------------------
c1, c2 = st.columns(2)
with c1:
    st.markdown(
        """
        <div class="cp-card">
            <div class="cp-card-title">Technology Stack</div>
            <ul style="padding-left:1.2rem; margin:0.5rem 0 0 0; font-size:0.94rem;">
                <li><strong>Frontend / App:</strong> Python &amp; Streamlit (multipage)</li>
                <li><strong>Data Handling:</strong> Pandas &amp; NumPy</li>
                <li><strong>Machine Learning:</strong> Scikit-learn (<code>ColumnTransformer</code>, <code>OneHotEncoder</code>, <code>RandomForestClassifier</code>)</li>
                <li><strong>Model Persistence:</strong> joblib (<code>models/career_model.pkl</code>)</li>
                <li><strong>Visualizations:</strong> Plotly interactive charts</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        """
        <div class="cp-card">
            <div class="cp-card-title">Pipeline Architecture</div>
            <ol style="padding-left:1.2rem; margin:0.5rem 0 0 0; font-size:0.94rem;">
                <li>Load &amp; validate <code>data/career_dataset.csv</code></li>
                <li>Exclude <code>student_id</code> (no leakage)</li>
                <li>Split 80/20 with stratified sampling (<code>random_state=42</code>)</li>
                <li>One-hot encode text categories &amp; pass through 13 skill ratings</li>
                <li>Train <code>RandomForestClassifier(n_estimators=100)</code> &amp; save pipeline</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ---------------------------------------------------------------------------
# Live Read-Only Evaluation of the Saved Model
# ---------------------------------------------------------------------------
st.subheader("Saved Model Evaluation (Held-Out Synthetic Test Split)")
model, model_error = load_trained_model()
df, data_error = load_dataset()

if model_error:
    st.error(model_error)
elif data_error:
    st.error(data_error)
else:
    metrics = evaluate_existing_model(model, df)
    st.caption(
        f"Computed directly from `models/career_model.pkl` on the exact held-out "
        f"20% stratified test split ({metrics['test_records']} of {metrics['total_records']} "
        f"synthetic records, `random_state=42`). No retraining is performed by the app."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Test Accuracy", f"{metrics['accuracy'] * 100:.2f}%")
    m2.metric("Weighted Precision", f"{metrics['precision']:.3f}")
    m3.metric("Weighted Recall", f"{metrics['recall']:.3f}")
    m4.metric("Weighted F1-Score", f"{metrics['f1']:.3f}")

    # Convert classification report dict to clean readable table
    report_rows = []
    for label, stats in metrics["report_dict"].items():
        if isinstance(stats, dict) and label not in ("macro avg", "weighted avg"):
            report_rows.append(
                {
                    "Career Category": label,
                    "Precision": round(stats["precision"], 3),
                    "Recall": round(stats["recall"], 3),
                    "F1-Score": round(stats["f1-score"], 3),
                    "Test Samples": int(stats["support"]),
                }
            )
    if report_rows:
        st.dataframe(pd.DataFrame(report_rows), hide_index=True, width="stretch")

st.divider()

# ---------------------------------------------------------------------------
# Exact Feature Schema (Read Directly From train_model.py)
# ---------------------------------------------------------------------------
st.subheader("Model Feature Schema")
st.write(
    f"The Streamlit form strictly builds inputs in the exact order defined in "
    f"`train_model.py` (**{len(FEATURE_COLUMNS)} features**, target: `{TARGET_COLUMN}`, "
    f"`student_id` excluded):"
)
schema_rows = [
    {
        "Order": idx,
        "Column Name": col,
        "Display Label": SKILL_LABELS.get(col, col.replace("_", " ").title()),
        "Type": "Categorical (One-Hot)" if col in CATEGORICAL_FEATURES else "Integer Skill (1–5)",
    }
    for idx, col in enumerate(FEATURE_COLUMNS, start=1)
]
st.dataframe(pd.DataFrame(schema_rows), hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Limitations & Ethical / Academic Notice
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Dataset & Limitations")
st.markdown(
    """
    - **Synthetic Educational Data:** `data/career_dataset.csv` contains 300 programmatically
      generated student profiles balanced across 6 tech career tracks (50 each). It contains
      **no real people's personal data** and is **not** a real-world survey.
    - **Why Accuracy Isn't Real-World Proof:** High or moderate accuracy on synthetic data
      only confirms that the machine learning pipeline (validation, encoding, training,
      serialization, and prediction) works properly. Real career decisions depend on many
      factors beyond 13 self-rated skills.
    - **Future Improvements:** Replace the synthetic CSV with anonymized real-world student
      outcome data, add cross-validation tuning, collect user feedback, and include broader
      career paths.
    """
)
render_synthetic_disclaimer()

with st.sidebar:
    st.markdown("### 🧭 AI CareerPath")
    st.caption(f"Numerical skills: {len(NUMERICAL_FEATURES)}")
    st.caption(f"Categorical inputs: {len(CATEGORICAL_FEATURES)}")
