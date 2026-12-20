"""
AI CareerPath - Home Dashboard (Step 5)

Main entry point for the Streamlit multipage web application.
Displays project branding, live read-only statistics from the existing
dataset and trained model, interactive Plotly overviews, and quick links
to the Career Recommendation and About Project pages.

Run with:
    .venv\\Scripts\\python.exe -m streamlit run app.py
"""

import streamlit as st

from career_utils import (
    CAREER_INFO,
    FEATURE_COLUMNS,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
    compute_career_benchmarks,
    inject_custom_css,
    load_dataset,
    load_trained_model,
    plot_career_distribution,
    plot_dataset_skill_heatmap,
    render_synthetic_disclaimer,
)

# ---------------------------------------------------------------------------
# Page Configuration & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI CareerPath — Home",
    page_icon="🧭",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()

# ---------------------------------------------------------------------------
# Hero Branding Banner
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="cp-hero">
        <div class="cp-hero-badge">🎓 AI-Based Career Recommendation System</div>
        <h1>🧭 AI CareerPath</h1>
        <p>
            Discover tech career paths aligned with your education, technical skills,
            and interests. Powered by a trained Random Forest pipeline with skill gap
            analysis, interactive Plotly charts, and a personalized learning roadmap.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Load Existing Model & Dataset (Read-Only)
# ---------------------------------------------------------------------------
model, model_error = load_trained_model()
df, data_error = load_dataset()

if model_error:
    st.error(model_error)
if data_error:
    st.error(data_error)

# ---------------------------------------------------------------------------
# Live Summary Cards (All values read directly from project files)
# ---------------------------------------------------------------------------
total_profiles = f"{len(df):,}" if df is not None else "—"
total_careers = f"{len(model.classes_)}" if model is not None else (
    f"{df[TARGET_COLUMN].nunique()}" if df is not None else "—"
)
total_features = f"{len(FEATURE_COLUMNS)}"
model_status = "Ready" if model is not None else "Unavailable"

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="cp-card">
            <div class="cp-card-title">Dataset Profiles</div>
            <div class="cp-card-value">{total_profiles}</div>
            <p class="cp-card-sub">Synthetic student records</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="cp-card">
            <div class="cp-card-title">Career Categories</div>
            <div class="cp-card-value">{total_careers}</div>
            <p class="cp-card-sub">Balanced target roles</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="cp-card">
            <div class="cp-card-title">Input Features</div>
            <div class="cp-card-value">{total_features}</div>
            <p class="cp-card-sub">2 categorical + {len(NUMERICAL_FEATURES)} skills</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""
        <div class="cp-card">
            <div class="cp-card-title">Trained Pipeline</div>
            <div class="cp-card-value">{model_status}</div>
            <p class="cp-card-sub"><code>models/career_model.pkl</code></p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# ---------------------------------------------------------------------------
# Quick Call-to-Action Buttons
# ---------------------------------------------------------------------------
cta_col1, cta_col2, _ = st.columns([1.4, 1.4, 2.2])
with cta_col1:
    st.page_link(
        "pages/1_Career_Recommendation.py",
        label="Start Career Assessment →",
        icon="🚀",
        width="stretch",
    )
with cta_col2:
    st.page_link(
        "pages/2_About_Project.py",
        label="Explore Model & Project Details",
        icon="📘",
        width="stretch",
    )

st.divider()

# ---------------------------------------------------------------------------
# How It Works
# ---------------------------------------------------------------------------
st.subheader("How AI CareerPath Works")
s1, s2, s3 = st.columns(3)
with s1:
    st.markdown(
        """
        <div class="cp-card">
            <div class="cp-step-num">1</div>
            <h4>Enter Your Profile</h4>
            <p class="cp-card-sub">
                Choose your education, primary interest, and rate 13 technical and
                professional skills on a 1–5 scale.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s2:
    st.markdown(
        """
        <div class="cp-card">
            <div class="cp-step-num">2</div>
            <h4>Get Top 3 AI Matches</h4>
            <p class="cp-card-sub">
                The saved Random Forest pipeline evaluates your profile and ranks
                career recommendations using real <code>predict_proba</code> scores.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with s3:
    st.markdown(
        """
        <div class="cp-card">
            <div class="cp-step-num">3</div>
            <h4>Plan Your Next Steps</h4>
            <p class="cp-card-sub">
                Review skill gaps against dataset benchmarks, follow a 12-week
                learning roadmap, and download a shareable report.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()

# ---------------------------------------------------------------------------
# Interactive Dataset Overview Charts (Plotly)
# ---------------------------------------------------------------------------
if df is not None:
    st.subheader("Dataset Overview")
    chart_left, chart_right = st.columns([1, 1.35])
    with chart_left:
        st.plotly_chart(plot_career_distribution(df), width="stretch")
    with chart_right:
        benchmarks = compute_career_benchmarks(df)
        st.plotly_chart(plot_dataset_skill_heatmap(benchmarks), width="stretch")

# ---------------------------------------------------------------------------
# Supported Career Tracks
# ---------------------------------------------------------------------------
st.subheader("Career Tracks Covered")
career_names = list(CAREER_INFO.keys())
for row_start in range(0, len(career_names), 3):
    cols = st.columns(3)
    for col, career in zip(cols, career_names[row_start : row_start + 3]):
        info = CAREER_INFO[career]
        with col:
            st.markdown(
                f"""
                <div class="cp-card">
                    <div style="font-size:1.35rem; margin-bottom:0.25rem;">{info['icon']} <strong>{career}</strong></div>
                    <p class="cp-card-sub">{info['tagline']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
    st.write("")

# ---------------------------------------------------------------------------
# Honest Educational Disclaimer
# ---------------------------------------------------------------------------
render_synthetic_disclaimer()

# Sidebar footer
with st.sidebar:
    st.markdown("### 🧭 AI CareerPath")
    st.caption("College & Internship ML Project")
    st.caption("Built with Python, Streamlit, Pandas, Plotly & Scikit-learn.")
