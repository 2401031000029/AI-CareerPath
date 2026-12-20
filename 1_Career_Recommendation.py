"""
AI CareerPath - Career Recommendation Page (Step 5)

Collects a student's education, interest, and 13 skill ratings, validates
the inputs against the exact feature list from train_model.py, runs the
existing trained Random Forest pipeline (models/career_model.pkl), and
displays:
- Top career prediction & top 3 recommendations (predict_proba)
- Interactive Plotly charts (probability bar chart, skill radar, skill gaps)
- Skill gap analysis table compared to actual dataset averages
- Personalized learning roadmap prioritizing biggest core skill gaps
- Downloadable TXT and printable HTML career reports
"""

import streamlit as st

from career_utils import (
    CAREER_INFO,
    FEATURE_COLUMNS,
    SKILL_GROUPS,
    SKILL_LABELS,
    build_skill_gap_df,
    compute_career_benchmarks,
    generate_html_report,
    generate_text_report,
    get_category_options,
    inject_custom_css,
    load_dataset,
    load_trained_model,
    plot_probability_chart,
    plot_skill_gap_bars,
    plot_skill_radar,
    predict_careers,
    render_synthetic_disclaimer,
    validate_profile_input,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Career Recommendation — AI CareerPath",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)
inject_custom_css()

st.title("🎯 Career Recommendation Engine")
st.write(
    "Complete your student profile below to receive a machine learning career "
    "recommendation, top 3 matches, skill gap analysis, and a 12-week roadmap."
)

# ---------------------------------------------------------------------------
# Load Existing Trained Model & Dataset (Read-Only)
# ---------------------------------------------------------------------------
model, model_error = load_trained_model()
df, data_error = load_dataset()

if model_error:
    st.error(model_error)
    st.stop()

if data_error:
    st.warning(
        f"{data_error} Predictions will still work, but skill gap benchmarks "
        "require `data/career_dataset.csv`."
    )

education_options, interest_options = get_category_options(model, df)
if not education_options or not interest_options:
    st.error(
        "Could not load valid Education and Interest categories from the model or dataset."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Student Profile Input Form
# ---------------------------------------------------------------------------
with st.form("student_profile_form", clear_on_submit=False):
    st.subheader("1. Background & Interest")
    col_name, col_edu, col_int = st.columns([1.2, 1.2, 1.2])
    with col_name:
        student_name = st.text_input(
            "Student Name (optional, for report only)",
            placeholder="e.g., Aarav Patel",
            max_chars=80,
            help="Used only to personalize your downloadable report. Not sent to the ML model.",
        )
    with col_edu:
        education = st.selectbox(
            "Education Background",
            options=education_options,
            index=0,
        )
    with col_int:
        interest = st.selectbox(
            "Primary Area of Interest",
            options=interest_options,
            index=0,
        )

    st.subheader("2. Rate Your Skills (1 = Beginner · 5 = Advanced)")
    st.caption(
        "Be honest for the most helpful skill gap analysis and personalized roadmap."
    )

    skills: dict[str, int] = {}
    group_tabs = st.tabs(list(SKILL_GROUPS.keys()))
    for tab, (group_name, skill_keys) in zip(group_tabs, SKILL_GROUPS.items()):
        with tab:
            cols = st.columns(2)
            for idx, skill_key in enumerate(skill_keys):
                with cols[idx % 2]:
                    skills[skill_key] = st.slider(
                        label=SKILL_LABELS[skill_key],
                        min_value=1,
                        max_value=5,
                        value=3,
                        step=1,
                        key=f"slider_{skill_key}",
                    )

    submitted = st.form_submit_button(
        "Predict My Best Career Path",
        type="primary",
        width="stretch",
    )

# ---------------------------------------------------------------------------
# Run Validation & Prediction When Form Is Submitted
# ---------------------------------------------------------------------------
if submitted:
    is_valid, err_msg, input_df = validate_profile_input(
        education=education,
        interest=interest,
        skills=skills,
        student_name=student_name,
    )
    if not is_valid or input_df is None:
        st.error(f"Input validation failed: {err_msg}")
    else:
        try:
            # Verify column order matches exact FEATURE_COLUMNS from train_model.py
            input_df = input_df[FEATURE_COLUMNS]
            prediction = predict_careers(model, input_df)
            st.session_state["cp_result"] = {
                "student_name": student_name.strip(),
                "education": education,
                "interest": interest,
                "skills": dict(skills),
                "prediction": prediction,
            }
        except Exception as exc:
            st.error(
                f"Something went wrong while generating the prediction: {exc}. "
                "Please double-check your inputs and try again."
            )

# ---------------------------------------------------------------------------
# Display Results (Persisted in session_state across reruns/downloads)
# ---------------------------------------------------------------------------
result = st.session_state.get("cp_result")
if result is None:
    st.info(
        "Fill out your profile above and click **Predict My Best Career Path** "
        "to view your personalized results, charts, skill gaps, and roadmap."
    )
    render_synthetic_disclaimer()
    st.stop()

student_name_val = result["student_name"]
education_val = result["education"]
interest_val = result["interest"]
skills_val = result["skills"]
prediction = result["prediction"]
top_career = prediction["predicted_career"]
top_3_df = prediction["top_3"]
all_probs_df = prediction["all_probs"]
top_prob = float(all_probs_df.loc[all_probs_df["Career"] == top_career, "Match (%)"].iloc[0])
career_meta = CAREER_INFO.get(top_career, {"icon": "💼", "tagline": "", "roadmap": []})

st.divider()

# Top Recommendation Banner
greeting = f"for {student_name_val}" if student_name_val else "based on your profile"
st.markdown(
    f"""
    <div class="cp-result-banner">
        <div style="font-size:0.82rem; text-transform:uppercase; letter-spacing:0.06em; opacity:0.85;">
            Best Recommended Career {greeting}
        </div>
        <h2>{career_meta['icon']} {top_career}</h2>
        <p>{career_meta['tagline']}</p>
        <p style="margin-top:0.55rem; font-size:0.9rem; opacity:0.92;">
            Model confidence (<code>predict_proba</code>): <strong>{top_prob:.1f}%</strong>
            &nbsp;·&nbsp; Education: <strong>{education_val}</strong>
            &nbsp;·&nbsp; Interest: <strong>{interest_val}</strong>
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Top 3 Recommendations Cards
# ---------------------------------------------------------------------------
st.subheader("Top 3 Career Matches")
rank_labels = ["🥇 Best Match", "🥈 Runner-Up", "🥉 Third Match"]
top_cols = st.columns(3)
for idx, (_, row) in enumerate(top_3_df.iterrows()):
    c_name = row["Career"]
    c_pct = float(row["Match (%)"])
    c_icon = CAREER_INFO.get(c_name, {}).get("icon", "💼")
    with top_cols[idx]:
        st.markdown(
            f"""
            <div class="cp-card">
                <div class="cp-card-title">{rank_labels[idx]}</div>
                <div class="cp-card-value" style="font-size:1.28rem;">{c_icon} {c_name}</div>
                <p class="cp-card-sub" style="font-size:1.05rem; font-weight:700; opacity:0.95; color:#2563EB;">
                    {c_pct:.1f}% model probability
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.write("")
st.plotly_chart(plot_probability_chart(all_probs_df, top_career), width="stretch")

# ---------------------------------------------------------------------------
# Skill Gap Analysis & Interactive Plotly Charts
# ---------------------------------------------------------------------------
gap_df = None
if df is not None and top_career in df["career"].values:
    st.divider()
    st.subheader(f"Skill Gap Analysis — {top_career}")
    st.caption(
        "Compares your ratings against the actual average ratings of "
        f"**{top_career}** profiles in `data/career_dataset.csv`."
    )

    benchmarks = compute_career_benchmarks(df)
    gap_df = build_skill_gap_df(skills_val, benchmarks, top_career)

    # Summary KPI strip
    priority_count = int((gap_df["Status"] == "Priority Gap").sum())
    developing_count = int((gap_df["Status"] == "Developing").sum())
    strong_count = int((gap_df["Status"] == "Strong Match").sum())
    k1, k2, k3 = st.columns(3)
    k1.metric("Strong Matches", strong_count)
    k2.metric("Developing Skills", developing_count)
    k3.metric("Priority Gaps", priority_count)

    chart_l, chart_r = st.columns(2)
    with chart_l:
        st.plotly_chart(plot_skill_radar(gap_df, top_career), width="stretch")
    with chart_r:
        st.plotly_chart(plot_skill_gap_bars(gap_df), width="stretch")

    with st.expander("View Full Skill Comparison Table (All 13 Skills)", expanded=False):
        display_gap = gap_df.drop(columns=["skill_key"])
        st.dataframe(display_gap, hide_index=True, width="stretch")

# ---------------------------------------------------------------------------
# Personalized 12-Week Learning Roadmap
# ---------------------------------------------------------------------------
st.divider()
st.subheader(f"Personalized Learning Roadmap — {top_career}")

if gap_df is not None:
    priority_skills = gap_df[
        (gap_df["Role Focus"] == "Core") & (gap_df["Gap"] >= 0.4)
    ]
    if not priority_skills.empty:
        top_focus = ", ".join(
            f"**{r['Skill']}** (you: {int(r['Your Rating'])}/5, avg: {r['Dataset Avg']:.1f})"
            for _, r in priority_skills.head(4).iterrows()
        )
        st.info(f"🎯 **Start here first:** Prioritize {top_focus} to close your largest core gaps.")
    else:
        st.success(
            "🌟 **Strong foundation!** Your core skill ratings meet or exceed the "
            "dataset averages for this role. Focus on hands-on projects and interview prep."
        )

roadmap_phases = career_meta.get("roadmap", [])
if roadmap_phases:
    p_cols = st.columns(len(roadmap_phases))
    for col, (phase_title, steps) in zip(p_cols, roadmap_phases):
        with col:
            items_html = "".join(
                f"<li style='margin-bottom:0.4rem;'>{step}</li>" for step in steps
            )
            st.markdown(
                f"""
                <div class="cp-card">
                    <div class="cp-card-title" style="color:#2563EB; opacity:1;">{phase_title}</div>
                    <ul style="padding-left:1.15rem; margin:0.55rem 0 0 0; font-size:0.9rem; line-height:1.45;">
                        {items_html}
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )

# ---------------------------------------------------------------------------
# Downloadable Career Recommendation Report
# ---------------------------------------------------------------------------
st.divider()
st.subheader("Download Your Career Report")
st.write("Save your recommendation, top 3 matches, skill gap breakdown, and learning roadmap.")

if gap_df is not None:
    safe_file_name = (
        "".join(ch for ch in student_name_val.replace(" ", "_") if ch.isalnum() or ch == "_")
        or "Student"
    )
    txt_report = generate_text_report(
        student_name=student_name_val,
        education=education_val,
        interest=interest_val,
        skills=skills_val,
        prediction=prediction,
        gap_df=gap_df,
    )
    html_report = generate_html_report(
        student_name=student_name_val,
        education=education_val,
        interest=interest_val,
        prediction=prediction,
        gap_df=gap_df,
    )

    dl1, dl2, _ = st.columns([1.3, 1.4, 2.3])
    with dl1:
        st.download_button(
            label="📄 Download Report (.txt)",
            data=txt_report.encode("utf-8"),
            file_name=f"AI_CareerPath_Report_{safe_file_name}.txt",
            mime="text/plain",
            type="primary",
            width="stretch",
        )
    with dl2:
        st.download_button(
            label="🖨️ Printable Report (.html)",
            data=html_report.encode("utf-8"),
            file_name=f"AI_CareerPath_Report_{safe_file_name}.html",
            mime="text/html",
            width="stretch",
            help="Open in your browser and press Ctrl+P → Save as PDF for a formatted PDF copy.",
        )

render_synthetic_disclaimer()

with st.sidebar:
    st.markdown("### 🧭 AI CareerPath")
    st.caption("Model Input Features Used:")
    st.caption(", ".join(FEATURE_COLUMNS))
