"""
AI CareerPath - Shared Utilities Module

Centralizes:
- Loading the existing dataset and trained Scikit-learn pipeline (read-only)
- Reading exact feature names and order from train_model.py
- Input validation and prediction helpers (predict + predict_proba)
- Real dataset-backed skill gap analysis and personalized learning roadmaps
- Plotly chart builders and downloadable report generation
- Shared visual styling (CSS) for a modern, responsive Streamlit UI
"""

from datetime import datetime
import html
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

# Read the exact feature definitions and file paths directly from train_model.py
from train_model import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    FEATURE_COLUMNS,
    MODEL_PATH,
    NUMERICAL_FEATURES,
    TARGET_COLUMN,
)

# ---------------------------------------------------------------------------
# Human-friendly labels and grouping for the 13 skill sliders
# ---------------------------------------------------------------------------
SKILL_LABELS: dict[str, str] = {
    "python": "Python",
    "java": "Java",
    "html_css": "HTML & CSS",
    "javascript": "JavaScript",
    "sql": "SQL & Databases",
    "statistics": "Statistics",
    "networking": "Networking",
    "linux": "Linux / CLI",
    "cybersecurity": "Cybersecurity",
    "cloud_computing": "Cloud Computing",
    "machine_learning": "Machine Learning",
    "communication": "Communication",
    "problem_solving": "Problem Solving",
}

SKILL_GROUPS: dict[str, list[str]] = {
    "Programming & Web": ["python", "java", "html_css", "javascript", "sql"],
    "Data, Cloud & Security": [
        "statistics",
        "machine_learning",
        "networking",
        "linux",
        "cybersecurity",
        "cloud_computing",
    ],
    "Core Professional Skills": ["communication", "problem_solving"],
}

# Career descriptions, core focus skills, and structured learning roadmaps
CAREER_INFO: dict[str, dict[str, Any]] = {
    "Data Scientist": {
        "icon": "📊",
        "tagline": "Turns raw data into actionable insights, statistical models, and business decisions.",
        "core_skills": ["statistics", "python", "sql", "machine_learning", "communication", "problem_solving"],
        "roadmap": [
            ("Phase 1 · Foundations (Weeks 1–4)", [
                "Master Python fundamentals, Pandas DataFrames, and NumPy arrays.",
                "Strengthen descriptive & inferential statistics, probability, and hypothesis testing.",
                "Practice SQL joins, aggregations, window functions, and data cleaning.",
            ]),
            ("Phase 2 · Core Modeling (Weeks 5–8)", [
                "Build regression, classification, and clustering models with Scikit-learn.",
                "Learn feature engineering, cross-validation, and evaluation metrics.",
                "Create clear storytelling dashboards using Plotly, Matplotlib, or Power BI.",
            ]),
            ("Phase 3 · Portfolio & Internships (Weeks 9–12)", [
                "Complete 2 end-to-end projects (EDA → model → insights) with public READMEs.",
                "Practice explaining technical findings to non-technical stakeholders.",
                "Publish notebooks/apps on GitHub and apply for Data Analyst / Data Science internships.",
            ]),
        ],
    },
    "Web Developer": {
        "icon": "🌐",
        "tagline": "Designs and builds fast, accessible, responsive websites and full-stack web apps.",
        "core_skills": ["html_css", "javascript", "sql", "communication", "problem_solving", "cloud_computing"],
        "roadmap": [
            ("Phase 1 · Frontend Basics (Weeks 1–4)", [
                "Master semantic HTML5, responsive CSS (Flexbox/Grid), and accessibility basics.",
                "Learn modern JavaScript (ES6+, DOM manipulation, async/await, Fetch API).",
                "Build 2 responsive static sites (portfolio page, landing page).",
            ]),
            ("Phase 2 · Full-Stack & Frameworks (Weeks 5–8)", [
                "Learn a frontend framework (React, Vue, or Next.js) and state management.",
                "Build REST APIs using Node.js/Express, Django, or FastAPI with SQL databases.",
                "Practice Git workflows, authentication basics, and debugging in browser DevTools.",
            ]),
            ("Phase 3 · Portfolio & Deployment (Weeks 9–12)", [
                "Deploy a full-stack CRUD web app using a cloud host (Render, Vercel, or Netlify).",
                "Polish mobile responsiveness, performance, and UI consistency.",
                "Showcase live links and source code on GitHub and apply for Web Dev internships.",
            ]),
        ],
    },
    "Cybersecurity Analyst": {
        "icon": "🛡️",
        "tagline": "Protects networks, systems, and cloud environments from cyber threats and vulnerabilities.",
        "core_skills": ["cybersecurity", "networking", "linux", "problem_solving", "python", "cloud_computing"],
        "roadmap": [
            ("Phase 1 · Systems & Networking (Weeks 1–4)", [
                "Learn TCP/IP, DNS, HTTP/HTTPS, firewalls, VPNs, and subnetting fundamentals.",
                "Get comfortable with Linux CLI, permissions, logs, and basic shell scripting.",
                "Study the CIA triad, OWASP Top 10, and common attack vectors.",
            ]),
            ("Phase 2 · Security Operations (Weeks 5–8)", [
                "Practice packet analysis (Wireshark), vulnerability scanning, and SIEM concepts.",
                "Automate small security checks and log parsing using Python.",
                "Train safely in legal hands-on labs (TryHackMe, Hack The Box Academy, PortSwigger).",
            ]),
            ("Phase 3 · Certifications & Projects (Weeks 9–12)", [
                "Document a home-lab SIEM or web-security audit write-up on GitHub.",
                "Prepare for beginner credentials (e.g., CompTIA Security+, Google Cybersecurity).",
                "Apply for SOC Analyst, Security Intern, or IT Security roles.",
            ]),
        ],
    },
    "AI/ML Engineer": {
        "icon": "🤖",
        "tagline": "Builds, evaluates, and deploys machine learning and AI systems into production apps.",
        "core_skills": ["machine_learning", "python", "statistics", "problem_solving", "linux", "cloud_computing"],
        "roadmap": [
            ("Phase 1 · Math & Python Core (Weeks 1–4)", [
                "Strengthen Python OOP, data structures, linear algebra, and probability.",
                "Master Pandas, NumPy, and clean data preprocessing pipelines.",
                "Practice Git, virtual environments, and reproducible experiments.",
            ]),
            ("Phase 2 · ML & Deep Learning (Weeks 5–8)", [
                "Build tabular, NLP, or computer vision models with Scikit-learn and PyTorch.",
                "Understand overfitting, hyperparameter tuning, and error analysis deeply.",
                "Learn Linux basics and Docker containers for packaging ML models.",
            ]),
            ("Phase 3 · MLOps & Deployment (Weeks 9–12)", [
                "Serve a trained model through an API (FastAPI) or web app (Streamlit).",
                "Deploy a demo on cloud infrastructure and monitor predictions.",
                "Document model cards, datasets, and limitations clearly in your portfolio.",
            ]),
        ],
    },
    "Cloud Engineer": {
        "icon": "☁️",
        "tagline": "Architects, automates, and maintains scalable, reliable cloud infrastructure.",
        "core_skills": ["cloud_computing", "linux", "networking", "cybersecurity", "python", "problem_solving"],
        "roadmap": [
            ("Phase 1 · Linux & Networking (Weeks 1–4)", [
                "Master Linux administration, SSH, systemd, storage, and Bash scripting.",
                "Understand IP addressing, routing, load balancing, DNS, and TLS certificates.",
                "Write simple automation utilities in Python.",
            ]),
            ("Phase 2 · Cloud & Containers (Weeks 5–8)", [
                "Learn core services on AWS, Azure, or GCP (compute, storage, IAM, VPC).",
                "Containerize web/API applications using Docker and Docker Compose.",
                "Explore CI/CD pipelines (GitHub Actions) and Infrastructure as Code (Terraform).",
            ]),
            ("Phase 3 · Reliability & Certifications (Weeks 9–12)", [
                "Deploy a monitored multi-container app using free-tier cloud resources.",
                "Prepare for an entry-level certification (AWS Cloud Practitioner / Azure AZ-900).",
                "Build a clear architecture diagram + Terraform repo for Cloud/DevOps internships.",
            ]),
        ],
    },
    "Software Developer": {
        "icon": "💻",
        "tagline": "Designs, writes, tests, and maintains reliable software applications and backend systems.",
        "core_skills": ["java", "python", "sql", "problem_solving", "javascript", "communication"],
        "roadmap": [
            ("Phase 1 · Programming & DSA (Weeks 1–4)", [
                "Strengthen OOP principles, clean code, and exception handling in Java or Python.",
                "Practice core Data Structures & Algorithms (arrays, hash maps, trees, graphs).",
                "Master Git branching, pull requests, and code reviews.",
            ]),
            ("Phase 2 · Databases & Backend Design (Weeks 5–8)", [
                "Design normalized SQL schemas, indexes, and efficient queries.",
                "Build modular REST APIs with automated unit tests and clear API docs.",
                "Learn basic frontend integration (HTML/CSS/JavaScript) for full feature delivery.",
            ]),
            ("Phase 3 · Engineering Projects & Prep (Weeks 9–12)", [
                "Ship a tested end-to-end software project with documentation and issue tracking.",
                "Practice system design fundamentals and collaborative problem-solving.",
                "Apply for Software Developer / Backend Engineering internships.",
            ]),
        ],
    },
}

# Cohesive accessible color palette (works smoothly on light & dark Streamlit themes)
PRIMARY_COLOR = "#2563EB"
ACCENT_COLOR = "#0EA5E9"
SUCCESS_COLOR = "#10B981"
WARNING_COLOR = "#F59E0B"
DANGER_COLOR = "#EF4444"
MUTED_SLATE = "#64748B"


def inject_custom_css() -> None:
    """Apply clean, modern, responsive CSS that respects Streamlit light/dark mode."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 3rem;
            max-width: 1180px;
        }
        .cp-hero {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 55%, #0EA5E9 100%);
            border-radius: 18px;
            padding: 2rem 2.2rem;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 28px rgba(37, 99, 235, 0.22);
        }
        .cp-hero-badge {
            display: inline-block;
            background: rgba(255, 255, 255, 0.18);
            border: 1px solid rgba(255, 255, 255, 0.30);
            color: #FFFFFF;
            padding: 0.25rem 0.75rem;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            margin-bottom: 0.7rem;
        }
        .cp-hero h1 {
            color: #FFFFFF !important;
            font-size: 2.25rem;
            font-weight: 800;
            margin: 0 0 0.45rem 0;
            line-height: 1.15;
        }
        .cp-hero p {
            color: rgba(255, 255, 255, 0.92);
            font-size: 1.02rem;
            margin: 0;
            max-width: 720px;
            line-height: 1.5;
        }
        .cp-card {
            background: var(--secondary-background-color);
            border: 1px solid rgba(148, 163, 184, 0.26);
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            height: 100%;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
        }
        .cp-card-title {
            font-size: 0.85rem;
            font-weight: 600;
            opacity: 0.78;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .cp-card-value {
            font-size: 1.65rem;
            font-weight: 800;
            line-height: 1.2;
            margin-bottom: 0.2rem;
        }
        .cp-card-sub {
            font-size: 0.84rem;
            opacity: 0.75;
            margin: 0;
        }
        .cp-result-banner {
            background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 65%, #2563EB 100%);
            border-radius: 16px;
            padding: 1.5rem 1.8rem;
            color: #FFFFFF;
            margin-bottom: 1.1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.2);
        }
        .cp-result-banner h2 {
            color: #FFFFFF !important;
            margin: 0.25rem 0 0.4rem 0;
            font-size: 1.9rem;
            font-weight: 800;
        }
        .cp-result-banner p {
            color: rgba(255, 255, 255, 0.9);
            margin: 0;
            font-size: 0.98rem;
        }
        .cp-disclaimer {
            border-left: 4px solid #F59E0B;
            background: rgba(245, 158, 11, 0.10);
            border-radius: 0 10px 10px 0;
            padding: 0.75rem 1rem;
            font-size: 0.88rem;
            line-height: 1.45;
            margin-top: 0.75rem;
        }
        .cp-step-num {
            display: inline-flex;
            align-items: center;
            justify-content: center;
            width: 28px;
            height: 28px;
            border-radius: 999px;
            background: #2563EB;
            color: #FFFFFF;
            font-weight: 700;
            font-size: 0.85rem;
            margin-bottom: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_synthetic_disclaimer() -> None:
    """Display a clear, honest educational disclaimer about the synthetic dataset."""
    st.markdown(
        """
        <div class="cp-disclaimer">
            <strong>Educational Notice:</strong> This model was trained on a
            <strong>synthetic educational dataset</strong> (<code>data/career_dataset.csv</code>,
            300 balanced profiles). Its recommendations and evaluation metrics demonstrate
            the end-to-end machine learning workflow and should be used for learning and
            exploration—<strong>not</strong> as a guaranteed real-world career assessment.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Cached Read-Only Loaders for Dataset & Trained Pipeline
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def load_trained_model() -> tuple[Any | None, str | None]:
    """Load the existing serialized Scikit-learn pipeline from models/career_model.pkl."""
    if not Path(MODEL_PATH).exists():
        return (
            None,
            f"Trained model not found at `{MODEL_PATH}`. "
            "Run `python train_model.py` first to generate `models/career_model.pkl`.",
        )

    try:
        model = joblib.load(MODEL_PATH)
    except Exception as exc:
        return (
            None,
            f"Could not load `{MODEL_PATH}`: {exc}. "
            "Make sure you launched Streamlit using the same Python environment "
            "that trained the model (e.g., `.venv\\Scripts\\python.exe -m streamlit run app.py`).",
        )

    # Verify required prediction methods exist
    if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
        return (
            None,
            "The loaded object does not support `predict` and `predict_proba`. "
            "Please verify `models/career_model.pkl` contains the trained Random Forest pipeline.",
        )

    # Verify feature compatibility against train_model.py
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        if expected != list(FEATURE_COLUMNS):
            return (
                None,
                "Model feature mismatch detected. "
                f"Model expects {expected}, while `train_model.py` defines {FEATURE_COLUMNS}.",
            )

    return model, None


@st.cache_data(show_spinner=False)
def load_dataset() -> tuple[pd.DataFrame | None, str | None]:
    """Load the existing CSV dataset in read-only mode."""
    if not Path(DATA_PATH).exists():
        return (
            None,
            f"Dataset not found at `{DATA_PATH}`. "
            "Please make sure `data/career_dataset.csv` is present in the project folder.",
        )

    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as exc:
        return None, f"Could not read `{DATA_PATH}`: {exc}"

    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required - set(df.columns))
    if missing:
        return None, f"Dataset is missing required column(s): {', '.join(missing)}"

    return df, None


def get_category_options(model: Any, df: pd.DataFrame | None) -> tuple[list[str], list[str]]:
    """Retrieve valid education and interest options directly from model/dataset."""
    education_opts: list[str] = []
    interest_opts: list[str] = []

    # Prefer the exact categories learned by the fitted OneHotEncoder
    try:
        ohe = model.named_steps["preprocessor"].named_transformers_["categorical"]
        if len(ohe.categories_) == 2:
            education_opts = sorted(str(v) for v in ohe.categories_[0])
            interest_opts = sorted(str(v) for v in ohe.categories_[1])
    except Exception:
        pass

    # Fallback to dataset unique values if needed
    if not education_opts and df is not None:
        education_opts = sorted(df["education"].dropna().astype(str).unique().tolist())
    if not interest_opts and df is not None:
        interest_opts = sorted(df["interest"].dropna().astype(str).unique().tolist())

    return education_opts, interest_opts


@st.cache_data(show_spinner=False)
def compute_career_benchmarks(df: pd.DataFrame) -> pd.DataFrame:
    """Compute real average skill ratings per career from the dataset."""
    return df.groupby(TARGET_COLUMN)[NUMERICAL_FEATURES].mean().round(2)


@st.cache_data(show_spinner=False)
def evaluate_existing_model(_model: Any, df: pd.DataFrame) -> dict[str, Any]:
    """Evaluate the loaded pipeline on the exact stratified 80/20 test split from train_model.py."""
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Exact same split parameters as train_model.py (read-only evaluation, no retraining)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    y_pred = _model.predict(X_test)
    labels = sorted(y.unique())

    return {
        "total_records": len(df),
        "test_records": len(X_test),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_test, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y_test, y_pred, average="weighted", zero_division=0)),
        "report_dict": classification_report(
            y_test, y_pred, labels=labels, output_dict=True, zero_division=0
        ),
    }


# ---------------------------------------------------------------------------
# Validation & Prediction Helpers
# ---------------------------------------------------------------------------
def validate_profile_input(
    education: str,
    interest: str,
    skills: dict[str, int],
    student_name: str = "",
) -> tuple[bool, str | None, pd.DataFrame | None]:
    """Validate form inputs and build a DataFrame in the exact FEATURE_COLUMNS order."""
    if len(student_name.strip()) > 80:
        return False, "Student name must be 80 characters or fewer.", None

    if not education or not str(education).strip():
        return False, "Please select your education background.", None

    if not interest or not str(interest).strip():
        return False, "Please select your primary area of interest.", None

    row: dict[str, Any] = {
        "education": str(education).strip(),
        "interest": str(interest).strip(),
    }

    for skill in NUMERICAL_FEATURES:
        if skill not in skills:
            return False, f"Missing skill rating for `{SKILL_LABELS.get(skill, skill)}`.", None
        val = skills[skill]
        if isinstance(val, bool) or not isinstance(val, int):
            return (
                False,
                f"Skill rating for `{SKILL_LABELS.get(skill, skill)}` must be a whole number.",
                None,
            )
        if not (1 <= val <= 5):
            return (
                False,
                f"Skill rating for `{SKILL_LABELS.get(skill, skill)}` must be between 1 and 5.",
                None,
            )
        row[skill] = val

    # Explicitly preserve the exact feature name list and order from train_model.py
    input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    return True, None, input_df


def predict_careers(model: Any, input_df: pd.DataFrame) -> dict[str, Any]:
    """Run prediction and return predicted career plus sorted probability table."""
    predicted_career = str(model.predict(input_df)[0])
    probabilities = model.predict_proba(input_df)[0]
    classes = [str(c) for c in model.classes_]

    prob_df = (
        pd.DataFrame({"Career": classes, "Probability": probabilities})
        .sort_values("Probability", ascending=False)
        .reset_index(drop=True)
    )
    prob_df["Match (%)"] = (prob_df["Probability"] * 100).round(1)
    prob_df["Rank"] = prob_df.index + 1

    return {
        "predicted_career": predicted_career,
        "top_3": prob_df.head(3).copy(),
        "all_probs": prob_df,
    }


def build_skill_gap_df(
    skills: dict[str, int],
    benchmarks: pd.DataFrame,
    career: str,
) -> pd.DataFrame:
    """Compare student ratings against actual dataset averages for a target career."""
    core_skills = CAREER_INFO.get(career, {}).get("core_skills", NUMERICAL_FEATURES)
    target_means = benchmarks.loc[career]

    rows = []
    for skill in NUMERICAL_FEATURES:
        user_val = int(skills[skill])
        bench_val = round(float(target_means[skill]), 2)
        gap = round(bench_val - user_val, 2)

        if gap >= 1.25:
            status = "Priority Gap"
        elif gap >= 0.4:
            status = "Developing"
        else:
            status = "Strong Match"

        rows.append(
            {
                "skill_key": skill,
                "Skill": SKILL_LABELS.get(skill, skill),
                "Role Focus": "Core" if skill in core_skills else "Supporting",
                "Your Rating": user_val,
                "Dataset Avg": bench_val,
                "Gap": gap,
                "Status": status,
            }
        )

    gap_df = pd.DataFrame(rows)
    # Sort core skills with biggest gaps first for clear actionability
    gap_df["focus_order"] = (gap_df["Role Focus"] != "Core").astype(int)
    gap_df = gap_df.sort_values(
        by=["focus_order", "Gap"], ascending=[True, False]
    ).drop(columns=["focus_order"]).reset_index(drop=True)
    return gap_df


# ---------------------------------------------------------------------------
# Plotly Chart Builders
# ---------------------------------------------------------------------------
def plot_probability_chart(prob_df: pd.DataFrame, predicted_career: str) -> go.Figure:
    """Horizontal bar chart displaying model match probabilities for all careers."""
    ordered = prob_df.sort_values("Probability", ascending=True).copy()
    colors = [
        PRIMARY_COLOR if c == predicted_career else "#94A3B8"
        for c in ordered["Career"]
    ]

    fig = go.Figure(
        go.Bar(
            x=ordered["Match (%)"],
            y=ordered["Career"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            text=[f"{v:.1f}%" for v in ordered["Match (%)"]],
            textposition="outside",
            hovertemplate="<b>%{y}</b><br>Model probability: %{x:.1f}%<extra></extra>",
        )
    )
    max_val = max(float(ordered["Match (%)"].max()), 10.0)
    fig.update_layout(
        title="Model Match Probabilities Across All Careers",
        xaxis=dict(title="Predicted Probability (%)", range=[0, min(108, max_val + 16)]),
        yaxis=dict(title=""),
        height=340,
        margin=dict(l=10, r=25, t=48, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.2)")
    return fig


def plot_skill_radar(gap_df: pd.DataFrame, career: str) -> go.Figure:
    """Radar chart comparing student's ratings vs. target career dataset averages."""
    # Order radar cleanly by core focus skills first (top 8 for maximum legibility)
    core_first = gap_df.head(8).copy()
    labels = core_first["Skill"].tolist()
    user_vals = core_first["Your Rating"].tolist()
    bench_vals = core_first["Dataset Avg"].tolist()

    # Close the polygon loop
    labels_closed = labels + [labels[0]]
    user_closed = user_vals + [user_vals[0]]
    bench_closed = bench_vals + [bench_vals[0]]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=bench_closed,
            theta=labels_closed,
            fill="toself",
            fillcolor="rgba(14, 165, 233, 0.16)",
            line=dict(color=ACCENT_COLOR, width=2, dash="dash"),
            name=f"{career} Avg (Dataset)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=user_closed,
            theta=labels_closed,
            fill="toself",
            fillcolor="rgba(37, 99, 235, 0.25)",
            line=dict(color=PRIMARY_COLOR, width=2.5),
            name="Your Rating",
        )
    )
    fig.update_layout(
        title=f"Skill Profile vs. {career} Average",
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, range=[0, 5], tickvals=[1, 2, 3, 4, 5]),
        ),
        height=390,
        margin=dict(l=45, r=45, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def plot_skill_gap_bars(gap_df: pd.DataFrame) -> go.Figure:
    """Horizontal diverging bar chart showing skill gaps (dataset avg minus user rating)."""
    subset = gap_df[gap_df["Role Focus"] == "Core"].copy()
    subset = subset.sort_values("Gap", ascending=True)

    color_map = {
        "Priority Gap": DANGER_COLOR,
        "Developing": WARNING_COLOR,
        "Strong Match": SUCCESS_COLOR,
    }
    colors = [color_map.get(s, MUTED_SLATE) for s in subset["Status"]]

    fig = go.Figure(
        go.Bar(
            x=subset["Gap"],
            y=subset["Skill"],
            orientation="h",
            marker=dict(color=colors),
            text=[f"{g:+.2f}" for g in subset["Gap"]],
            textposition="outside",
            hovertemplate=(
                "<b>%{y}</b><br>Gap (Avg − You): %{x:+.2f}<br>"
                "Negative = above dataset average<extra></extra>"
            ),
        )
    )
    min_x = min(float(subset["Gap"].min()), -0.5) - 0.6
    max_x = max(float(subset["Gap"].max()), 0.5) + 0.6
    fig.add_vline(x=0, line_width=1.5, line_color="rgba(148,163,184,0.8)")
    fig.update_layout(
        title="Core Skill Gaps (Positive = Area to Improve)",
        xaxis=dict(title="Dataset Avg − Your Rating", range=[min_x, max_x]),
        yaxis=dict(title=""),
        height=390,
        margin=dict(l=10, r=25, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(showgrid=True, gridcolor="rgba(148,163,184,0.2)")
    return fig


def plot_career_distribution(df: pd.DataFrame) -> go.Figure:
    """Bar chart showing the actual record count per career in career_dataset.csv."""
    counts = df[TARGET_COLUMN].value_counts().sort_index().reset_index()
    counts.columns = ["Career", "Students"]

    fig = go.Figure(
        go.Bar(
            x=counts["Career"],
            y=counts["Students"],
            marker=dict(color=PRIMARY_COLOR),
            text=counts["Students"],
            textposition="outside",
            hovertemplate="<b>%{x}</b><br>Records: %{y}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Training Dataset Distribution (Career Categories)",
        xaxis=dict(title="", tickangle=-18),
        yaxis=dict(title="Student Profiles", range=[0, int(counts["Students"].max()) + 12]),
        height=320,
        margin=dict(l=10, r=15, t=48, b=55),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(showgrid=True, gridcolor="rgba(148,163,184,0.2)")
    return fig


def plot_dataset_skill_heatmap(benchmarks: pd.DataFrame) -> go.Figure:
    """Heatmap displaying actual mean skill ratings per career from the dataset."""
    z_df = benchmarks.copy()
    z_df.columns = [SKILL_LABELS.get(c, c) for c in z_df.columns]

    fig = go.Figure(
        data=go.Heatmap(
            z=z_df.values,
            x=z_df.columns.tolist(),
            y=z_df.index.tolist(),
            colorscale="Blues",
            zmin=1,
            zmax=5,
            text=z_df.round(1).values,
            texttemplate="%{text}",
            hovertemplate="<b>%{y}</b><br>%{x}: %{z:.2f} / 5<extra></extra>",
            colorbar=dict(title="Avg Rating"),
        )
    )
    fig.update_layout(
        title="Average Skill Ratings by Career (From Dataset)",
        xaxis=dict(tickangle=-28),
        height=340,
        margin=dict(l=10, r=15, t=48, b=75),
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# ---------------------------------------------------------------------------
# Downloadable Report Builders (Markdown/TXT + Printable HTML)
# ---------------------------------------------------------------------------
def generate_text_report(
    student_name: str,
    education: str,
    interest: str,
    skills: dict[str, int],
    prediction: dict[str, Any],
    gap_df: pd.DataFrame,
) -> str:
    """Create a clean, readable plain-text/Markdown career recommendation report."""
    top_career = prediction["predicted_career"]
    top_3 = prediction["top_3"]
    info = CAREER_INFO.get(top_career, {})
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    display_name = student_name.strip() if student_name.strip() else "Student"

    lines = [
        "============================================================",
        "AI CAREERPATH — CAREER RECOMMENDATION REPORT",
        "============================================================",
        f"Generated For : {display_name}",
        f"Generated On  : {timestamp}",
        f"Education     : {education}",
        f"Interest Area : {interest}",
        "",
        "------------------------------------------------------------",
        "TOP RECOMMENDATION",
        "------------------------------------------------------------",
        f"Primary Career: {top_career}",
        f"Summary       : {info.get('tagline', '')}",
        "",
        "Top 3 Career Matches (Model Probability):",
    ]
    for _, row in top_3.iterrows():
        lines.append(f"  {int(row['Rank'])}. {row['Career']:<24} {row['Match (%)']:.1f}%")

    lines += [
        "",
        "------------------------------------------------------------",
        "SKILL INPUT PROFILE (Scale: 1 to 5)",
        "------------------------------------------------------------",
    ]
    for skill in NUMERICAL_FEATURES:
        lines.append(f"  - {SKILL_LABELS.get(skill, skill):<22}: {skills[skill]}/5")

    lines += [
        "",
        "------------------------------------------------------------",
        f"SKILL GAP ANALYSIS — {top_career.upper()}",
        "------------------------------------------------------------",
        f"  {'Skill':<20} {'Focus':<11} {'You':>4} {'Avg':>6} {'Gap':>7}  Status",
    ]
    for _, row in gap_df.iterrows():
        lines.append(
            f"  {row['Skill']:<20} {row['Role Focus']:<11} "
            f"{int(row['Your Rating']):>4} {row['Dataset Avg']:>6.2f} "
            f"{row['Gap']:>+7.2f}  {row['Status']}"
        )

    lines += [
        "",
        "------------------------------------------------------------",
        f"PERSONALIZED LEARNING ROADMAP — {top_career.upper()}",
        "------------------------------------------------------------",
    ]
    priority_gaps = gap_df[
        (gap_df["Role Focus"] == "Core") & (gap_df["Gap"] >= 0.4)
    ]["Skill"].tolist()
    if priority_gaps:
        lines.append(f"Priority skills to focus on first: {', '.join(priority_gaps)}")
        lines.append("")
    for phase_title, steps in info.get("roadmap", []):
        lines.append(phase_title)
        for step in steps:
            lines.append(f"  * {step}")
        lines.append("")

    lines += [
        "------------------------------------------------------------",
        "DISCLAIMER",
        "------------------------------------------------------------",
        "This report was generated by a Random Forest model trained on a",
        "synthetic educational dataset (data/career_dataset.csv, 300 rows).",
        "Results are for academic demonstration and self-exploration only,",
        "and do not represent guaranteed real-world career outcomes.",
        "============================================================",
    ]
    return "\n".join(lines)


def generate_html_report(
    student_name: str,
    education: str,
    interest: str,
    prediction: dict[str, Any],
    gap_df: pd.DataFrame,
) -> str:
    """Create a polished standalone HTML report (can be printed to PDF from any browser)."""
    top_career = prediction["predicted_career"]
    top_3 = prediction["top_3"]
    info = CAREER_INFO.get(top_career, {})
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    safe_name = html.escape(student_name.strip() if student_name.strip() else "Student")
    safe_edu = html.escape(education)
    safe_int = html.escape(interest)
    safe_career = html.escape(top_career)

    top3_rows = "".join(
        f"<tr><td>#{int(r['Rank'])}</td><td><strong>{html.escape(r['Career'])}</strong></td>"
        f"<td style='text-align:right'>{r['Match (%)']:.1f}%</td></tr>"
        for _, r in top_3.iterrows()
    )
    gap_rows = "".join(
        f"<tr><td>{html.escape(r['Skill'])}</td><td>{html.escape(r['Role Focus'])}</td>"
        f"<td style='text-align:center'>{int(r['Your Rating'])}/5</td>"
        f"<td style='text-align:center'>{r['Dataset Avg']:.2f}</td>"
        f"<td style='text-align:center'>{r['Gap']:+.2f}</td>"
        f"<td>{html.escape(r['Status'])}</td></tr>"
        for _, r in gap_df.iterrows()
    )
    roadmap_html = "".join(
        f"<div class='phase'><h4>{html.escape(title)}</h4><ul>"
        + "".join(f"<li>{html.escape(step)}</li>" for step in steps)
        + "</ul></div>"
        for title, steps in info.get("roadmap", [])
    )

    priority_gaps = gap_df[
        (gap_df["Role Focus"] == "Core") & (gap_df["Gap"] >= 0.4)
    ]["Skill"].tolist()
    priority_note = (
        f"<p><strong>Priority skills to strengthen first:</strong> "
        f"{html.escape(', '.join(priority_gaps))}</p>"
        if priority_gaps
        else "<p><strong>Great alignment!</strong> Your core skills meet or exceed the dataset averages for this role.</p>"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>AI CareerPath Report - {safe_name}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; color: #0F172A; max-width: 820px; margin: 28px auto; padding: 0 20px; line-height: 1.5; }}
  .header {{ background: linear-gradient(135deg, #1E3A8A, #2563EB); color: #fff; padding: 26px 28px; border-radius: 14px; }}
  .header h1 {{ margin: 0 0 6px 0; font-size: 26px; }}
  .meta {{ font-size: 14px; opacity: 0.92; margin: 0; }}
  h2 {{ color: #1E3A8A; border-bottom: 2px solid #E2E8F0; padding-bottom: 6px; margin-top: 28px; font-size: 19px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }}
  th, td {{ border-bottom: 1px solid #E2E8F0; padding: 8px 10px; text-align: left; }}
  th {{ background: #F1F5F9; }}
  .phase {{ background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 12px 16px; margin-bottom: 12px; }}
  .phase h4 {{ margin: 0 0 6px 0; color: #1D4ED8; }}
  .phase ul {{ margin: 0; padding-left: 20px; }}
  .disclaimer {{ background: #FFFBEB; border-left: 4px solid #F59E0B; padding: 12px 14px; margin-top: 26px; font-size: 13px; border-radius: 0 8px 8px 0; }}
  @media print {{ body {{ margin: 0; }} }}
</style>
</head>
<body>
  <div class="header">
    <h1>AI CareerPath — Career Recommendation Report</h1>
    <p class="meta">Student: <strong>{safe_name}</strong> · Education: {safe_edu} · Interest: {safe_int} · Generated: {timestamp}</p>
  </div>
  <h2>Top Recommended Career: {safe_career}</h2>
  <p>{html.escape(info.get('tagline', ''))}</p>
  <table>
    <thead><tr><th>Rank</th><th>Career Role</th><th style="text-align:right">Match Probability</th></tr></thead>
    <tbody>{top3_rows}</tbody>
  </table>
  <h2>Skill Gap Analysis (vs. Dataset Averages)</h2>
  <table>
    <thead><tr><th>Skill</th><th>Focus</th><th style="text-align:center">Your Rating</th><th style="text-align:center">Dataset Avg</th><th style="text-align:center">Gap</th><th>Status</th></tr></thead>
    <tbody>{gap_rows}</tbody>
  </table>
  <h2>Personalized Learning Roadmap</h2>
  {priority_note}
  {roadmap_html}
  <div class="disclaimer">
    <strong>Educational Notice:</strong> Predictions come from a Random Forest model trained on a
    <strong>synthetic educational dataset</strong> (<code>data/career_dataset.csv</code>, 300 rows).
    Use this report for learning and exploration only—not as a definitive real-world career prediction.
  </div>
</body>
</html>"""
