"""
AI CareerPath - Model Training Script (Step 4)

Trains a Random Forest Classifier pipeline on data/career_dataset.csv,
evaluates its performance on a stratified 80/20 train-test split, and saves
the full preprocessing + model pipeline to models/career_model.pkl.

Run with:
    python train_model.py
"""

from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ---------------------------------------------------------------------------
# Configuration: paths, feature lists, and validation constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "career_dataset.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "career_model.pkl"

# Categorical features (will be one-hot encoded)
CATEGORICAL_FEATURES = ["education", "interest"]

# Numerical skill rating features (must be integers from 1 to 5)
NUMERICAL_FEATURES = [
    "python",
    "java",
    "html_css",
    "javascript",
    "sql",
    "statistics",
    "networking",
    "linux",
    "cybersecurity",
    "cloud_computing",
    "machine_learning",
    "communication",
    "problem_solving",
]

# Complete feature list used for training (student_id is intentionally excluded)
FEATURE_COLUMNS = CATEGORICAL_FEATURES + NUMERICAL_FEATURES
TARGET_COLUMN = "career"
MIN_RECORDS_PER_CLASS = 5


def load_and_validate_dataset(data_path: Path) -> pd.DataFrame:
    """Load the CSV dataset and run data quality validation checks."""
    # 1. Check that the dataset file exists
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{data_path}'. "
            "Please make sure data/career_dataset.csv exists before training."
        )

    # 2. Load the CSV into a pandas DataFrame
    try:
        df = pd.read_csv(data_path)
    except Exception as exc:
        raise ValueError(f"Failed to read CSV file '{data_path}': {exc}") from exc

    if df.empty:
        raise ValueError("The dataset is empty. Cannot train a model.")

    # 3. Verify that all required feature columns and the target column exist
    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' is missing from the dataset."
        )

    missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"Missing required feature column(s): {', '.join(missing_columns)}"
        )

    # 4. Check for missing values in training features and target
    required_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    missing_counts = df[required_columns].isna().sum()
    columns_with_nulls = missing_counts[missing_counts > 0]
    if not columns_with_nulls.empty:
        details = ", ".join(
            f"{col}: {int(count)}" for col, count in columns_with_nulls.items()
        )
        raise ValueError(
            f"Missing values found in training features/target -> {details}"
        )

    # 5. Validate that all skill ratings are valid numbers between 1 and 5
    for col in NUMERICAL_FEATURES:
        numeric_values = pd.to_numeric(df[col], errors="coerce")
        if numeric_values.isna().any():
            raise ValueError(
                f"Skill column '{col}' contains non-numeric values."
            )
        if not np.all(numeric_values == np.floor(numeric_values)):
            raise ValueError(
                f"Skill column '{col}' must contain integer ratings only."
            )
        if (numeric_values < 1).any() or (numeric_values > 5).any():
            raise ValueError(
                f"Skill column '{col}' contains values outside the valid range 1 to 5 "
                f"(found min={numeric_values.min()}, max={numeric_values.max()})."
            )

    # 6. Confirm each career category has enough records for stratified splitting
    class_counts = df[TARGET_COLUMN].value_counts()
    if len(class_counts) < 2:
        raise ValueError(
            "Target column must contain at least 2 distinct career categories."
        )

    underrepresented = class_counts[class_counts < MIN_RECORDS_PER_CLASS]
    if not underrepresented.empty:
        details = ", ".join(
            f"{career}: {int(count)}" for career, count in underrepresented.items()
        )
        raise ValueError(
            f"Each career category needs at least {MIN_RECORDS_PER_CLASS} records. "
            f"Too few records in -> {details}"
        )

    return df


def build_pipeline() -> Pipeline:
    """Create the preprocessing + Random Forest classification pipeline."""
    # ColumnTransformer applies OneHotEncoder to text categories
    # and passes numerical skill ratings through unchanged.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numerical", "passthrough", NUMERICAL_FEATURES),
        ]
    )

    # Random Forest Classifier with 100 decision trees
    classifier = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
    )

    # Combine preprocessing and model into a single reusable Pipeline
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )
    return pipeline


def train_and_evaluate(df: pd.DataFrame) -> tuple[Pipeline, dict]:
    """Split data, train the pipeline, and compute evaluation metrics."""
    # Separate input features (X) and target label (y).
    # Notice that student_id is NOT included in FEATURE_COLUMNS.
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].copy()

    # Split into 80% training and 20% testing while keeping career proportions balanced
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Build and fit the pipeline strictly on the training set
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    # Predict career categories on the unseen test set
    y_pred = pipeline.predict(X_test)
    labels = sorted(y.unique())

    # Calculate real evaluation metrics
    metrics = {
        "total_records": len(df),
        "train_records": len(X_train),
        "test_records": len(X_test),
        "class_distribution": y.value_counts().sort_index(),
        "train_accuracy": accuracy_score(y_train, pipeline.predict(X_train)),
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "f1": f1_score(
            y_test, y_pred, average="weighted", zero_division=0
        ),
        "report": classification_report(
            y_test, y_pred, labels=labels, zero_division=0
        ),
        "confusion_matrix": pd.DataFrame(
            confusion_matrix(y_test, y_pred, labels=labels),
            index=[f"Actual: {label}" for label in labels],
            columns=[f"Pred: {label}" for label in labels],
        ),
    }

    return pipeline, metrics


def save_model(pipeline: Pipeline, model_path: Path) -> None:
    """Save the complete trained pipeline using joblib."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)


def display_results(metrics: dict, model_path: Path) -> None:
    """Print a clear summary of dataset stats, model metrics, and saved path."""
    print("\n" + "=" * 65)
    print("AI CAREERPATH - RANDOM FOREST MODEL TRAINING SUMMARY")
    print("=" * 65)

    print(f"Total dataset records : {metrics['total_records']}")
    print(f"Training records (80%): {metrics['train_records']}")
    print(f"Testing records  (20%): {metrics['test_records']}")

    print("\nCareer Category Distribution:")
    for career, count in metrics["class_distribution"].items():
        print(f"  - {career:<24}: {int(count)}")

    print("\nEvaluation Metrics (Unseen Test Set):")
    print(f"  - Training Accuracy     : {metrics['train_accuracy']:.4f} ({metrics['train_accuracy'] * 100:.2f}%)")
    print(f"  - Test Accuracy         : {metrics['accuracy']:.4f} ({metrics['accuracy'] * 100:.2f}%)")
    print(f"  - Weighted Precision    : {metrics['precision']:.4f}")
    print(f"  - Weighted Recall       : {metrics['recall']:.4f}")
    print(f"  - Weighted F1-Score     : {metrics['f1']:.4f}")

    print("\nClassification Report:")
    print(metrics["report"])

    print("Confusion Matrix (Rows = Actual, Columns = Predicted):")
    print(metrics["confusion_matrix"].to_string())

    print("\nSaved Pipeline:")
    print(f"  - {model_path}")

    print(
        "\nNote: These scores come from a synthetic educational dataset and "
        "demonstrate the ML workflow only. They do not prove real-world "
        "career prediction accuracy."
    )
    print("=" * 65 + "\n")


def main() -> None:
    """Run the full validation, training, evaluation, and saving workflow."""
    try:
        print(f"Loading dataset from: {DATA_PATH}")
        df = load_and_validate_dataset(DATA_PATH)
        print("Dataset validation passed.")

        print("Training Random Forest Classifier pipeline (n_estimators=100, random_state=42)...")
        pipeline, metrics = train_and_evaluate(df)

        save_model(pipeline, MODEL_PATH)
        display_results(metrics, MODEL_PATH)
        print("SUCCESS: Model training completed and pipeline saved.")
    except (FileNotFoundError, ValueError) as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    except Exception as exc:
        print(f"\nUNEXPECTED ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
