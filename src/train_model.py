import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score,
)


DATA_PATH = "data/diabetes.csv"
MODEL_PATH = "models/diabetes_model.joblib"

REPORTS_DIR = "reports"
VISUALIZATIONS_DIR = "visualizations"


def create_directories():
    """Create required output folders."""
    os.makedirs("models", exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)


def load_dataset():
    """Load and clean the diabetes dataset."""
    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "Pregnancies",
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
        "DiabetesPedigreeFunction",
        "Age",
        "Outcome",
    ]

    missing_columns = [col for col in required_columns if col not in df.columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    # In this dataset, some medical values are incorrectly recorded as 0.
    # These columns cannot realistically be zero, so we replace zeros with median values.
    columns_with_invalid_zero = [
        "Glucose",
        "BloodPressure",
        "SkinThickness",
        "Insulin",
        "BMI",
    ]

    for column in columns_with_invalid_zero:
        median_value = df[df[column] != 0][column].median()
        df[column] = df[column].replace(0, median_value)

    return df


def plot_class_distribution(df):
    """Save class distribution graph."""
    plt.figure(figsize=(7, 5))

    sns.countplot(
        data=df,
        x="Outcome",
        hue="Outcome",
        palette="viridis",
        legend=False,
    )

    plt.title("Diabetes Class Distribution")
    plt.xlabel("Outcome 0 = No Diabetes, 1 = Diabetes")
    plt.ylabel("Number of Patients")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/class_distribution.png")
    plt.close()


def plot_correlation_heatmap(df):
    """Save correlation heatmap."""
    plt.figure(figsize=(10, 8))

    correlation = df.corr()

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
    )

    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/correlation_heatmap.png")
    plt.close()


def plot_confusion_matrix(y_test, y_pred):
    """Save confusion matrix graph."""
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Diabetes", "Diabetes"],
        yticklabels=["No Diabetes", "Diabetes"],
    )

    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/confusion_matrix.png")
    plt.close()


def plot_roc_curve(y_test, y_prob):
    """Save ROC curve graph."""
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)

    plt.figure(figsize=(7, 5))

    plt.plot(fpr, tpr, label=f"ROC Curve AUC = {auc_score:.4f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")

    plt.title("ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/roc_curve.png")
    plt.close()


def plot_model_metrics(metrics):
    """Save model metrics bar chart."""
    metric_names = ["accuracy", "precision", "recall", "f1_score", "roc_auc"]
    metric_values = [metrics[name] for name in metric_names]

    plt.figure(figsize=(9, 5))

    sns.barplot(
        x=metric_names,
        y=metric_values,
        hue=metric_names,
        palette="mako",
        legend=False,
    )

    plt.ylim(0, 1)
    plt.title("Model Evaluation Metrics")
    plt.xlabel("Metric")
    plt.ylabel("Score")

    for index, value in enumerate(metric_values):
        plt.text(index, value + 0.01, f"{value:.3f}", ha="center")

    plt.tight_layout()

    plt.savefig(f"{VISUALIZATIONS_DIR}/model_metrics.png")
    plt.close()


def save_metrics(metrics):
    """Save metrics into JSON file."""
    with open(f"{REPORTS_DIR}/metrics.json", "w") as file:
        json.dump(metrics, file, indent=4)


def train_model():
    """Train diabetes prediction model and generate evaluation outputs."""
    create_directories()

    print("Loading dataset...")
    df = load_dataset()

    print("Creating visualizations...")
    plot_class_distribution(df)
    plot_correlation_heatmap(df)

    X = df.drop(columns=["Outcome"])
    y = df["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )

    print("Training model...")
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_prob),
    }

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=["No Diabetes", "Diabetes"]))

    print("\nMetrics:")
    for metric_name, metric_value in metrics.items():
        print(f"{metric_name}: {metric_value:.4f}")

    print("Saving evaluation graphs...")
    plot_confusion_matrix(y_test, y_pred)
    plot_roc_curve(y_test, y_prob)
    plot_model_metrics(metrics)

    save_metrics(metrics)

    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")
    print(f"Metrics saved to: {REPORTS_DIR}/metrics.json")
    print(f"Visualizations saved inside: {VISUALIZATIONS_DIR}/")


if __name__ == "__main__":
    train_model()