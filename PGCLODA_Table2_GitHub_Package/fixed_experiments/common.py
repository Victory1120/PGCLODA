from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET5_DIR = PROJECT_ROOT / "data" / "dataset5"
DEFAULT_RESULT_DIR = PROJECT_ROOT / "fixed_experiments" / "results"

N_PEPTIDES = 1084
N_DISEASES = 173
N_MICROBES = 81
DISEASE_OFFSET = N_PEPTIDES
MICROBE_OFFSET = N_PEPTIDES + N_DISEASES

METRIC_COLUMNS = ["AUROC", "AUPRC", "F1", "Accuracy", "Recall", "Precision"]


@dataclass(frozen=True)
class Dataset5:
    peptide_disease: np.ndarray
    peptide_microbe: np.ndarray
    microbe_disease: np.ndarray
    peptide_names: list[str]


def project_path(path: str | Path) -> Path:
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_ROOT / path


def load_matrix(path: str | Path, delimiter: str = ",") -> np.ndarray:
    return np.loadtxt(project_path(path), delimiter=delimiter, encoding="utf-8-sig")


def load_dataset5() -> Dataset5:
    peptide_names = [
        line.strip()
        for line in (DATASET5_DIR / "pep_name.txt").read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        if line.strip()
    ]
    return Dataset5(
        peptide_disease=load_matrix(DATASET5_DIR / "peptide_disease_matrix_adj.txt").astype(int),
        peptide_microbe=load_matrix(DATASET5_DIR / "peptide_microbe_matrix_adj.txt").astype(int),
        microbe_disease=load_matrix(DATASET5_DIR / "microbe_disease_matrix_adj.txt").astype(int),
        peptide_names=peptide_names,
    )


def positive_pairs_from_matrix(matrix: np.ndarray) -> np.ndarray:
    """Return 0-based positive pairs from the matrix itself."""
    return np.argwhere(matrix == 1).astype(int)


def positive_pairs_from_id_file(path: str | Path, matrix: np.ndarray) -> np.ndarray:
    """Read a 1-based positive ID file and validate that every pair is a matrix 1."""
    ids = np.loadtxt(project_path(path), encoding="utf-8-sig").astype(int)
    pairs = np.atleast_2d(ids) - 1
    if np.any(pairs < 0):
        raise ValueError(f"{path} contains IDs <= 0; expected 1-based positive IDs.")
    if np.any(pairs[:, 0] >= matrix.shape[0]) or np.any(pairs[:, 1] >= matrix.shape[1]):
        raise ValueError(f"{path} contains out-of-range IDs after subtracting 1.")
    labels = matrix[pairs[:, 0], pairs[:, 1]]
    if not np.all(labels == 1):
        bad = pairs[labels != 1][:5] + 1
        raise ValueError(f"{path} has pairs that are not positive in the matrix: {bad.tolist()}")
    return pairs.astype(int)


def sample_unknown_pairs(
    matrix: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    exclude: np.ndarray | None = None,
) -> np.ndarray:
    """Sample candidate negatives from matrix zeros.

    In this dataset, 0 means unknown/unobserved, not experimentally proven negative.
    These are therefore candidate negative samples for supervised evaluation.
    """
    unknown = np.argwhere(matrix == 0).astype(int)
    if exclude is not None and len(exclude):
        excluded = {tuple(pair) for pair in np.asarray(exclude, dtype=int)}
        mask = np.array([tuple(pair) not in excluded for pair in unknown], dtype=bool)
        unknown = unknown[mask]
    replace = n_samples > len(unknown)
    choice = rng.choice(len(unknown), size=n_samples, replace=replace)
    return unknown[choice]


def make_labeled_pairs(
    matrix: np.ndarray,
    negative_ratio: int,
    seed: int,
    positive_pairs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    positives = positive_pairs_from_matrix(matrix) if positive_pairs is None else positive_pairs
    rng = np.random.default_rng(seed)
    negatives = sample_unknown_pairs(
        matrix=matrix,
        n_samples=len(positives) * negative_ratio,
        rng=rng,
        exclude=positives,
    )
    pairs = np.vstack([positives, negatives]).astype(int)
    labels = np.concatenate(
        [np.ones(len(positives), dtype=int), np.zeros(len(negatives), dtype=int)]
    )
    order = rng.permutation(len(labels))
    return pairs[order], labels[order]


def load_embedding(path: str | Path) -> np.ndarray:
    embedding = np.loadtxt(project_path(path), encoding="utf-8-sig")
    if embedding.shape[0] < N_PEPTIDES + N_DISEASES:
        raise ValueError(
            f"Embedding {path} has {embedding.shape[0]} rows; expected at least "
            f"{N_PEPTIDES + N_DISEASES} peptide+disease rows."
        )
    return embedding


def peptide_disease_features(embedding: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    peptide_features = embedding[:N_PEPTIDES]
    disease_features = embedding[DISEASE_OFFSET : DISEASE_OFFSET + N_DISEASES]
    return np.hstack([peptide_features[pairs[:, 0]], disease_features[pairs[:, 1]]])


def metric_dict(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    from sklearn.metrics import (
        accuracy_score,
        auc,
        f1_score,
        precision_recall_curve,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_pred = (y_score >= threshold).astype(int)
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_score)
    return {
        "AUROC": float(roc_auc_score(y_true, y_score)),
        "AUPRC": float(auc(recall_curve, precision_curve)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
    }


def build_estimator(name: str, seed: int):
    name = name.lower()
    if name == "mlp":
        from sklearn.neural_network import MLPClassifier

        return MLPClassifier(
            hidden_layer_sizes=(128,),
            activation="relu",
            solver="adam",
            learning_rate_init=1e-4,
            max_iter=500,
            random_state=seed,
            early_stopping=True,
            n_iter_no_change=20,
        )
    if name in {"rf", "random_forest", "randomforest"}:
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=500,
            max_depth=None,
            n_jobs=-1,
            class_weight="balanced",
            random_state=seed,
        )
    if name in {"adaboost", "ada"}:
        from sklearn.ensemble import AdaBoostClassifier

        return AdaBoostClassifier(n_estimators=200, learning_rate=0.05, random_state=seed)
    if name in {"gbdt", "gradient_boosting"}:
        from sklearn.ensemble import GradientBoostingClassifier

        return GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
        )
    if name == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            random_state=seed,
            verbose=-1,
        )
    raise ValueError(f"Unknown estimator: {name}")


def predict_scores(model, x_test: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(x_test)[:, 1]
    if hasattr(model, "decision_function"):
        scores = model.decision_function(x_test)
        return 1.0 / (1.0 + np.exp(-scores))
    raise ValueError(f"Model {type(model).__name__} has no predict_proba or decision_function.")


def run_repeated_stratified_cv(
    x: np.ndarray,
    y: np.ndarray,
    estimator_factory: Callable[[int], object],
    repeats: int = 5,
    folds: int = 5,
    seed: int = 42,
    label: str = "model",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.model_selection import StratifiedKFold

    fold_rows: list[dict[str, float | int | str]] = []
    prediction_rows: list[dict[str, float | int | str]] = []

    for repeat in range(repeats):
        splitter = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed + repeat,
        )
        for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y), start=1):
            model_seed = seed + repeat * 100 + fold
            model = estimator_factory(model_seed)
            model.fit(x[train_idx], y[train_idx])
            y_score = predict_scores(model, x[test_idx])
            metrics = metric_dict(y[test_idx], y_score)
            fold_rows.append(
                {
                    "Label": label,
                    "Repeat": repeat + 1,
                    "Fold": fold,
                    **metrics,
                    "N_train": int(len(train_idx)),
                    "N_test": int(len(test_idx)),
                    "Test_positive": int(y[test_idx].sum()),
                    "Test_negative": int(len(test_idx) - y[test_idx].sum()),
                }
            )
            for source_idx, true_value, score in zip(test_idx, y[test_idx], y_score):
                prediction_rows.append(
                    {
                        "Label": label,
                        "Repeat": repeat + 1,
                        "Fold": fold,
                        "Source_index": int(source_idx),
                        "y_true": int(true_value),
                        "y_score": float(score),
                    }
                )

    return pd.DataFrame(fold_rows), pd.DataFrame(prediction_rows)


def summarize_folds(folds_df: pd.DataFrame, label_column: str = "Label") -> pd.DataFrame:
    rows = []
    for label, group in folds_df.groupby(label_column, sort=False):
        row: dict[str, str | float | int] = {label_column: label, "N_folds": int(len(group))}
        for metric in METRIC_COLUMNS:
            row[metric] = float(group[metric].mean())
            row[f"{metric}_std"] = float(group[metric].std(ddof=0))
        rows.append(row)
    return pd.DataFrame(rows)


def save_json(path: str | Path, obj: object) -> None:
    path = project_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def save_metric_outputs(
    result_dir: str | Path,
    prefix: str,
    folds_df: pd.DataFrame,
    predictions_df: pd.DataFrame,
) -> pd.DataFrame:
    result_dir = project_path(result_dir)
    result_dir.mkdir(parents=True, exist_ok=True)
    summary = summarize_folds(folds_df)
    folds_df.to_csv(result_dir / f"{prefix}_folds.csv", index=False, encoding="utf-8-sig")
    predictions_df.to_csv(
        result_dir / f"{prefix}_predictions.csv", index=False, encoding="utf-8-sig"
    )
    summary.to_csv(result_dir / f"{prefix}_summary.csv", index=False, encoding="utf-8-sig")
    return summary


def plot_metric_bars(summary: pd.DataFrame, output_path: str | Path, title: str) -> None:
    import matplotlib.pyplot as plt

    output_path = project_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    label_col = summary.columns[0]
    labels = summary[label_col].astype(str).tolist()
    x = np.arange(len(labels))
    width = 0.12

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, metric in enumerate(METRIC_COLUMNS):
        ax.bar(x + (i - 2.5) * width, summary[metric], width=width, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_roc_pr_from_predictions(
    predictions: pd.DataFrame,
    output_path: str | Path,
    title_prefix: str,
) -> None:
    import matplotlib.pyplot as plt
    from sklearn.metrics import auc, precision_recall_curve, roc_curve

    output_path = project_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for label, group in predictions.groupby("Label", sort=False):
        y_true = group["y_true"].to_numpy()
        y_score = group["y_score"].to_numpy()
        fpr, tpr, _ = roc_curve(y_true, y_score)
        precision, recall, _ = precision_recall_curve(y_true, y_score)
        axes[0].plot(fpr, tpr, label=f"{label} ({auc(fpr, tpr):.4f})")
        axes[1].plot(recall, precision, label=f"{label} ({auc(recall, precision):.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", linewidth=1)
    axes[0].set_title(f"{title_prefix} ROC")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[1].set_title(f"{title_prefix} PR")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    for ax in axes:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def add_common_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repeats", type=int, default=5, help="Number of repeated CV runs.")
    parser.add_argument("--folds", type=int, default=5, help="Number of folds per repeat.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--result-dir",
        type=Path,
        default=DEFAULT_RESULT_DIR,
        help="Directory for CSV and figure outputs.",
    )


def print_dataset_note(extra: Iterable[str] = ()) -> None:
    lines = [
        "Dataset: data/dataset5",
        "Task: peptide-disease association prediction",
        "Positive samples: matrix entries equal to 1 in peptide_disease_matrix_adj.txt",
        "Candidate negatives: randomly sampled matrix entries equal to 0 (unknown/unobserved pairs)",
        "Indexing: all original *_id.txt files are 1-based; internal arrays use 0-based indices",
        "Peptide names/sequences: data/dataset5/pep_name.txt",
        "Disease and microbe names: not provided in dataset5; only numeric IDs are available",
    ]
    lines.extend(extra)
    print("\n".join(lines))
