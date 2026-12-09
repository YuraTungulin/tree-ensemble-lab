"""Общие функции: загрузка данных, разбиение, оценка моделей, графики."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.tree import plot_tree

SEED = 42
TARGET = "is_spam"
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "spambase.csv"
FIG_DIR = ROOT / "figures"
CLASS_NAMES = ["не спам", "спам"]


def load_data(path: str | Path = DATA_PATH, drop_duplicates: bool = True) -> pd.DataFrame:
    """Читает spambase.csv. По умолчанию удаляет полные дубликаты строк."""
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"В файле нет целевой колонки '{TARGET}'")
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    return df


def split_xy(df: pd.DataFrame):
    """Делит таблицу на признаки X и целевую переменную y."""
    return df.drop(columns=[TARGET]), df[TARGET]


def get_split(df: pd.DataFrame | None = None, test_size: float = 0.2, seed: int = SEED):
    """Стратифицированное разбиение train/test (сначала split, потом любая предобработка)."""
    if df is None:
        df = load_data()
    X, y = split_xy(df)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def g_mean(y_true, y_pred) -> float:
    """G-mean = sqrt(Recall+ * Recall-)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    rec_pos = tp / (tp + fn) if (tp + fn) else 0.0
    rec_neg = tn / (tn + fp) if (tn + fp) else 0.0
    return float(np.sqrt(rec_pos * rec_neg))


def evaluate(model, X, y, threshold: float | None = None) -> dict:
    """Метрики модели на выборке (класс 1 = спам = «меньшинство»)."""
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)[:, 1]
        pred = (proba >= threshold).astype(int) if threshold is not None else model.predict(X)
        auc = roc_auc_score(y, proba)
    else:
        pred, auc = model.predict(X), np.nan
    return {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
        "roc_auc": auc,
        "g_mean": g_mean(y, pred),
    }


def plot_tree_model(tree, feature_names, class_names=CLASS_NAMES, title="Дерево решений",
                    figsize=(14, 7.5), save: str | None = None):
    """Рисует дерево через sklearn.tree.plot_tree с подписанными признаками и классами."""
    fig = plt.figure(figsize=figsize)
    plot_tree(tree, feature_names=list(feature_names), class_names=list(class_names),
              filled=True, rounded=True, fontsize=10, impurity=True, proportion=False)
    plt.title(title)
    plt.tight_layout()
    if save:
        fig.savefig(FIG_DIR / save, dpi=130, bbox_inches="tight")
    return fig


def plot_confusion(model, X, y, title="Матрица ошибок", ax=None, save: str | None = None):
    """Матрица ошибок (ConfusionMatrixDisplay) с русскими подписями классов."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
    else:
        fig = ax.figure
    ConfusionMatrixDisplay.from_estimator(model, X, y, display_labels=CLASS_NAMES,
                                          cmap="Blues", colorbar=False, ax=ax)
    ax.set_title(title)
    ax.grid(False)
    fig.tight_layout()
    if save:
        fig.savefig(FIG_DIR / save, dpi=130, bbox_inches="tight")
    return fig


def evaluate_table(models: dict, X, y) -> pd.DataFrame:
    """Сводная таблица метрик для словаря {имя: обученная модель}."""
    return pd.DataFrame({name: evaluate(m, X, y) for name, m in models.items()}).T


def cached(name: str, fn):
    """Кэш тяжёлых вычислений (подбор гиперпараметров) в models/<name>.joblib (в git не попадает)."""
    import joblib
    path = ROOT / "models" / f"{name}.joblib"
    if path.exists():
        return joblib.load(path)
    path.parent.mkdir(exist_ok=True)
    obj = fn()
    joblib.dump(obj, path)
    return obj
