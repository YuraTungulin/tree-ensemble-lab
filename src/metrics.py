"""Метрики и анализ: impurity, информационный выигрыш, OOB, важность признаков."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score


def gini_impurity(y) -> float:
    """Критерий Джини: 1 - sum(p_k^2)."""
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    p = np.bincount(y) / y.size
    return float(1.0 - np.sum(p ** 2))


def entropy(y) -> float:
    """Энтропия Шеннона (в битах): -sum(p_k * log2 p_k)."""
    y = np.asarray(y)
    if y.size == 0:
        return 0.0
    p = np.bincount(y) / y.size
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def information_gain(y, mask, criterion: str = "entropy") -> float:
    """Информационный выигрыш разбиения: I(parent) - взвешенная сумма I(детей).

    mask - булев массив: True уходит в левого потомка.
    """
    y, mask = np.asarray(y), np.asarray(mask, dtype=bool)
    f = entropy if criterion == "entropy" else gini_impurity
    left, right = y[mask], y[~mask]
    n = y.size
    return f(y) - (left.size / n) * f(left) - (right.size / n) * f(right)


def oob_roc_auc(rf, y_train) -> float:
    """OOB ROC-AUC случайного леса (нужен oob_score=True при обучении)."""
    return float(roc_auc_score(y_train, rf.oob_decision_function_[:, 1]))


def importance_table(model, X_ref, y_ref, n_repeats: int = 10, seed: int = 42,
                     scoring: str = "roc_auc") -> pd.DataFrame:
    """MDI (feature_importances_) и permutation importance в одной таблице."""
    perm = permutation_importance(model, X_ref, y_ref, n_repeats=n_repeats,
                                  random_state=seed, scoring=scoring, n_jobs=1)
    return (pd.DataFrame({"feature": X_ref.columns,
                          "mdi": model.feature_importances_,
                          "perm_mean": perm.importances_mean,
                          "perm_std": perm.importances_std})
            .sort_values("mdi", ascending=False).reset_index(drop=True))
