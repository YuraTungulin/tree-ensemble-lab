"""Модели варианта 8: Random Forest, Gradient Boosting, Voting."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

SEED = 42


def build_rf(**kw) -> RandomForestClassifier:
    params = dict(n_estimators=300, oob_score=True, n_jobs=1, random_state=SEED)
    params.update(kw)
    return RandomForestClassifier(**params)


def build_gb(**kw) -> GradientBoostingClassifier:
    params = dict(n_estimators=200, learning_rate=0.1, max_depth=3, random_state=SEED)
    params.update(kw)
    return GradientBoostingClassifier(**params)


def build_lr() -> Pipeline:
    """Логистическая регрессия для Voting: log1p (тяжёлые хвосты) -> StandardScaler -> LR.

    Деревьям масштаб не нужен, а линейной модели - нужен; поэтому масштабирование
    находится внутри Pipeline и обучается только на тренировочных фолдах.
    """
    return Pipeline([
        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(C=1.0, max_iter=2000, random_state=SEED)),
    ])


def build_voting(rf=None, gb=None, lr=None, voting: str = "soft") -> VotingClassifier:
    """Voting из трёх разнородных моделей: RF (bagging), GB (boosting), LR (линейная)."""
    rf = build_rf(oob_score=False) if rf is None else rf
    gb = build_gb() if gb is None else gb
    lr = build_lr() if lr is None else lr
    return VotingClassifier(
        estimators=[("rf", rf), ("gb", gb), ("lr", lr)],
        voting=voting, n_jobs=1)


RF_GRID = {"max_depth": [None, 20], "max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 3]}
GB_GRID = {"learning_rate": [0.05, 0.1], "max_depth": [2, 3, 4], "subsample": [1.0, 0.8]}
