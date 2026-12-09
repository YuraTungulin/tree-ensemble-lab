"""Юнит-тесты для src/common.py и src/metrics.py (запуск: pytest -q)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.common import TARGET, g_mean, get_split, load_data  # noqa: E402
from src.metrics import entropy, gini_impurity, information_gain  # noqa: E402


def _toy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    X[TARGET] = (rng.random(n) < 0.3).astype(int)
    return X


def test_split_is_stratified_and_disjoint():
    df = _toy()
    X_tr, X_te, y_tr, y_te = get_split(df, test_size=0.2)
    assert len(X_te) == 40 and len(X_tr) == 160
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.02


def test_g_mean_known_values():
    y_true = [1, 1, 1, 1, 0, 0, 0, 0]
    y_pred = [1, 1, 0, 0, 0, 0, 0, 1]  # recall+ = 0.5, recall- = 0.75
    assert abs(g_mean(y_true, y_pred) - np.sqrt(0.5 * 0.75)) < 1e-12
    assert g_mean([0, 1], [0, 1]) == 1.0


def test_impurity_extremes():
    assert gini_impurity([0, 0, 0]) == 0.0
    assert abs(gini_impurity([0, 1]) - 0.5) < 1e-12
    assert abs(entropy([0, 1]) - 1.0) < 1e-12
    assert entropy([1, 1, 1]) == 0.0


def test_information_gain_perfect_split():
    y = np.array([0, 0, 1, 1])
    mask = np.array([True, True, False, False])
    assert abs(information_gain(y, mask, "entropy") - 1.0) < 1e-12
    assert abs(information_gain(y, mask, "gini") - 0.5) < 1e-12


def test_load_data_binary_target_and_no_duplicates():
    data = Path(__file__).resolve().parents[1] / "data" / "spambase.csv"
    if not data.exists():  # данные не коммитятся: тест пропускаем без файла
        return
    df = load_data(data)
    assert set(df[TARGET].unique()) == {0, 1}
    assert not df.duplicated().any()
    assert df.shape[1] == 58
