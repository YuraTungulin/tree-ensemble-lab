"""Загрузка Spambase (вариант 8) с официального источника UCI.

Запуск:  python src/download_data.py --variant V8
Результат: data/spambase.csv (57 признаков + is_spam, 1 = спам). Файл в git не коммитится.
"""
import argparse
from pathlib import Path

import pandas as pd

UCI_ID = 94
OUT = Path(__file__).resolve().parents[1] / "data" / "spambase.csv"


def from_uci() -> pd.DataFrame:
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=UCI_ID)
    X, y = ds.data.features.copy(), ds.data.targets.iloc[:, 0]
    X["is_spam"] = y.astype(int).values
    return X


def from_openml() -> pd.DataFrame:
    import openml
    ds = openml.datasets.get_dataset(44)
    X, y, _, _ = ds.get_data(target=ds.default_target_attribute)
    X = X.copy()
    X["is_spam"] = y.astype(int).values
    return X


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="V8", help="номер варианта (для Spambase - V8)")
    args = ap.parse_args()
    if args.variant.upper() != "V8":
        raise SystemExit("Этот репозиторий рассчитан на вариант V8 (Spambase).")
    try:
        df = from_uci()
    except Exception as exc:  # нет сети / сервис недоступен
        print("UCI недоступен (", exc, "), пробую OpenML...")
        df = from_openml()
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False)
    print("Сохранено:", OUT, df.shape)


if __name__ == "__main__":
    main()
