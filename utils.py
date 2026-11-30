"""Shared data loading, feature engineering, modeling, and evaluation utilities
for Machine Learning Project 3: Olympic Athletes Medal Prediction.
"""

import os
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    precision_recall_curve,
)

# ---------------------------------------------------------------------------
# Constants & feature groups
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TARGET = "Medal_bin"

BASE_NUM = [
    "Age", "Height", "Weight", "BMI", "Year", "is_female",
    "Age_missing", "Height_missing", "Weight_missing",
]
CTX_NUM = [
    "is_host", "team_size", "field_size", "nations_in_event",
    "age_rel", "height_rel", "weight_rel",
]
HIST_NUM = [
    "prior_games", "prior_medals",
    "noc_prior_medals", "noc_prior_rate",
    "nocsport_prior_medals", "nocsport_prior_rate",
    "nocevent_prior_medals", "nocevent_prior_rate",
]
BASE_CAT = ["Sport", "Season"]
CTX_CAT = ["NOC"]

NUM_ALL = BASE_NUM + CTX_NUM + HIST_NUM
CAT_ALL = BASE_CAT + CTX_CAT

# Best HGB hyperparameters selected on validation PR-AUC (Section 7.1)
BEST_HGB_HP = {"lr": 0.05, "leaves": 15, "l2": 5.0}

HOST_MAP = {
    "Albertville": {"FRA"}, "Amsterdam": {"NED"}, "Antwerpen": {"BEL"},
    "Athina": {"GRE"}, "Atlanta": {"USA"}, "Barcelona": {"ESP"},
    "Beijing": {"CHN"}, "Berlin": {"GER"}, "Calgary": {"CAN"},
    "Chamonix": {"FRA"}, "Cortina d'Ampezzo": {"ITA"},
    "Garmisch-Partenkirchen": {"GER"}, "Grenoble": {"FRA"},
    "Helsinki": {"FIN"}, "Innsbruck": {"AUT"}, "Lake Placid": {"USA"},
    "Lillehammer": {"NOR"}, "London": {"GBR"}, "Los Angeles": {"USA"},
    "Melbourne": {"AUS"}, "Mexico City": {"MEX"}, "Montreal": {"CAN"},
    "Nagano": {"JPN"}, "Moskva": {"URS"}, "Munich": {"FRG", "GER"},
    "Oslo": {"NOR"}, "Paris": {"FRA"}, "Rio de Janeiro": {"BRA"},
    "Roma": {"ITA"}, "Salt Lake City": {"USA"}, "Sankt Moritz": {"SUI"},
    "Sapporo": {"JPN"}, "Sarajevo": {"YUG"}, "Seoul": {"KOR"},
    "Sochi": {"RUS"}, "Squaw Valley": {"USA"}, "St. Louis": {"USA"},
    "Stockholm": {"SWE"}, "Sydney": {"AUS"}, "Tokyo": {"JPN"},
    "Torino": {"ITA"}, "Vancouver": {"CAN"},
}


# ---------------------------------------------------------------------------
# Data loading, cleaning, and leak-free feature engineering
# ---------------------------------------------------------------------------
def load_raw(path: str = "Project3_dataset.csv") -> pd.DataFrame:
    """Load the raw Olympic athletes CSV (supports Google Colab upload fallback)."""
    if not os.path.exists(path):
        # Also check standard Kaggle filename if Project3_dataset.csv is absent
        if os.path.exists("athlete_events.csv"):
            path = "athlete_events.csv"
        else:
            try:
                from google.colab import files
                uploaded = files.upload()
                path = list(uploaded.keys())[0]
            except ImportError:
                raise FileNotFoundError(
                    f"Place {path} (or athlete_events.csv) next to the notebook."
                )
    return pd.read_csv(path, na_values=["NA", ""])


def add_history(df: pd.DataFrame, keys: list, prefix: str) -> pd.DataFrame:
    """Compute cumulative prior medals and medal rate strictly from earlier Games."""
    g = (
        df.groupby(keys + ["GameOrder"])
        .Medal_bin.agg(n="size", m="sum")
        .reset_index()
        .sort_values(keys + ["GameOrder"])
    )
    g["cum_n"] = g.groupby(keys).n.cumsum() - g.n
    g["cum_m"] = g.groupby(keys).m.cumsum() - g.m
    g[f"{prefix}_prior_medals"] = g.cum_m
    g[f"{prefix}_prior_rate"] = g.cum_m / g.cum_n.replace(0, np.nan)
    cols = keys + ["GameOrder", f"{prefix}_prior_medals", f"{prefix}_prior_rate"]
    return df.merge(g[cols], on=keys + ["GameOrder"], how="left")


def clean_and_engineer(raw: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates, create binary target, and build all pre-event features."""
    df = raw.drop_duplicates().reset_index(drop=True).copy()
    df[TARGET] = df["Medal"].notna().astype(int)

    # Chronological index of each (Year, Season) Games
    games_order = (
        df[["Year", "Season"]]
        .drop_duplicates()
        .sort_values(["Year", "Season"])
        .reset_index(drop=True)
        .rename_axis("GameOrder")
        .reset_index()
    )
    df = df.merge(games_order, on=["Year", "Season"], how="left")

    # Physical features & missingness indicators
    df["BMI"] = df.Weight / (df.Height / 100) ** 2
    for c in ["Age", "Height", "Weight"]:
        df[f"{c}_missing"] = df[c].isna().astype(int)
    df["is_female"] = (df.Sex == "F").astype(int)

    # Event context features (known before the event)
    df["team_size"] = df.groupby(["Games", "Event", "NOC"]).ID.transform("nunique")
    df["field_size"] = df.groupby(["Games", "Event"]).ID.transform("nunique")
    df["nations_in_event"] = df.groupby(["Games", "Event"]).NOC.transform("nunique")

    for c, name in [("Age", "age_rel"), ("Height", "height_rel"), ("Weight", "weight_rel")]:
        df[name] = df[c] - df.groupby(["Games", "Event"])[c].transform("median")

    # Host-nation flag
    assert set(df.City.unique()) <= set(HOST_MAP), set(df.City.unique()) - set(HOST_MAP)
    df["is_host"] = [int(noc in HOST_MAP[city]) for noc, city in zip(df.NOC, df.City)]

    # Athlete history (strictly earlier Games)
    ath = (
        df.groupby(["ID", "GameOrder"])
        .Medal_bin.sum()
        .rename("m")
        .reset_index()
        .sort_values(["ID", "GameOrder"])
    )
    ath["prior_medals"] = ath.groupby("ID").m.cumsum() - ath.m
    ath["prior_games"] = ath.groupby("ID").cumcount()
    df = df.merge(ath[["ID", "GameOrder", "prior_medals", "prior_games"]], on=["ID", "GameOrder"], how="left")

    # Nation history at three granularities
    df = add_history(df, ["NOC"], "noc")
    df = add_history(df, ["NOC", "Sport"], "nocsport")
    df = add_history(df, ["NOC", "Event"], "nocevent")

    # Leakage sanity checks
    first = df.sort_values("GameOrder").groupby("ID").head(1)
    assert (first.prior_games == 0).all() and (first.prior_medals == 0).all()
    assert (df[df.GameOrder == 0].noc_prior_medals == 0).all()

    return df


def temporal_split(df: pd.DataFrame):
    """Split chronologically into train (<=2004), val (2006-2008), and test (>=2010)."""
    train = df[df.Year <= 2004]
    val = df[(df.Year >= 2006) & (df.Year <= 2008)]
    test = df[df.Year >= 2010]
    return train, val, test


# ---------------------------------------------------------------------------
# Preprocessing, model pipelines, and evaluation helpers
# ---------------------------------------------------------------------------
def make_preprocessor(kind: str, num_cols: list, cat_cols: list) -> ColumnTransformer:
    """Build model-specific preprocessing pipelines (fit on train only)."""
    if kind == "linear":
        num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=100)
        return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])
    if kind == "forest":
        num = SimpleImputer(strategy="constant", fill_value=-1)
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        return ColumnTransformer([("num", num, num_cols), ("cat", cat, cat_cols)])
    if kind == "hgb":
        cat = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan)
        return ColumnTransformer([("cat", cat, cat_cols), ("num", "passthrough", num_cols)])
    raise ValueError(f"Unknown preprocessor kind: {kind}")


def make_model(name: str, num_cols: list = NUM_ALL, cat_cols: list = CAT_ALL, **hp) -> Pipeline:
    """Construct a full sklearn Pipeline (preprocessing + classifier) by model name."""
    if name == "dummy":
        return Pipeline([
            ("pre", make_preprocessor("linear", num_cols, cat_cols)),
            ("clf", DummyClassifier(strategy="prior")),
        ])
    if name == "logreg":
        return Pipeline([
            ("pre", make_preprocessor("linear", num_cols, cat_cols)),
            ("clf", LogisticRegression(C=hp.get("C", 1.0), class_weight="balanced", max_iter=2000)),
        ])
    if name == "rf":
        return Pipeline([
            ("pre", make_preprocessor("forest", num_cols, cat_cols)),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                min_samples_leaf=hp.get("leaf", 10),
                max_depth=hp.get("depth", 20),
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )),
        ])
    if name == "hgb":
        n_cat = len(cat_cols)
        mask = [True] * n_cat + [False] * len(num_cols)
        return Pipeline([
            ("pre", make_preprocessor("hgb", num_cols, cat_cols)),
            ("clf", HistGradientBoostingClassifier(
                learning_rate=hp.get("lr", 0.08),
                max_depth=hp.get("depth", None),
                max_leaf_nodes=hp.get("leaves", 31),
                l2_regularization=hp.get("l2", 1.0),
                max_iter=hp.get("iters", 300),
                categorical_features=mask,
                class_weight="balanced",
                early_stopping=True,
                validation_fraction=0.1,
                random_state=RANDOM_STATE,
            )),
        ])
    raise ValueError(f"Unknown model name: {name}")


def best_f1_threshold(y_true, proba) -> float:
    """Return the decision threshold that maximizes F1 on the precision-recall curve."""
    p, r, t = precision_recall_curve(y_true, proba)
    f1 = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[np.argmax(f1)])


def evaluate(y_true, proba, thr: float) -> dict:
    """Compute ranking (ROC-AUC, PR-AUC) and thresholded (Precision, Recall, F1) metrics."""
    pred = (proba >= thr).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y_true, proba),
        "PR-AUC": average_precision_score(y_true, proba),
        "Precision": precision_score(y_true, pred, zero_division=0),
        "Recall": recall_score(y_true, pred),
        "F1": f1_score(y_true, pred),
        "Threshold": thr,
    }
