"""
Final leakage-audited analysis pipeline for the classification of recorded
Credit / Margin status of brokerage customers.

R3 revision. Snapshot recency, one software environment and a fresh cache.
Confidential outputs must stay in the local working directory.

Run:
    python analysis_pipeline_FINAL.py --data input.csv --output results_FINAL
    python analysis_pipeline_FINAL.py --data input.csv --output smoke_FINAL --profile quick

Design decisions mapped to the reviewers' methodological comments:
  * Target-definition and season-coding checks are run first on the TRAINING
    partition only; the designated test subset is checked for internal consistency; it is not independent of all research decisions.
  * Three feature specifications: A (with collateral and debt),
    B (without the label-defining balances), and C (static profile only).
  * Exact transaction date is converted to days since the last recorded transaction using a
    fixed account-snapshot date of December 6, 2023; the inconsistent recorded season is not used.
  * All model families use the same stratified CV folds and GA mechanics/budget;
    search spaces are family-specific. Random forest and histogram gradient boosting
    are included as ensemble benchmarks.
  * Neural networks use the same early-stopping rule during tuning and final fitting
    and are evaluated across 30 independent final initialisations in the full profile.
  * Average Precision (AP) and trapezoidal PR-AUC are computed and reported as
    DISTINCT metrics. GA fitness is mean training-CV AP for the Margin class.
  * Decision thresholds are selected only from out-of-fold training predictions.
    The threshold sweep is training-OOF only; the test set is evaluated only for
    pre-specified threshold policies.
  * Class-imbalance strategies are compared inside training CV only.
  * Stratified bootstrap CIs use shared resamples for paired comparisons; exact
    McNemar tests and Holm multiplicity correction are provided.
  * Split-ratio checks are explicitly labelled post-selection fixed-configuration
    sensitivity analyses, not nested external-validation estimates.
  * GA is compared with matched-budget random search; exhaustive grid is used for
    decision trees as a reference optimum, not as an equal-budget competitor.
  * Drop-column refitting, grouped permutation importance, and tree-rule validation
    are exported with their analysis roles stated explicitly.
  * Fitness caches are namespaced by analysis version, data SHA-256, seed and CV
    design so stale results cannot silently contaminate a new run.
  * Internal-consistency checks independently recompute all reported metrics and
    stop the run if any discrepancy is detected.
"""
from __future__ import annotations

import os

# One BLAS/OpenMP thread per process: parallelism is handled explicitly by joblib.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse
import copy
import hashlib
import itertools
import json
import platform
import sys
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
import scipy
import sklearn
from joblib import Parallel, delayed
from scipy.stats import binomtest, spearmanr
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn import metrics as skm
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, _tree
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
ANALYSIS_VERSION = "JERA_R3_SNAPSHOT_14020915_V1"
SEED = 2026
TEST_SIZE = 0.30
CV_SPLITS = 5
POSITIVE = "Margin"
# Snapshot and extraction dates reported by the brokerage and orally confirmed
# by its expert, as reported by the authors. Recency describes the account at
# the snapshot. No individual update or first-Margin timestamps are invented.
INFORMATION_CUTOFF_JALALI = "1402/09/15"
SNAPSHOT_DATE = pd.Timestamp("2023-12-06")
RECENCY_REFERENCE_JALALI = INFORMATION_CUTOFF_JALALI
RECENCY_REFERENCE_DATE = SNAPSHOT_DATE
EXTRACTION_REFERENCE_JALALI = "1402/12/29"
EXTRACTION_REFERENCE_DATE = pd.Timestamp("2024-03-19")
SOURCE_CONFIRMATION = ("Synthetic demonstration" if os.environ.get("JERA_DEMONSTRATION") == "1" else "Brokerage expert oral confirmation reported by the authors")
STUDY_DESIGN = "Cross-sectional recorded-status consistency and classification"

TREE_FAMILIES = ("tree_gini", "tree_entropy")
ANN_FAMILIES = ("ann_logistic", "ann_relu")
TUNED_FAMILIES = ("tree_gini", "tree_entropy", "rf", "hgb", "ann_logistic", "ann_relu")

FAMILY_LABEL = {
    "logistic": "Logistic regression",
    "tree_gini": "Decision tree (Gini)",
    "tree_entropy": "Decision tree (Entropy)",
    "rf": "Random forest",
    "hgb": "Gradient boosting (HGB)",
    "ann_logistic": "ANN (Sigmoid)",
    "ann_relu": "ANN (ReLU)",
}

FEATURE_SPECS: dict[str, dict[str, Any]] = {
    "A_with_collateral_debt": {
        "label": "A: with collateral and debt",
        "numeric": ["Age", "GuaranteeValue", "DebtBalance", "DaysSinceLastRecordedTransaction"],
        "categorical": ["Gender", "Education", "BranchID"],
    },
    "B_without_collateral_debt": {
        "label": "B: without collateral and debt",
        "numeric": ["Age", "DaysSinceLastRecordedTransaction"],
        "categorical": ["Gender", "Education", "BranchID"],
    },
    "C_profile_only": {
        "label": "C: customer profile only",
        "numeric": ["Age"],
        "categorical": ["Gender", "Education", "BranchID"],
    },
}

# Search spaces (genetic algorithm, random search and, for trees, exhaustive grid).
SPACES: dict[str, dict[str, list[Any]]] = {
    "tree": {
        "max_depth": list(range(2, 13)),
        "min_samples_split": [2, 4, 8, 12, 20, 30, 50],
        "min_samples_leaf": [1, 2, 4, 8, 12, 20, 30],
        "ccp_alpha": [0.0, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3],
    },
    "rf": {
        "max_depth": [None, 4, 6, 8, 10, 12, 16],
        "min_samples_leaf": [1, 2, 4, 8, 16, 32],
        "max_features": ["sqrt", 0.2, 0.35, 0.5],
        "max_samples": [None, 0.6, 0.8],
    },
    "hgb": {
        "learning_rate": [0.01, 0.03, 0.05, 0.1, 0.2],
        "max_leaf_nodes": [7, 15, 31, 63],
        "max_depth": [None, 3, 5, 8],
        "min_samples_leaf": [5, 10, 20, 40, 80],
        "l2_regularization": [0.0, 0.1, 1.0, 10.0],
        "max_iter": [100, 200, 400],
    },
    "ann": {
        "hidden_units": [4, 8, 12, 16, 24, 32, 48, 64],
        "learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
        "alpha": [1e-5, 1e-4, 1e-3, 1e-2, 1e-1],
        "batch_size": [32, 64, 128, 256],
    },
}

# Baselines differ from tuned models ONLY in the hyperparameters that are searched.
BASELINES: dict[str, dict[str, Any]] = {
    "tree": {"max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "ccp_alpha": 0.0},
    "rf": {"max_depth": None, "min_samples_leaf": 1, "max_features": "sqrt", "max_samples": None},
    "hgb": {"learning_rate": 0.1, "max_leaf_nodes": 31, "max_depth": None, "min_samples_leaf": 20,
            "l2_regularization": 0.0, "max_iter": 100},
    "ann": {"hidden_units": 16, "learning_rate_init": 1e-3, "alpha": 1e-4, "batch_size": 64},
}

RF_N_ESTIMATORS = 300
ANN_MAX_EPOCHS = 200
ANN_PATIENCE = 15
ANN_MIN_DELTA = 1e-3  # an epoch counts as an improvement only if validation Average Precision (AP) rises by >= 0.001
ANN_RULE_VERSION = "es-ap-p15-d0.001-max200-perseed-threshold-rawpre-v3"
ANN_VALIDATION_FRACTION = 0.15
COST_RATIOS = (1, 2, 5, 10, 20, 50)
THRESHOLD_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision_margin",
    "recall_margin",
    "f1_margin",
    "specificity_credit",
)
RANKING_METRICS = (
    "average_precision_margin",
    "pr_auc_margin",
)
METRIC_COLUMNS = THRESHOLD_METRICS + RANKING_METRICS


@dataclass
class Profile:
    """Computational budget. 'full' is the configuration reported in the paper."""

    name: str
    ga_population: int = 12
    ga_generations: int = 10
    ga_stability_seeds_tree: int = 10
    ga_stability_seeds_ann: int = 3
    ga_stability_seeds_ensemble: int = 3
    random_search_seeds: int = 10
    tree_grid: bool = True
    ann_final_seeds: int = 30
    ann_oof_seeds: int = 3
    n_bootstrap: int = 2000
    permutation_repeats: int = 30
    repeated_split_sizes: tuple[float, ...] = (0.2, 0.3, 0.4)
    repeated_split_repeats: int = 10
    repeated_split_ann_seeds: int = 3
    epoch_budgets: tuple[int, ...] = (25, 50, 100, 200, 400)
    epoch_top_candidates: int = 5
    learning_fractions: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0)
    profile_spec_ann_seeds: int = 10


PROFILES = {
    "full": Profile(name="full"),
    "smoke": Profile(
        name="smoke",
        ga_population=3,
        ga_generations=1,
        ga_stability_seeds_tree=1,
        ga_stability_seeds_ann=1,
        ga_stability_seeds_ensemble=1,
        random_search_seeds=1,
        tree_grid=False,
        ann_final_seeds=1,
        ann_oof_seeds=1,
        n_bootstrap=10,
        permutation_repeats=1,
        repeated_split_sizes=(0.3,),
        repeated_split_repeats=1,
        repeated_split_ann_seeds=1,
        epoch_budgets=(25,),
        epoch_top_candidates=1,
        learning_fractions=(1.0,),
        profile_spec_ann_seeds=1,
    ),
    "quick": Profile(
        name="quick",
        ga_population=4,
        ga_generations=2,
        ga_stability_seeds_tree=2,
        ga_stability_seeds_ann=2,
        ga_stability_seeds_ensemble=2,
        random_search_seeds=2,
        tree_grid=False,
        ann_final_seeds=2,
        ann_oof_seeds=1,
        n_bootstrap=60,
        permutation_repeats=3,
        repeated_split_sizes=(0.3,),
        repeated_split_repeats=2,
        repeated_split_ann_seeds=1,
        epoch_budgets=(25, 100),
        epoch_top_candidates=2,
        learning_fractions=(0.5, 1.0),
        profile_spec_ann_seeds=2,
    ),
}

N_JOBS = max(1, min(int(os.environ.get("JERA_N_JOBS", "4")), os.cpu_count() or 1))

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#d9d8d4"
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]
LINESTYLES = ["-", "--", "-.", ":", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), "-"]
FAMILY_STYLE = {
    "logistic": 0,
    "tree_gini": 1,
    "tree_entropy": 2,
    "rf": 3,
    "hgb": 4,
    "ann_logistic": 5,
    "ann_relu": 6,
}


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------
def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, float):
        return None if not np.isfinite(value) else value
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, pd.Timestamp):
        return value.strftime("%Y-%m-%d")
    return value


def signature(params: dict[str, Any]) -> str:
    return json.dumps(jsonable(params), sort_keys=True, ensure_ascii=True)


def stable_candidate_seed(params: dict[str, Any], base: int, fold: int) -> int:
    digest = int(hashlib.sha256(signature(params).encode("utf-8")).hexdigest()[:8], 16)
    return int((base + fold * 1009 + digest) % (2**31 - 1))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def space_key(family: str) -> str:
    if family in TREE_FAMILIES:
        return "tree"
    if family in ANN_FAMILIES:
        return "ann"
    return family


def space_size(space: dict[str, list[Any]]) -> int:
    return int(np.prod([len(v) for v in space.values()]))


def holm_adjust(p_values: list[float]) -> list[float]:
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, idx in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted.tolist()


# --------------------------------------------------------------------------------------
# Data loading and auditing
# --------------------------------------------------------------------------------------
EXPECTED_COLUMNS = {
    "CustomerID", "Gender", "Age", "Education", "BranchID", "GuaranteeValue", "DebtBalance",
    "DateOfLastTransaction", "SeasonOfLastTransaction", "ValueAtRisk", "ActiveCredits", "Status",
}


def load_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = EXPECTED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    if set(df["Status"].unique()) != {"Credit", "Margin"}:
        raise ValueError("Status must contain exactly Credit and Margin")
    df = df.copy()
    df["BranchID"] = df["BranchID"].astype(str)
    df["TransactionDate"] = pd.to_datetime(df["DateOfLastTransaction"], format="%Y/%m/%d", errors="raise")
    # Preserve age exactly as recorded. The dataset explicitly contains an
    # UnderLegalAge education category for all age<18 rows, while the exact semantic
    # meaning of age=0 is not documented. No record is silently recoded/deleted by age.
    df["AgeRaw"] = df["Age"]
    df["Age"] = df["Age"].astype(float)
    return df


def add_recency(train_df: pd.DataFrame, other: list[pd.DataFrame]) -> pd.Timestamp:
    """Days since the last recorded transaction at the reported account snapshot.

    Snapshot 1402/09/15 and extraction 1402/12/29 are source metadata. The
    snapshot is fixed across all splits. No onset date is estimated from Status.
    """
    reference = RECENCY_REFERENCE_DATE
    for frame in [train_df, *other]:
        if frame["TransactionDate"].isna().any():
            raise ValueError("Transaction date contains missing or invalid values")
        if (frame["TransactionDate"] > reference).any():
            raise ValueError("Recorded transaction falls after the declared snapshot")
        frame["DaysSinceLastRecordedTransaction"] = (reference - frame["TransactionDate"]).dt.days.astype(float)
    return reference


def jalali(date: pd.Timestamp) -> tuple[int, int]:
    """Gregorian -> Jalali (year, month); standard arithmetic algorithm (no dependency)."""
    gy, gm, gd = date.year, date.month, date.day
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = 355666 + (365 * gy) + ((gy2 + 3) // 4) - ((gy2 + 99) // 100) + ((gy2 + 399) // 400) + gd + g_d_m[gm - 1]
    jy = -1595 + (33 * (days // 12053))
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    jm = 1 + days // 31 if days < 186 else 7 + (days - 186) // 30
    return jy, jm


def season_index(values: pd.Series) -> pd.Series:
    extracted = values.astype(str).str.extract(r"(?P<year>\d+)-Q(?P<quarter>[1-4])")
    return extracted["year"].astype(float) * 4 + extracted["quarter"].astype(float)


def label_definition_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    g, d, v = df["GuaranteeValue"], df["DebtBalance"], df["ValueAtRisk"]
    margin = df["Status"] == POSITIVE
    shortfall = g + d
    rule = shortfall < 0
    coverage = g / (-d)
    rows = []

    def add(check: str, credit_true: int, credit_false: int, margin_true: int, margin_false: int, note: str) -> None:
        rows.append({
            "check": check,
            "credit_condition_true": credit_true,
            "credit_condition_false": credit_false,
            "margin_condition_true": margin_true,
            "margin_condition_false": margin_false,
            "agreement_with_status": (margin_true + credit_false) / len(df),
            "note": note,
        })

    add("GuaranteeValue + DebtBalance < 0 (collateral below debt)",
        int((rule & ~margin).sum()), int((~rule & ~margin).sum()),
        int((rule & margin).sum()), int((~rule & margin).sum()),
        "Agreement describes within-sample consistency only. The operating policy is not identified by agreement.")
    add("GuaranteeValue == 0",
        int(((g == 0) & ~margin).sum()), int(((g != 0) & ~margin).sum()),
        int(((g == 0) & margin).sum()), int(((g != 0) & margin).sum()),
        "Zero collateral")
    add("ValueAtRisk != 0",
        int(((v != 0) & ~margin).sum()), int(((v == 0) & ~margin).sum()),
        int(((v != 0) & margin).sum()), int(((v == 0) & margin).sum()),
        "ValueAtRisk is non-zero only for Margin")
    var_identity = float(np.isclose(v, np.minimum(0.0, shortfall), rtol=0, atol=1.0).mean())
    summary = {
        "n_rows": int(len(df)),
        "margin_iff_guarantee_below_debt": bool(((rule == margin).all())),
        "agreement_rule_status": float((rule == margin).mean()),
        "value_at_risk_equals_min0_shortfall_share": var_identity,
        "margin_with_zero_guarantee": int(((g == 0) & margin).sum()),
        "margin_total": int(margin.sum()),
        "coverage_ratio_max_margin": float(coverage[margin].max()),
        "coverage_ratio_min_credit": float(coverage[~margin].min()),
        "debt_balance_all_negative": bool((d < 0).all()),
    }
    return pd.DataFrame(rows), summary


def season_coding_audit(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    jal = [jalali(ts) for ts in df["TransactionDate"]]
    jy = np.array([y for y, _ in jal])
    jm = np.array([m for _, m in jal])
    recorded = df["SeasonOfLastTransaction"].str.extract(r"(\d+)-Q(\d)").astype(int)
    standard_q = (jm - 1) // 3 + 1
    table = (
        pd.crosstab(pd.Series(jm, name="jalali_month"), pd.Series(recorded[1].to_numpy(), name="recorded_quarter"))
        .reset_index()
    )
    summary = {
        "jalali_year_agreement": float((jy == recorded[0].to_numpy()).mean()),
        "standard_quarter_agreement": float((standard_q == recorded[1].to_numpy()).mean()),
        "recorded_quarters_present": sorted(int(q) for q in recorded[1].unique()),
        "rows_in_months_10_12": int((jm >= 10).sum()),
        "rows_in_months_10_12_recorded_as_q3": int(((jm >= 10) & (recorded[1].to_numpy() == 3)).sum()),
        "latest_date_gregorian": df["TransactionDate"].max().strftime("%Y-%m-%d"),
        "latest_date_jalali": "{}-{:02d}".format(*jalali(df["TransactionDate"].max())),
        "earliest_date_gregorian": df["TransactionDate"].min().strftime("%Y-%m-%d"),
    }
    return table, summary


def correlation_diagnostics(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    jal = [jalali(ts) for ts in train_df["TransactionDate"]]
    corrected_index = np.array([y * 4 + ((m - 1) // 3 + 1) for y, m in jal], dtype=float)
    frame = pd.DataFrame({
        "Age": train_df["Age"],
        "GuaranteeValue": train_df["GuaranteeValue"],
        "DebtBalance": train_df["DebtBalance"],
        "ActiveCredits": train_df["ActiveCredits"],
        "TransactionDateOrdinal": train_df["TransactionDate"].map(pd.Timestamp.toordinal).astype(float),
        "SeasonIndexRecorded": season_index(train_df["SeasonOfLastTransaction"]),
        "StatusMargin": (train_df["Status"] == POSITIVE).astype(int),
    })
    pearson = frame.corr(method="pearson")
    spearman = frame.corr(method="spearman")
    pairs = [
        ("DebtBalance", "ActiveCredits", frame["DebtBalance"], frame["ActiveCredits"]),
        ("TransactionDateOrdinal", "SeasonIndexRecorded", frame["TransactionDateOrdinal"], frame["SeasonIndexRecorded"]),
        ("TransactionDateOrdinal", "SeasonIndexCorrected", frame["TransactionDateOrdinal"], pd.Series(corrected_index, index=frame.index)),
    ]
    rows = []
    for a, b, x, y in pairs:
        recent = train_df["TransactionDate"] >= train_df["TransactionDate"].max() - pd.Timedelta(days=365)
        rows.append({
            "variable_1": a,
            "variable_2": b,
            "pearson": float(np.corrcoef(x, y)[0, 1]),
            "spearman": float(spearmanr(x, y).statistic),
            "pearson_last_365_days_only": float(np.corrcoef(x[recent], y[recent])[0, 1]) if a.startswith("Transaction") else np.nan,
            "n": int(len(x)),
        })
    return pd.DataFrame(rows), pearson, spearman


def margin_rate_by_recency(train_df: pd.DataFrame) -> pd.DataFrame:
    bins = [-1, 90, 180, 365, 730, 10**6]
    labels = ["0-90 days", "91-180 days", "181-365 days", "1-2 years", "over 2 years"]
    band = pd.cut(train_df["DaysSinceLastRecordedTransaction"], bins=bins, labels=labels)
    out = (
        train_df.assign(band=band, margin=(train_df["Status"] == POSITIVE).astype(int))
        .groupby("band", observed=False)
        .agg(n=("margin", "size"), margin=("margin", "sum"))
        .reset_index()
    )
    out["margin_rate"] = out["margin"] / out["n"].replace(0, np.nan)
    return out


def measurement_timing_table(label_summary: dict[str, Any], corr_rows: pd.DataFrame, season: dict[str, Any]) -> pd.DataFrame:
    """Keep source-reported snapshot metadata distinct from row-level events."""
    status = f"Reported account snapshot {INFORMATION_CUTOFF_JALALI}; {SOURCE_CONFIRMATION}"
    rows = [
        ["Status", status, "Snapshot reported; onset history absent", "Current Credit/Margin target",
         f"Agreement with collateral/debt comparison {label_summary['agreement_rule_status']:.4f}"],
        ["GuaranteeValue", status, "Snapshot reported; row update log absent", "Recorded collateral in rials", "Used in A and rule benchmark"],
        ["DebtBalance", status, "Snapshot reported; row update log absent", "Negative recorded debt in rials", "Used in A and rule benchmark"],
        ["ValueAtRisk", status, "Snapshot reported", "Recorded shortfall-related field", "Excluded from models"],
        ["ActiveCredits", status, "Snapshot reported", "Available credit field", f"Excluded; training debt correlation {corr_rows.iloc[0]['pearson']:.4f}"],
        ["DateOfLastTransaction", "Recorded transaction event date", "Date supplied for each row", "Recency at snapshot",
         f"Reference {RECENCY_REFERENCE_JALALI}; extraction {EXTRACTION_REFERENCE_JALALI}; relationship to first Margin onset unobserved"],
        ["SeasonOfLastTransaction", "Recorded quarter", "Year-quarter supplied", "Excluded from models",
         f"Date/season disagreement in {season['rows_in_months_10_12_recorded_as_q3']} winter records"],
        ["Age, Gender, Education, BranchID", status, "Master data in extract", "Descriptive inputs", "Age values retained; nominal fields one-hot encoded"],
    ]
    return pd.DataFrame(rows, columns=["variable","measured_at_or_source_status","timestamp_available","relation_to_target","empirical_evidence_or_limit"])


# --------------------------------------------------------------------------------------
# Pre-processing and folds
# --------------------------------------------------------------------------------------
def signed_log1p(x: np.ndarray) -> np.ndarray:
    """sign(x) * log(1 + |x|): a fixed (non-fitted) transform, so it cannot leak information."""
    x = np.asarray(x, dtype=np.float64)
    return np.sign(x) * np.log1p(np.abs(x))


# Variables spanning several orders of magnitude. For scale-sensitive models (logistic
# regression, neural networks) they are log-transformed before standardisation; tree-based
# models use the original scale, which leaves split thresholds interpretable in IRR / days.
LOG_COLUMNS = {"GuaranteeValue", "DebtBalance", "DaysSinceLastRecordedTransaction", "CoverageRatio"}
PREPROCESSING_VERSION = "r3-signedlog-snapshot20231206"


def make_preprocessor(numeric: list[str], categorical: list[str], scale_numeric: bool) -> ColumnTransformer:
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric and scale_numeric:
        log_cols = [c for c in numeric if c in LOG_COLUMNS]
        plain = [c for c in numeric if c not in LOG_COLUMNS]
        if log_cols:
            transformers.append(("log", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("signed_log1p", FunctionTransformer(signed_log1p, feature_names_out="one-to-one")),
                ("scaler", StandardScaler()),
            ]), log_cols))
        if plain:
            transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median")),
                                                  ("scaler", StandardScaler())]), plain))
    elif numeric:
        transformers.append(("num", Pipeline([("imputer", SimpleImputer(strategy="median"))]), numeric))
    if categorical:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)),
            ]),
            categorical,
        ))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def needs_scaling(family: str) -> bool:
    return family in ANN_FAMILIES or family == "logistic"


@dataclass
class Fold:
    train_idx: np.ndarray
    valid_idx: np.ndarray
    x_train_raw: pd.DataFrame
    x_valid_raw: pd.DataFrame
    spec: dict[str, Any]
    x_train: np.ndarray
    x_valid: np.ndarray
    y_train: np.ndarray
    y_valid: np.ndarray


def make_cv(y: np.ndarray, seed: int = SEED) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=seed)
    return [(tr, va) for tr, va in cv.split(np.zeros(len(y)), y)]


def prepare_folds(x: pd.DataFrame, y: np.ndarray, spec: dict[str, Any], scale: bool,
                  splits: list[tuple[np.ndarray, np.ndarray]]) -> list[Fold]:
    folds = []
    for tr, va in splits:
        pre = make_preprocessor(spec["numeric"], spec["categorical"], scale)
        folds.append(Fold(
            train_idx=tr,
            valid_idx=va,
            x_train_raw=x.iloc[tr].copy(),
            x_valid_raw=x.iloc[va].copy(),
            spec=spec,
            x_train=np.asarray(pre.fit_transform(x.iloc[tr]), dtype=np.float64),
            x_valid=np.asarray(pre.transform(x.iloc[va]), dtype=np.float64),
            y_train=y[tr],
            y_valid=y[va],
        ))
    return folds


# --------------------------------------------------------------------------------------
# Models
# --------------------------------------------------------------------------------------
class EarlyStoppedMLP(BaseEstimator, ClassifierMixin):
    """One-hidden-layer MLP with AP-based early stopping.

    The same training rule is used in tuning and final fitting.  ``fit`` creates
    an internal validation split *before* any optional resampling performed by
    callers.  ``fit_with_validation`` is provided for imbalance-sensitivity
    analyses so that the validation set can explicitly remain unsampled.
    """

    def __init__(self, hidden_units: int = 16, activation: str = "relu", alpha: float = 1e-4,
                 batch_size: int = 64, learning_rate_init: float = 1e-3, max_epochs: int = ANN_MAX_EPOCHS,
                 patience: int = ANN_PATIENCE, validation_fraction: float = ANN_VALIDATION_FRACTION,
                 class_weighting: bool = True, random_state: int | None = None, track_training: bool = False):
        self.hidden_units = hidden_units
        self.activation = activation
        self.alpha = alpha
        self.batch_size = batch_size
        self.learning_rate_init = learning_rate_init
        self.max_epochs = max_epochs
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.class_weighting = class_weighting
        self.random_state = random_state
        self.track_training = track_training

    def _fit_core(self, x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray,
                  sample_weight: np.ndarray | None = None) -> "EarlyStoppedMLP":
        if sample_weight is not None:
            w_tr = np.asarray(sample_weight)
        elif self.class_weighting:
            w_tr = compute_sample_weight("balanced", y_tr)
        else:
            w_tr = None
        model = MLPClassifier(
            hidden_layer_sizes=(int(self.hidden_units),), activation=self.activation, solver="adam",
            alpha=float(self.alpha), batch_size=int(min(self.batch_size, len(y_tr))),
            learning_rate_init=float(self.learning_rate_init), shuffle=True, random_state=self.random_state,
        )
        best_score, best_state, best_epoch, wait = -np.inf, None, 0, 0
        history = []
        classes = np.array([0, 1])
        for epoch in range(1, int(self.max_epochs) + 1):
            model.partial_fit(x_tr, y_tr, sample_weight=w_tr, classes=classes)
            p_va = model.predict_proba(x_va)[:, 1]
            val_ap = average_precision_score(y_va, p_va)
            tr_ap = average_precision_score(y_tr, model.predict_proba(x_tr)[:, 1]) if self.track_training else np.nan
            history.append((epoch, tr_ap, val_ap))
            if val_ap > best_score + ANN_MIN_DELTA:
                best_score, best_epoch, wait = val_ap, epoch, 0
                best_state = (copy.deepcopy(model.coefs_), copy.deepcopy(model.intercepts_))
            else:
                wait += 1
                if wait >= self.patience:
                    break
        if best_state is not None:
            model.coefs_, model.intercepts_ = best_state
        self.model_ = model
        self.best_epoch_ = best_epoch
        self.epochs_run_ = len(history)
        self.best_validation_ap_ = float(best_score)
        self.history_ = pd.DataFrame(history, columns=["epoch", "training_average_precision", "validation_average_precision"])
        self.classes_ = classes
        return self

    def fit(self, x: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "EarlyStoppedMLP":
        y = np.asarray(y)
        tr, va = train_test_split(np.arange(len(y)), test_size=self.validation_fraction,
                                  stratify=y, random_state=self.random_state)
        sw = np.asarray(sample_weight)[tr] if sample_weight is not None else None
        return self._fit_core(x[tr], y[tr], x[va], y[va], sw)

    def fit_with_validation(self, x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va: np.ndarray,
                            sample_weight: np.ndarray | None = None) -> "EarlyStoppedMLP":
        return self._fit_core(np.asarray(x_tr), np.asarray(y_tr), np.asarray(x_va), np.asarray(y_va), sample_weight)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(x)

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] >= 0.5).astype(int)


def make_model(family: str, params: dict[str, Any], seed: int, weighting: bool = True,
               max_epochs: int = ANN_MAX_EPOCHS) -> Any:
    cw = "balanced" if weighting else None
    if family == "logistic":
        return LogisticRegression(C=1.0, class_weight=cw, solver="liblinear", max_iter=5000, random_state=seed)
    if family in TREE_FAMILIES:
        return DecisionTreeClassifier(
            criterion="gini" if family == "tree_gini" else "entropy",
            max_depth=params.get("max_depth"),
            min_samples_split=int(params.get("min_samples_split", 2)),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            ccp_alpha=float(params.get("ccp_alpha", 0.0)),
            class_weight=cw,
            random_state=seed,
        )
    if family == "rf":
        return RandomForestClassifier(
            n_estimators=RF_N_ESTIMATORS,
            max_depth=params.get("max_depth"),
            min_samples_leaf=int(params.get("min_samples_leaf", 1)),
            max_features=params.get("max_features", "sqrt"),
            max_samples=params.get("max_samples"),
            class_weight="balanced_subsample" if weighting else None,
            n_jobs=1,
            random_state=seed,
        )
    if family == "hgb":
        return HistGradientBoostingClassifier(
            learning_rate=float(params["learning_rate"]),
            max_leaf_nodes=int(params["max_leaf_nodes"]),
            max_depth=params.get("max_depth"),
            min_samples_leaf=int(params["min_samples_leaf"]),
            l2_regularization=float(params["l2_regularization"]),
            max_iter=int(params["max_iter"]),
            early_stopping=False,
            class_weight=cw,
            random_state=seed,
        )
    if family in ANN_FAMILIES:
        return EarlyStoppedMLP(
            hidden_units=int(params["hidden_units"]),
            activation="logistic" if family == "ann_logistic" else "relu",
            alpha=float(params["alpha"]),
            batch_size=int(params["batch_size"]),
            learning_rate_init=float(params["learning_rate_init"]),
            max_epochs=max_epochs,
            class_weighting=weighting,
            random_state=seed,
        )
    raise ValueError(family)


def fit_predict(family: str, params: dict[str, Any], seed: int, x_tr: np.ndarray, y_tr: np.ndarray,
                x_te: np.ndarray, weighting: bool = True, max_epochs: int = ANN_MAX_EPOCHS) -> tuple[np.ndarray, int]:
    model = make_model(family, params, seed, weighting, max_epochs)
    model.fit(x_tr, y_tr)
    epoch = int(getattr(model, "best_epoch_", 0))
    return model.predict_proba(x_te)[:, 1], epoch


def ann_fit_predict_raw(family: str, params: dict[str, Any], seed: int,
                        x_train_raw: pd.DataFrame, y_train: np.ndarray, x_eval_raw: pd.DataFrame,
                        spec: dict[str, Any], weighting: bool = True, max_epochs: int = ANN_MAX_EPOCHS,
                        track_training: bool = False) -> tuple[np.ndarray, int, EarlyStoppedMLP, ColumnTransformer]:
    """Fit one ANN with leakage-safe internal validation and preprocessing.

    The ANN fit/early-stopping validation split is created on raw rows first.
    Imputation, signed-log transforms, scaling and one-hot encoding are then fit ONLY
    on the ANN fitting subset.  The internal validation and external evaluation rows
    are transformed without contributing to preprocessing estimates.
    """
    if family not in ANN_FAMILIES:
        raise ValueError("ann_fit_predict_raw is ANN-only")
    y_train = np.asarray(y_train)
    fit_idx, val_idx = train_test_split(
        np.arange(len(y_train)), test_size=ANN_VALIDATION_FRACTION,
        stratify=y_train, random_state=seed
    )
    pre = make_preprocessor(spec["numeric"], spec["categorical"], True)
    x_fit = np.asarray(pre.fit_transform(x_train_raw.iloc[fit_idx]), dtype=np.float64)
    x_val = np.asarray(pre.transform(x_train_raw.iloc[val_idx]), dtype=np.float64)
    x_eval = np.asarray(pre.transform(x_eval_raw), dtype=np.float64)
    model = make_model(family, params, seed, weighting, max_epochs)
    model.set_params(track_training=track_training)
    model.fit_with_validation(x_fit, y_train[fit_idx], x_val, y_train[val_idx])
    return model.predict_proba(x_eval)[:, 1], int(model.best_epoch_), model, pre


SEED_BASE = {"logistic": 0, "tree_gini": 10, "tree_entropy": 20, "rf": 30, "hgb": 40, "ann_logistic": 50, "ann_relu": 60}


# --------------------------------------------------------------------------------------
# Fitness (5-fold CV Average Precision (AP) on training data only) with a persistent cache
# --------------------------------------------------------------------------------------
class FitnessCache:
    def __init__(self, path: Path):
        self.path = path
        self.data: dict[str, list[float]] = {}
        if path.exists():
            self.data = json.loads(path.read_text(encoding="utf-8"))
        self._dirty = 0

    def get(self, key: str) -> list[float] | None:
        return self.data.get(key)

    def put(self, key: str, value: list[float]) -> None:
        self.data[key] = value
        self._dirty += 1
        if self._dirty >= 25:
            self.flush()

    def flush(self) -> None:
        if self._dirty:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.data), encoding="utf-8")
            tmp.replace(self.path)
            self._dirty = 0


def _fold_score(family: str, params: dict[str, Any], seed: int, fold: Fold, max_epochs: int) -> tuple[float, int]:
    if family in ANN_FAMILIES:
        prob, epoch, _, _ = ann_fit_predict_raw(
            family, params, seed, fold.x_train_raw, fold.y_train, fold.x_valid_raw,
            fold.spec, True, max_epochs
        )
    else:
        prob, epoch = fit_predict(family, params, seed, fold.x_train, fold.y_train, fold.x_valid, True, max_epochs)
    return float(average_precision_score(fold.y_valid, prob)), epoch


def cv_fitness_many(family: str, candidates: list[dict[str, Any]], folds: list[Fold], cache: FitnessCache,
                    max_epochs: int = ANN_MAX_EPOCHS, cache_tag: str = "") -> list[list[float]]:
    """Mean and SD of 5-fold CV Average Precision (AP) for many candidates; uncached ones run in parallel."""
    keys = [signature(c) + cache_tag for c in candidates]
    todo = [(k, c) for k, c in dict(zip(keys, candidates)).items() if cache.get(k) is None]
    if todo:
        tasks = [
            (k, c, fi)
            for k, c in todo
            for fi in range(len(folds))
        ]
        if (family in TREE_FAMILIES or family == "logistic") and len(tasks) <= 60:
            results = [
                _fold_score(family, c, stable_candidate_seed(c, SEED + SEED_BASE[family], fi), folds[fi], max_epochs)
                for _, c, fi in tasks
            ]
        elif family in TREE_FAMILIES or family == "logistic":
            results = Parallel(n_jobs=N_JOBS, backend="loky", batch_size=64)(
                delayed(_fold_score)(family, c, stable_candidate_seed(c, SEED + SEED_BASE[family], fi), folds[fi], max_epochs)
                for _, c, fi in tasks
            )
        else:
            results = Parallel(n_jobs=N_JOBS, backend="loky")(
                delayed(_fold_score)(family, c, stable_candidate_seed(c, SEED + SEED_BASE[family], fi), folds[fi], max_epochs)
                for _, c, fi in tasks
            )
        per_key: dict[str, list[tuple[float, int]]] = {}
        for (k, _, _), res in zip(tasks, results):
            per_key.setdefault(k, []).append(res)
        for k, vals in per_key.items():
            scores = [v[0] for v in vals]
            epochs = [v[1] for v in vals]
            cache.put(k, [float(np.mean(scores)), float(np.std(scores, ddof=1)), float(np.mean(epochs))])
    return [cache.get(k) for k in keys]


# --------------------------------------------------------------------------------------
# Genetic algorithm, random search, exhaustive grid
# --------------------------------------------------------------------------------------
def run_ga(space: dict[str, list[Any]], evaluate_many: Callable[[list[dict[str, Any]]], list[float]],
           population_size: int, generations: int, seed: int) -> dict[str, Any]:
    """GA with a fixed unique-evaluation budget across seeds.

    The initial population is unique.  Each subsequent generation retains two
    elites and introduces ``population_size-2`` previously unseen candidates.
    Therefore every run evaluates exactly
    ``population_size + (generations-1)*(population_size-2)`` unique candidates
    (unless the entire search space is smaller).  This makes GA/random-search
    comparisons use the same fixed budget in every repetition.
    """
    rng = np.random.default_rng(seed); keys = list(space); pool = all_candidates(space)
    max_budget = min(len(pool), population_size + max(0, generations-1) * max(0, population_size-2))
    if population_size > len(pool): population_size = len(pool)
    initial_idx = rng.choice(len(pool), size=population_size, replace=False)
    population = [dict(pool[i]) for i in initial_idx]
    seen: dict[str,float] = {}; history=[]

    def eval_population(pop: list[dict[str,Any]]) -> np.ndarray:
        unseen = [ind for ind in pop if signature(ind) not in seen]
        if unseen:
            vals = evaluate_many(unseen)
            for ind,val in zip(unseen,vals): seen[signature(ind)] = float(val)
        return np.array([seen[signature(ind)] for ind in pop], dtype=float)

    for generation in range(1, generations+1):
        scores = eval_population(population); order=np.argsort(scores)[::-1]
        history.append({"generation":generation,"best_average_precision":float(scores[order[0]]),
                        "mean_average_precision":float(scores.mean()),"unique_candidates_evaluated":len(seen),
                        "fixed_unique_evaluation_budget":max_budget})
        if generation == generations or len(seen) >= max_budget: break
        elites=[dict(population[int(order[0])]),dict(population[int(order[1])])]
        def tournament():
            idx=rng.choice(len(population),size=min(3,len(population)),replace=False)
            return population[int(idx[np.argmax(scores[idx])])]
        children=elites[:]
        attempts=0
        while len(children)<population_size and len(seen)+sum(signature(c) not in seen for c in children[2:]) < max_budget:
            p1,p2=tournament(),tournament()
            child={k:(p1[k] if rng.random()<0.5 else p2[k]) for k in keys} if rng.random()<0.80 else dict(p1)
            for k in keys:
                if rng.random()<0.20: child[k]=space[k][int(rng.integers(0,len(space[k])))]
            sig=signature(child); attempts+=1
            if sig in seen or any(signature(c)==sig for c in children):
                if attempts>100:
                    remaining=[c for c in pool if signature(c) not in seen and all(signature(x)!=signature(c) for x in children)]
                    if not remaining: break
                    child=dict(remaining[int(rng.integers(0,len(remaining)))])
                    attempts=0
                else: continue
            children.append(child)
        population=children
    # Ensure the reported best is among the fixed set of actually evaluated unique candidates.
    best_sig=max(seen,key=seen.get); best=json.loads(best_sig)
    return {"best":best,"best_score":float(seen[best_sig]),"history":pd.DataFrame(history),
            "n_unique":len(seen),"fixed_budget":max_budget,"evaluated":dict(seen)}


def all_candidates(space: dict[str, list[Any]]) -> list[dict[str, Any]]:
    keys = list(space)
    return [dict(zip(keys, combo)) for combo in itertools.product(*[space[k] for k in keys])]


def random_search(space: dict[str, list[Any]], evaluate_many: Callable[[list[dict[str, Any]]], list[float]],
                  n_evaluations: int, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    pool = all_candidates(space)
    pick = rng.choice(len(pool), size=min(n_evaluations, len(pool)), replace=False)
    cands = [pool[i] for i in pick]
    vals = np.asarray(evaluate_many(cands))
    best = int(np.argmax(vals))
    return {"best": cands[best], "best_score": float(vals[best]), "n_unique": len(cands)}


# --------------------------------------------------------------------------------------
# Thresholds and metrics
# --------------------------------------------------------------------------------------
def f1_optimal_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    if thresholds.size == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    best = np.nanmax(f1)
    candidates = np.flatnonzero(np.isclose(f1, best, rtol=1e-12, atol=1e-12))
    return float(thresholds[int(candidates[np.argmax(recall[:-1][candidates])])])


def cost_optimal_threshold(y_true: np.ndarray, prob: np.ndarray, cost_ratio: float) -> float:
    """Threshold minimising cost = cost_ratio * FN + FP on out-of-fold training predictions."""
    grid = np.unique(np.concatenate([[0.0, 1.0 + 1e-9], prob]))
    order = np.argsort(prob)
    p_sorted, y_sorted = prob[order], y_true[order]
    pos_total = y_true.sum()
    best_t, best_c = 0.5, np.inf
    for t in grid:
        k = np.searchsorted(p_sorted, t, side="left")
        fn = y_sorted[:k].sum()
        fp = (len(y_sorted) - k) - (pos_total - fn)
        c = cost_ratio * fn + fp
        if c < best_c - 1e-12:
            best_c, best_t = c, float(t)
    return best_t


def confusion_counts(y_true: np.ndarray, pred: np.ndarray) -> tuple[int, int, int, int]:
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    return tn, fp, fn, tp


def metrics_from_counts(tn: float, fp: float, fn: float, tp: float) -> dict[str, float]:
    n = tn + fp + fn + tp
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else float("nan")
    return {
        "accuracy": (tp + tn) / n,
        "balanced_accuracy": (recall + specificity) / 2,
        "precision_margin": precision,
        "recall_margin": recall,
        "f1_margin": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "specificity_credit": specificity,
    }


def trapezoidal_pr_auc(y_true: np.ndarray, prob: np.ndarray) -> float:
    """Area under the empirical precision-recall curve using trapezoidal integration.

    This is intentionally kept separate from Average Precision (AP). Scikit-learn's
    ``average_precision_score`` is a step-weighted summary and must not be labelled
    as trapezoidal PR-AUC. Both are exported so the manuscript can report them
    without terminological ambiguity.
    """
    precision, recall, _ = precision_recall_curve(y_true, prob)
    return float(skm.auc(recall, precision))


def metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float]:
    pred = (prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_counts(y_true, pred)
    out = metrics_from_counts(tn, fp, fn, tp)
    out["average_precision_margin"] = float(average_precision_score(y_true, prob))
    out["pr_auc_margin"] = trapezoidal_pr_auc(y_true, prob)
    out.update({"tn": tn, "fp": fp, "fn": fn, "tp": tp})
    return out


def stratified_bootstrap_indices(y: np.ndarray, n_bootstrap: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    neg, pos = np.flatnonzero(y == 0), np.flatnonzero(y == 1)
    out = np.empty((n_bootstrap, len(y)), dtype=np.int64)
    for b in range(n_bootstrap):
        out[b] = np.concatenate([rng.choice(neg, len(neg), replace=True), rng.choice(pos, len(pos), replace=True)])
    return out


def bootstrap_metric_matrix(y: np.ndarray, runs: np.ndarray, thresholds: float | np.ndarray, boot: np.ndarray) -> dict[str, np.ndarray]:
    """For each shared test bootstrap: metric of each run, then mean over runs.

    ANN runs use their own training-derived threshold; deterministic models have
    a one-element threshold vector.  This separates test-sample uncertainty from
    between-seed ANN variability.
    """
    thr = np.asarray(thresholds, dtype=float).reshape(-1)
    if thr.size == 1 and runs.shape[0] > 1:
        thr = np.repeat(thr, runs.shape[0])
    if thr.size != runs.shape[0]:
        raise ValueError("Number of thresholds must equal number of prediction runs")
    out = {m: np.empty(len(boot)) for m in METRIC_COLUMNS}
    preds = np.vstack([(runs[i] >= thr[i]).astype(np.int8) for i in range(runs.shape[0])])
    for b, idx in enumerate(boot):
        yb = y[idx]
        acc = {m: [] for m in METRIC_COLUMNS}
        for r in range(runs.shape[0]):
            pb = preds[r, idx]
            tp = int(np.sum(pb & yb)); fp = int(np.sum(pb)) - tp
            fn = int(np.sum(yb)) - tp; tn = len(yb) - tp - fp - fn
            mm = metrics_from_counts(tn, fp, fn, tp)
            for k in THRESHOLD_METRICS:
                acc[k].append(mm[k])
            acc["average_precision_margin"].append(average_precision_score(yb, runs[r, idx]))
            acc["pr_auc_margin"].append(trapezoidal_pr_auc(yb, runs[r, idx]))
        for k in METRIC_COLUMNS:
            out[k][b] = float(np.mean(acc[k]))
    return out


# --------------------------------------------------------------------------------------
# Specification-level analysis
# --------------------------------------------------------------------------------------
@dataclass
class SpecContext:
    key: str
    spec: dict[str, Any]
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray
    splits: list[tuple[np.ndarray, np.ndarray]]
    folds_raw: list[Fold] = field(default_factory=list)
    folds_scaled: list[Fold] = field(default_factory=list)
    pre_raw: ColumnTransformer | None = None
    pre_scaled: ColumnTransformer | None = None
    xtr_raw: np.ndarray | None = None
    xte_raw: np.ndarray | None = None
    xtr_scaled: np.ndarray | None = None
    xte_scaled: np.ndarray | None = None

    def folds(self, family: str) -> list[Fold]:
        return self.folds_scaled if needs_scaling(family) else self.folds_raw

    def matrices(self, family: str) -> tuple[np.ndarray, np.ndarray]:
        return (self.xtr_scaled, self.xte_scaled) if needs_scaling(family) else (self.xtr_raw, self.xte_raw)


def build_context(key: str, train_df: pd.DataFrame, test_df: pd.DataFrame, y_train: np.ndarray,
                  y_test: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> SpecContext:
    spec = FEATURE_SPECS[key]
    cols = spec["numeric"] + spec["categorical"]
    ctx = SpecContext(key, spec, train_df[cols].copy(), test_df[cols].copy(), y_train, y_test, splits)
    ctx.folds_raw = prepare_folds(ctx.x_train, y_train, spec, False, splits)
    ctx.folds_scaled = prepare_folds(ctx.x_train, y_train, spec, True, splits)
    ctx.pre_raw = make_preprocessor(spec["numeric"], spec["categorical"], False)
    ctx.pre_scaled = make_preprocessor(spec["numeric"], spec["categorical"], True)
    ctx.xtr_raw = np.asarray(ctx.pre_raw.fit_transform(ctx.x_train), dtype=np.float64)
    ctx.xte_raw = np.asarray(ctx.pre_raw.transform(ctx.x_test), dtype=np.float64)
    ctx.xtr_scaled = np.asarray(ctx.pre_scaled.fit_transform(ctx.x_train), dtype=np.float64)
    ctx.xte_scaled = np.asarray(ctx.pre_scaled.transform(ctx.x_test), dtype=np.float64)
    return ctx


def oof_probability_runs(ctx: SpecContext, family: str, params: dict[str, Any], n_seeds: int) -> tuple[np.ndarray, list[list[float]], list[int], list[int]]:
    """Generate one complete OOF probability vector per evaluation run.

    For ANN families each final seed gets its own OOF vector and therefore its own
    threshold.  This prevents mixing an averaged ANN threshold with single-run test
    metrics.  Deterministic families return one OOF vector.
    """
    folds = ctx.folds(family)
    run_seeds = [3101 + i for i in range(n_seeds)] if family in ANN_FAMILIES else [SEED]
    out = np.zeros((len(run_seeds), len(ctx.y_train)), dtype=float)
    fold_aps: list[list[float]] = [[] for _ in run_seeds]
    epochs: list[int] = []
    jobs = []
    for ri, run_seed in enumerate(run_seeds):
        for fi, fold in enumerate(folds):
            sd = stable_candidate_seed(params, run_seed, fi)
            jobs.append((ri, fi, sd, fold))
    if family in ANN_FAMILIES:
        vals4 = Parallel(n_jobs=N_JOBS, backend="loky")(
            delayed(ann_fit_predict_raw)(family, params, sd, fold.x_train_raw, fold.y_train,
                                         fold.x_valid_raw, fold.spec, True, ANN_MAX_EPOCHS, False)
            for _, _, sd, fold in jobs
        )
        vals = [(v[0], v[1]) for v in vals4]
    elif family in TREE_FAMILIES or family == "logistic":
        vals = [fit_predict(family, params, sd, fold.x_train, fold.y_train, fold.x_valid) for _, _, sd, fold in jobs]
    else:
        vals = Parallel(n_jobs=N_JOBS, backend="loky")(
            delayed(fit_predict)(family, params, sd, fold.x_train, fold.y_train, fold.x_valid)
            for _, _, sd, fold in jobs
        )
    for (ri, fi, _, fold), (prob, ep) in zip(jobs, vals):
        out[ri, fold.valid_idx] = prob
        fold_aps[ri].append(float(average_precision_score(fold.y_valid, prob)))
        epochs.append(ep)
    return out, fold_aps, epochs, run_seeds


def final_test_runs(ctx: SpecContext, family: str, params: dict[str, Any], run_seeds: list[int]) -> tuple[np.ndarray, list[Any], list[int]]:
    if family in ANN_FAMILIES:
        def one_ann(seed: int) -> tuple[np.ndarray, Any, int]:
            prob, ep, model, _ = ann_fit_predict_raw(
                family, params, seed, ctx.x_train, ctx.y_train, ctx.x_test, ctx.spec,
                True, ANN_MAX_EPOCHS, True
            )
            return prob, model, ep
        fitted = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(one_ann)(seed) for seed in run_seeds)
    else:
        xtr, xte = ctx.matrices(family)
        def one(seed: int) -> tuple[np.ndarray, Any, int]:
            model = make_model(family, params, seed)
            model.fit(xtr, ctx.y_train)
            return model.predict_proba(xte)[:, 1], model, int(getattr(model, "best_epoch_", 0))
        if family in ("rf", "hgb"):
            fitted = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(one)(seed) for seed in run_seeds)
        else:
            fitted = [one(seed) for seed in run_seeds]
    return np.vstack([x[0] for x in fitted]), [x[1] for x in fitted], [x[2] for x in fitted]


def evaluate_spec(ctx: SpecContext, tuned: dict[str, dict[str, Any]], profile: Profile, boot: np.ndarray,
                  include_tuned: bool = True, ann_seeds: int | None = None) -> dict[str, Any]:
    """Fit all models; all decision thresholds are derived only from training OOF predictions."""
    ann_seeds = ann_seeds or profile.ann_final_seeds
    specs: list[tuple[str, str, bool, dict[str, Any]]] = [("logistic_baseline", "logistic", False, {"C": 1.0})]
    for family in TUNED_FAMILIES:
        specs.append((f"{family}_baseline", family, False, BASELINES[space_key(family)]))
        if include_tuned and family in tuned:
            specs.append((f"{family}_ga", family, True, tuned[family]))
    models: dict[str, dict[str, Any]] = {}
    for key, family, is_tuned, params in specs:
        t0 = time.time()
        nruns = ann_seeds if family in ANN_FAMILIES else 1
        oof_runs, fold_aps_by_run, oof_epochs, run_seeds = oof_probability_runs(ctx, family, params, nruns)
        thresholds = np.array([f1_optimal_threshold(ctx.y_train, oof) for oof in oof_runs], dtype=float)
        runs, fitted, final_epochs = final_test_runs(ctx, family, params, run_seeds)
        models[key] = {
            "key": key, "family": family, "tuned": is_tuned, "params": params,
            "thresholds": thresholds, "threshold": float(np.mean(thresholds)),
            "oof_runs": oof_runs, "oof": np.mean(oof_runs, axis=0),
            "oof_fold_ap_by_run": fold_aps_by_run,
            "oof_fold_ap": [v for vals in fold_aps_by_run for v in vals],
            "oof_epochs": oof_epochs, "runs": runs, "fitted": fitted, "final_epochs": final_epochs,
            "run_seeds": run_seeds,
            "display": f"{FAMILY_LABEL[family]} {'GA-tuned' if is_tuned else 'baseline'}",
        }
        aps = [average_precision_score(ctx.y_test, r) for r in runs]
        log(f"    {ctx.key} {key}: test AP={np.mean(aps):.4f} thresholds(mean)={np.mean(thresholds):.4f} ({time.time()-t0:.0f}s)")

    rows, ci_rows, conf_rows, seed_rows, cv_rows = [], [], [], [], []
    for key, m in models.items():
        per_run = [metrics(ctx.y_test, r, float(t)) for r, t in zip(m["runs"], m["thresholds"])]
        frame = pd.DataFrame(per_run)
        boot_mat = bootstrap_metric_matrix(ctx.y_test, m["runs"], m["thresholds"], boot)
        m["boot"] = boot_mat
        row = {"spec": ctx.key, "model_key": key, "model": m["display"], "family": m["family"],
               "ga_tuned": m["tuned"], "decision_threshold": float(np.mean(m["thresholds"])),
               "decision_threshold_sd": float(np.std(m["thresholds"], ddof=1)) if len(m["thresholds"]) > 1 else 0.0,
               "decision_threshold_min": float(np.min(m["thresholds"])), "decision_threshold_max": float(np.max(m["thresholds"])),
               "n_final_runs": len(m["runs"]), "params": signature(m["params"])}
        ci_row = {"spec": ctx.key, "model_key": key, "model": m["display"],
                  "ci_source": "shared stratified bootstrap of test customers; ANN metrics averaged across independent runs within each resample"}
        for metric in METRIC_COLUMNS:
            row[metric] = float(frame[metric].mean())
            row[f"{metric}_sd"] = float(frame[metric].std(ddof=1)) if len(frame) > 1 else 0.0
            row[f"{metric}_min"] = float(frame[metric].min()); row[f"{metric}_max"] = float(frame[metric].max())
            lo, hi = np.percentile(boot_mat[metric], [2.5, 97.5])
            ci_row[f"{metric}_lower95"] = float(lo); ci_row[f"{metric}_upper95"] = float(hi)
            ci_row[f"{metric}_point_inside_ci"] = bool(lo - 1e-12 <= row[metric] <= hi + 1e-12)
        rows.append(row); ci_rows.append(ci_row)
        conf_rows.append({"spec": ctx.key, "model_key": key, "model": m["display"],
                          **{f"{c}_mean": float(frame[c].mean()) for c in ("tn","fp","fn","tp")},
                          **{f"{c}_sd": float(frame[c].std(ddof=1)) if len(frame)>1 else 0.0 for c in ("tn","fp","fn","tp")}})
        if m["family"] in ANN_FAMILIES:
            for i, r in enumerate(per_run):
                seed_rows.append({"spec": ctx.key, "model_key": key, "seed": m["run_seeds"][i],
                                  "decision_threshold": float(m["thresholds"][i]), "best_epoch": m["final_epochs"][i], **r})
        cv_per_run = [metrics(ctx.y_train, oof, float(t)) for oof, t in zip(m["oof_runs"], m["thresholds"])]
        cvf = pd.DataFrame(cv_per_run)
        cv_rows.append({
            "spec": ctx.key, "model_key": key, "model": m["display"],
            "cv_average_precision_mean_over_folds": float(np.mean(m["oof_fold_ap"])),
            "cv_average_precision_sd_over_folds": float(np.std(m["oof_fold_ap"], ddof=1)) if len(m["oof_fold_ap"])>1 else 0.0,
            "cv_pooled_oof_average_precision": float(cvf["average_precision_margin"].mean()),
            "cv_pooled_oof_pr_auc": float(cvf["pr_auc_margin"].mean()),
            "cv_oof_f1_at_selected_threshold": float(cvf["f1_margin"].mean()),
            "cv_oof_recall_at_selected_threshold": float(cvf["recall_margin"].mean()),
            "cv_oof_precision_at_selected_threshold": float(cvf["precision_margin"].mean()),
            "test_average_precision": row["average_precision_margin"], "test_f1": row["f1_margin"],
            "test_recall": row["recall_margin"], "test_precision": row["precision_margin"],
            "selected_threshold_mean": float(np.mean(m["thresholds"])),
            "mean_ann_stopping_epoch_cv": float(np.mean(m["oof_epochs"])) if m["family"] in ANN_FAMILIES else np.nan,
        })
    return {"models": models, "performance": pd.DataFrame(rows), "ci": pd.DataFrame(ci_rows),
            "confusion": pd.DataFrame(conf_rows), "ann_seeds": pd.DataFrame(seed_rows), "cv_stage": pd.DataFrame(cv_rows)}


# --------------------------------------------------------------------------------------
# Tuning stage (GA, stability, search comparison, epoch budget)
# --------------------------------------------------------------------------------------
def tuning_stage(ctx: SpecContext, profile: Profile, cache_dir: Path, tables: Path,
                 families: tuple[str, ...], stability: bool, search_comparison: bool,
                 cache_namespace: str) -> dict[str, Any]:
    tuned: dict[str, dict[str, Any]] = {}
    histories: dict[str, pd.DataFrame] = {}
    summary_rows, stability_rows, search_rows = [], [], []
    caches: dict[str, FitnessCache] = {}
    for family in families:
        space = SPACES[space_key(family)]
        cache = caches.setdefault(
            family,
            FitnessCache(
                cache_dir / (
                    f"fitness_{cache_namespace}_{PREPROCESSING_VERSION}_{ANN_RULE_VERSION}_{ctx.key}_{family}.json"
                    if family in ANN_FAMILIES
                    else f"fitness_{cache_namespace}_{PREPROCESSING_VERSION}_{ctx.key}_{family}.json"
                )
            ),
        )

        def evaluate_many(cands: list[dict[str, Any]], fam: str = family, c: FitnessCache = cache) -> list[float]:
            return [v[0] for v in cv_fitness_many(fam, cands, ctx.folds(fam), c)]

        t0 = time.time()
        if family in TREE_FAMILIES and profile.tree_grid and search_comparison:
            log(f"  {ctx.key} {family}: exhaustive grid over {space_size(space)} candidates")
            grid = all_candidates(space)
            for i in range(0, len(grid), 500):
                evaluate_many(grid[i:i + 500])
            cache.flush()
        ga = run_ga(space, evaluate_many, profile.ga_population, profile.ga_generations, SEED + SEED_BASE[family])
        cache.flush()
        tuned[family] = ga["best"]
        histories[family] = ga["history"]
        save_csv(ga["history"], tables / f"ga_history_{ctx.key}_{family}.csv")
        best_entry = cache.get(signature(ga["best"]))
        summary_rows.append({
            "spec": ctx.key, "family": family, "model": FAMILY_LABEL[family],
            "fitness": "Mean Average Precision (AP) for Margin over 5 stratified folds of the training set",
            "best_cv_average_precision": ga["best_score"], "best_cv_average_precision_sd_over_folds": best_entry[1],
            "best_parameters": signature(ga["best"]), "baseline_parameters": signature(BASELINES[space_key(family)]),
            "search_space_size": space_size(space), "population_size": profile.ga_population,
            "generations": profile.ga_generations, "selection": "Tournament (size 3)", "elitism": 2,
            "crossover": "Uniform, probability 0.80", "mutation": "Per-gene random reset, probability 0.20",
            "ga_seed": SEED + SEED_BASE[family], "unique_candidates_evaluated": ga["n_unique"],
            "fixed_unique_evaluation_budget": ga["fixed_budget"],
            "mean_ann_stopping_epoch_cv": best_entry[2] if family in ANN_FAMILIES else np.nan,
        })
        log(f"  {ctx.key} {family}: GA best CV Average Precision (AP)={ga['best_score']:.4f} {ga['best']} ({time.time() - t0:.0f}s)")

        if stability:
            n_seeds = (profile.ga_stability_seeds_tree if family in TREE_FAMILIES
                       else profile.ga_stability_seeds_ann if family in ANN_FAMILIES
                       else profile.ga_stability_seeds_ensemble)
            for s in range(n_seeds):
                res = ga if s == 0 else run_ga(space, evaluate_many, profile.ga_population, profile.ga_generations,
                                               SEED + SEED_BASE[family] + 100 * s)
                stability_rows.append({
                    "spec": ctx.key, "family": family, "ga_run": s + 1, "ga_seed": SEED + SEED_BASE[family] + 100 * s,
                    "best_cv_average_precision": res["best_score"], "unique_candidates_evaluated": res["n_unique"],
                    "params": signature(res["best"]),
                })
            cache.flush()
            log(f"  {ctx.key} {family}: GA stability over {n_seeds} GA seeds done")

        if search_comparison:
            budget = ga["fixed_budget"]
            if family in TREE_FAMILIES and profile.tree_grid:
                all_scores = [cache.get(signature(c))[0] for c in all_candidates(space)]
                search_rows.append({"spec":ctx.key,"family":family,"strategy":"Exhaustive grid reference",
                                    "run":1,"evaluations":len(all_scores),"fixed_budget_comparison":False,
                                    "best_cv_average_precision":float(np.max(all_scores))})
            ga_runs = [r for r in stability_rows if r["family"]==family and r["spec"]==ctx.key]
            if not ga_runs:
                ga_runs=[{"best_cv_average_precision":ga["best_score"],"unique_candidates_evaluated":ga["n_unique"]}]
            n_compare=len(ga_runs)
            for i,r in enumerate(ga_runs):
                search_rows.append({"spec":ctx.key,"family":family,"strategy":"Genetic algorithm","run":i+1,
                                    "evaluations":budget,"fixed_budget_comparison":True,
                                    "best_cv_average_precision":r["best_cv_average_precision"]})
            for i in range(n_compare):
                rs=random_search(space,evaluate_many,budget,SEED+7000+31*i+SEED_BASE[family])
                search_rows.append({"spec":ctx.key,"family":family,"strategy":"Random search","run":i+1,
                                    "evaluations":budget,"fixed_budget_comparison":True,
                                    "best_cv_average_precision":rs["best_score"]})
            cache.flush()
    return {
        "tuned": tuned,
        "histories": histories,
        "summary": pd.DataFrame(summary_rows),
        "stability": pd.DataFrame(stability_rows),
        "search": pd.DataFrame(search_rows),
        "caches": caches,
    }


def epoch_budget_sensitivity(ctx: SpecContext, profile: Profile, caches: dict[str, FitnessCache]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for family in ANN_FAMILIES:
        cache = caches[family]
        ranked = sorted(
            ((json.loads(k), v[0]) for k, v in cache.data.items() if "#" not in k),
            key=lambda kv: kv[1], reverse=True,
        )[: profile.epoch_top_candidates]
        cands = [c for c, _ in ranked]
        if not cands:
            continue
        per_budget = {}
        for budget in profile.epoch_budgets:
            vals = cv_fitness_many(family, cands, ctx.folds(family), cache, max_epochs=budget, cache_tag=f"#epochs={budget}")
            per_budget[budget] = vals
            for rank, (c, v) in enumerate(zip(cands, vals), start=1):
                rows.append({"spec": ctx.key, "family": family, "max_epochs": budget, "candidate_rank_at_200": rank,
                             "candidate": signature(c), "cv_average_precision": v[0], "cv_average_precision_sd": v[1], "mean_stopping_epoch": v[2]})
        cache.flush()
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame, pd.DataFrame()
    ref = ANN_MAX_EPOCHS if ANN_MAX_EPOCHS in profile.epoch_budgets else max(profile.epoch_budgets)
    summ = []
    for (spec, family), g in frame.groupby(["spec", "family"]):
        base = g[g["max_epochs"] == ref].set_index("candidate")["cv_average_precision"]
        for budget, gb in g.groupby("max_epochs"):
            s = gb.set_index("candidate")["cv_average_precision"].reindex(base.index)
            rho = spearmanr(base.values, s.values).statistic if len(base) > 2 else np.nan
            summ.append({"spec": spec, "family": family, "max_epochs": budget, "rank_correlation_with_reference": rho,
                         "same_best_candidate_as_reference": bool(s.idxmax() == base.idxmax()),
                         "best_cv_average_precision": float(s.max()), "mean_stopping_epoch": float(gb["mean_stopping_epoch"].mean())})
    return frame, pd.DataFrame(summ)


# --------------------------------------------------------------------------------------
# Threshold policies and expected cost
# --------------------------------------------------------------------------------------
def threshold_policies(ctx: SpecContext, models: dict[str, Any]) -> pd.DataFrame:
    rows = []
    n_test, n_pos = len(ctx.y_test), int(ctx.y_test.sum())
    for key, m in models.items():
        policy_sets: list[tuple[str, np.ndarray]] = [
            ("Fixed 0.5", np.repeat(0.5, len(m["runs"]))),
            ("F1-optimal on each run's OOF training predictions", np.asarray(m["thresholds"], dtype=float)),
        ]
        for ratio in COST_RATIOS:
            th = np.array([cost_optimal_threshold(ctx.y_train, oof, ratio) for oof in m["oof_runs"]], dtype=float)
            policy_sets.append((f"Cost-optimal on each run's OOF training predictions (FN:FP = {ratio}:1)", th))
        for name, ths in policy_sets:
            per = pd.DataFrame([metrics(ctx.y_test, run, float(t)) for run,t in zip(m["runs"],ths)]).mean(numeric_only=True)
            row = {"spec": ctx.key, "model_key": key, "model": m["display"], "policy": name,
                   "threshold": float(np.mean(ths)), "threshold_sd": float(np.std(ths,ddof=1)) if len(ths)>1 else 0.0,
                   "cost_interpretation": "relative scenario only; not observed monetary loss"}
            row.update({c: float(per[c]) for c in (*METRIC_COLUMNS,"tn","fp","fn","tp")})
            for ratio in COST_RATIOS:
                cost = ratio * per["fn"] + per["fp"]
                row[f"expected_relative_cost_per_1000_r{ratio}"] = 1000 * cost / n_test
                row[f"cost_relative_to_no_screening_r{ratio}"] = cost / (ratio * n_pos)
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_sweep(ctx: SpecContext, models: dict[str, Any], keys: list[str]) -> pd.DataFrame:
    """Threshold sensitivity using OOF training predictions only.

    The designated test subset is not scanned across a threshold grid. Test
    performance is evaluated only for the pre-specified policies in ``threshold_policies``
    (fixed 0.5, F1-optimal OOF, and OOF cost-optimal thresholds).
    """
    rows = []
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    for key in keys:
        m = models[key]
        for t in grid:
            mo = metrics(ctx.y_train, m["oof"], t)
            rows.append({"spec": ctx.key, "model_key": key, "threshold": float(t),
                         "oof_precision": mo["precision_margin"], "oof_recall": mo["recall_margin"],
                         "oof_f1": mo["f1_margin"], "oof_balanced_accuracy": mo["balanced_accuracy"],
                         "oof_fp": mo["fp"], "oof_fn": mo["fn"]})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Paired comparisons
# --------------------------------------------------------------------------------------
def paired_tests(spec_label: str, pairs: list[tuple[str, dict[str, Any], str, dict[str, Any]]], y_test: np.ndarray) -> pd.DataFrame:
    rows = []
    for metric in ("average_precision_margin", "pr_auc_margin", "f1_margin", "recall_margin", "precision_margin", "balanced_accuracy"):
        block = []
        for name1, m1, name2, m2 in pairs:
            point1 = float(np.mean([metrics(y_test, r, float(t))[metric] for r, t in zip(m1["runs"], m1["thresholds"])]))
            point2 = float(np.mean([metrics(y_test, r, float(t))[metric] for r, t in zip(m2["runs"], m2["thresholds"])]))
            diff = m1["boot"][metric] - m2["boot"][metric]
            b = len(diff)
            p = min(1.0, 2 * min((np.sum(diff <= 0)+1)/(b+1), (np.sum(diff >= 0)+1)/(b+1)))
            block.append({"comparison_set": spec_label, "metric": metric, "model_1": name1, "model_2": name2,
                          "value_1": point1, "value_2": point2, "difference": point1-point2,
                          "difference_lower95": float(np.percentile(diff,2.5)),
                          "difference_upper95": float(np.percentile(diff,97.5)), "p_raw": p,
                          "test_family": f"paired bootstrap: {metric}"})
        adj = holm_adjust([r["p_raw"] for r in block])
        for r,a in zip(block,adj):
            r["p_holm"] = a; r["significant_holm_0.05"] = bool(a < 0.05); rows.append(r)

    mc = []
    for name1, m1, name2, m2 in pairs:
        # McNemar requires one paired class vector per model. Repeated ANN runs are
        # intentionally not collapsed by majority vote; such comparisons are NA.
        if len(m1["runs"]) != 1 or len(m2["runs"]) != 1:
            rows.append({"comparison_set": spec_label, "metric": "McNemar exact (predicted classes)",
                         "model_1": name1, "model_2": name2, "value_1": np.nan, "value_2": np.nan,
                         "difference": np.nan, "difference_lower95": np.nan, "difference_upper95": np.nan,
                         "p_raw": np.nan, "p_holm": np.nan, "significant_holm_0.05": False,
                         "test_family": "McNemar; not applicable to repeated independent ANN runs"})
            continue
        p1 = (m1["runs"][0] >= float(m1["thresholds"][0])).astype(int)
        p2 = (m2["runs"][0] >= float(m2["thresholds"][0])).astype(int)
        c1, c2 = p1 == y_test, p2 == y_test
        b, c = int(np.sum(c1 & ~c2)), int(np.sum(~c1 & c2))
        p = binomtest(min(b,c), b+c, 0.5).pvalue if b+c else 1.0
        mc.append({"comparison_set": spec_label, "metric": "McNemar exact (predicted classes)",
                   "model_1": name1, "model_2": name2, "value_1": b, "value_2": c, "difference": b-c,
                   "difference_lower95": np.nan, "difference_upper95": np.nan, "p_raw": p,
                   "test_family": "McNemar exact"})
    if mc:
        adj = holm_adjust([r["p_raw"] for r in mc])
        for r,a in zip(mc,adj):
            r["p_holm"] = a; r["significant_holm_0.05"] = bool(a < 0.05); rows.append(r)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Class-imbalance strategies (resampling strictly inside each training fold)
# --------------------------------------------------------------------------------------
def _resample(strategy: str, x_raw: pd.DataFrame, y: np.ndarray, spec: dict[str, Any], seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Resample a training-only frame.

    SMOTENC receives scaled numeric variables so Euclidean neighbourhoods are not
    dominated by currency-valued columns.  The scaler/encoder are fit only on the
    training frame passed to this function, then synthetic values are transformed
    back to the original feature representation before the model preprocessor runs.
    """
    from imblearn.over_sampling import SMOTENC, RandomOverSampler
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.preprocessing import OrdinalEncoder

    if strategy in ("none", "class_weight"):
        return x_raw.copy(), np.asarray(y)
    if strategy == "random_oversampling":
        xr, yr = RandomOverSampler(random_state=seed).fit_resample(x_raw, y)
        return pd.DataFrame(xr, columns=x_raw.columns), np.asarray(yr)
    if strategy == "random_undersampling":
        xr, yr = RandomUnderSampler(random_state=seed).fit_resample(x_raw, y)
        return pd.DataFrame(xr, columns=x_raw.columns), np.asarray(yr)
    if strategy != "smote_nc":
        raise ValueError(strategy)

    num, cat = list(spec["numeric"]), list(spec["categorical"])
    x = x_raw.copy()
    med = {c: float(x[c].median()) for c in num}
    nums = np.column_stack([x[c].fillna(med[c]).astype(float).to_numpy() for c in num]) if num else np.empty((len(x), 0))
    scaler = StandardScaler().fit(nums) if num else None
    nums_z = scaler.transform(nums) if num else nums
    cat_frame = x[cat].astype(str).fillna("__MISSING__") if cat else pd.DataFrame(index=x.index)
    enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    cats = enc.fit_transform(cat_frame) if cat else np.empty((len(x), 0))
    mat = np.column_stack([nums_z, cats])
    cat_idx = list(range(len(num), len(num) + len(cat)))
    sm = SMOTENC(categorical_features=cat_idx, random_state=seed, k_neighbors=5)
    mr, yr = sm.fit_resample(mat, y)
    out = pd.DataFrame(index=np.arange(len(mr)))
    if num:
        num_back = scaler.inverse_transform(mr[:, :len(num)])
        for j, c in enumerate(num): out[c] = num_back[:, j]
    for j, c in enumerate(cat):
        codes = np.rint(mr[:, len(num)+j]).astype(int)
        cats_j = np.asarray(enc.categories_[j], dtype=object)
        codes = np.clip(codes, 0, len(cats_j)-1)
        out[c] = cats_j[codes]
    return out[list(x_raw.columns)], np.asarray(yr)


def _imbalance_fit_predict(strategy: str, family: str, params: dict[str, Any], spec: dict[str, Any],
                           x_tr: pd.DataFrame, y_tr: np.ndarray, x_ev: pd.DataFrame, seed: int) -> np.ndarray:
    # For ANN, create the early-stopping validation split BEFORE resampling, so
    # duplicated/synthetic observations can never leak into the stopping set.
    if family in ANN_FAMILIES:
        idx_tr, idx_va = train_test_split(np.arange(len(y_tr)), test_size=ANN_VALIDATION_FRACTION,
                                          stratify=y_tr, random_state=seed)
        raw_fit, y_fit = x_tr.iloc[idx_tr].copy(), np.asarray(y_tr)[idx_tr]
        raw_val, y_val = x_tr.iloc[idx_va].copy(), np.asarray(y_tr)[idx_va]
        xr, yr = _resample(strategy, raw_fit, y_fit, spec, seed)
        pre = make_preprocessor(spec["numeric"], spec["categorical"], True)
        a = np.asarray(pre.fit_transform(xr), dtype=np.float64)
        v = np.asarray(pre.transform(raw_val), dtype=np.float64)
        b = np.asarray(pre.transform(x_ev), dtype=np.float64)
        model = make_model(family, params, seed, weighting=(strategy == "class_weight"))
        sw = compute_sample_weight("balanced", yr) if strategy == "class_weight" else None
        model.fit_with_validation(a, yr, v, y_val, sw)
        return model.predict_proba(b)[:, 1]

    xr, yr = _resample(strategy, x_tr, y_tr, spec, seed)
    pre = make_preprocessor(spec["numeric"], spec["categorical"], needs_scaling(family))
    a = np.asarray(pre.fit_transform(xr), dtype=np.float64)
    b = np.asarray(pre.transform(x_ev), dtype=np.float64)
    prob, _ = fit_predict(family, params, seed, a, yr, b, weighting=(strategy == "class_weight"))
    return prob


IMBALANCE_STRATEGIES = ("none", "class_weight", "random_oversampling", "smote_nc", "random_undersampling")


def imbalance_comparison(ctx: SpecContext, tuned: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Compare imbalance strategies strictly within training cross-validation.

    The strategy comparison is intentionally kept off the designated test subset so that
    sensitivity analysis cannot become an implicit strategy-selection step.
    """
    families = [("logistic", {"C": 1.0}), ("tree_entropy", tuned["tree_entropy"]),
                ("tree_gini", tuned["tree_gini"]), ("rf", tuned["rf"]),
                ("hgb", tuned["hgb"]), ("ann_relu", tuned["ann_relu"])]
    jobs = []
    for strategy in IMBALANCE_STRATEGIES:
        for family, params in families:
            for fi, (tr, va) in enumerate(ctx.splits):
                jobs.append((strategy, family, params, fi, tr, va))
    results = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(_imbalance_fit_predict)(s, f, p, ctx.spec, ctx.x_train.iloc[tr], ctx.y_train[tr],
                                        ctx.x_train.iloc[va], SEED + 900 + fi)
        for s, f, p, fi, tr, va in jobs
    )
    oof: dict[tuple[str, str], np.ndarray] = {}
    fold_ap: dict[tuple[str, str], list[float]] = {}
    for (strategy, family, _, fi, tr, va), prob in zip(jobs, results):
        oof.setdefault((strategy, family), np.zeros(len(ctx.y_train)))[va] = prob
        fold_ap.setdefault((strategy, family), []).append(average_precision_score(ctx.y_train[va], prob))

    rows = []
    for strategy in IMBALANCE_STRATEGIES:
        for family, _ in families:
            prob = oof[(strategy, family)]
            thr = f1_optimal_threshold(ctx.y_train, prob)
            mt = metrics(ctx.y_train, prob, thr)
            rows.append({
                "spec": ctx.key, "strategy": strategy, "family": family, "model": FAMILY_LABEL[family],
                "analysis_role": "training-CV sensitivity only; test subset not used for strategy comparison",
                "cv_average_precision_mean": float(np.mean(fold_ap[(strategy, family)])),
                "cv_average_precision_sd": float(np.std(fold_ap[(strategy, family)], ddof=1)),
                "pooled_oof_average_precision": mt["average_precision_margin"],
                "pooled_oof_pr_auc": mt["pr_auc_margin"],
                "threshold_from_oof": thr, "oof_f1": mt["f1_margin"],
                "oof_recall": mt["recall_margin"], "oof_precision": mt["precision_margin"],
                "oof_balanced_accuracy": mt["balanced_accuracy"], "oof_fp": mt["fp"], "oof_fn": mt["fn"],
            })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Repeated stratified splits (60/40, 70/30, 80/20)
# --------------------------------------------------------------------------------------
def _one_repeated_split(df: pd.DataFrame, spec_key: str, tuned: dict[str, dict[str, Any]], test_size: float,
                        repeat: int, ann_seeds: int) -> list[dict[str, Any]]:
    os.environ["OMP_NUM_THREADS"] = "1"
    spec = FEATURE_SPECS[spec_key]
    y_all = (df["Status"] == POSITIVE).astype(int).to_numpy()
    seed = 5000 + 97 * repeat + int(test_size * 100)
    tr, te = train_test_split(np.arange(len(df)), test_size=test_size, stratify=y_all, random_state=seed)
    train_df, test_df = df.iloc[tr].copy(), df.iloc[te].copy()
    add_recency(train_df, [test_df])
    cols = spec["numeric"] + spec["categorical"]
    y_tr, y_te = y_all[tr], y_all[te]
    splits = make_cv(y_tr, seed)
    rows = []
    for scale in (False, True):
        folds = prepare_folds(train_df[cols], y_tr, spec, scale, splits)
        pre = make_preprocessor(spec["numeric"], spec["categorical"], scale)
        xtr = np.asarray(pre.fit_transform(train_df[cols]), dtype=np.float64)
        xte = np.asarray(pre.transform(test_df[cols]), dtype=np.float64)
        fams = [("logistic", {"C": 1.0})] + [(f, p) for f, p in tuned.items() if needs_scaling(f)] if scale else \
               [(f, p) for f, p in tuned.items() if not needs_scaling(f)]
        for family, params in fams:
            n_seed = ann_seeds if family in ANN_FAMILIES else 1
            oof = np.zeros(len(y_tr))
            for fi, fold in enumerate(folds):
                if family in ANN_FAMILIES:
                    ps = [ann_fit_predict_raw(family, params, seed + 13 * s + fi,
                                              fold.x_train_raw, fold.y_train, fold.x_valid_raw,
                                              fold.spec)[0] for s in range(n_seed)]
                else:
                    ps = [fit_predict(family, params, seed + 13 * s + fi, fold.x_train, fold.y_train, fold.x_valid)[0] for s in range(n_seed)]
                oof[fold.valid_idx] = np.mean(ps, axis=0)
            thr = f1_optimal_threshold(y_tr, oof)
            if family in ANN_FAMILIES:
                mets = [metrics(y_te, ann_fit_predict_raw(family, params, seed + 31 * s,
                                                          train_df[cols], y_tr, test_df[cols], spec)[0], thr)
                        for s in range(n_seed)]
            else:
                mets = [metrics(y_te, fit_predict(family, params, seed + 31 * s, xtr, y_tr, xte)[0], thr) for s in range(n_seed)]
            mm = pd.DataFrame(mets).mean(numeric_only=True)
            rows.append({"spec": spec_key, "test_size": test_size, "repeat": repeat + 1, "split_seed": seed,
                         "analysis_role": "post-selection fixed-configuration split sensitivity; not a nested external-validation estimate",
                         "configuration_source": "hyperparameters fixed from the primary training split; threshold re-estimated from OOF data inside each repeated training split",
                         "family": family, "model": FAMILY_LABEL[family] + (" GA-tuned (fixed configuration)" if family != "logistic" else " baseline"),
                         "n_test_margin": int(y_te.sum()), "threshold": thr,
                         **{c: float(mm[c]) for c in (*METRIC_COLUMNS, "tp", "fp", "fn")}})
    return rows


def repeated_splits(df: pd.DataFrame, spec_key: str, tuned: dict[str, dict[str, Any]], profile: Profile) -> pd.DataFrame:
    jobs = [(ts, r) for ts in profile.repeated_split_sizes for r in range(profile.repeated_split_repeats)]
    out = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(_one_repeated_split)(df, spec_key, tuned, ts, r, profile.repeated_split_ann_seeds) for ts, r in jobs
    )
    return pd.DataFrame([row for rows in out for row in rows])


# --------------------------------------------------------------------------------------
# Feature-set ablation (fixed baseline configurations, no re-tuning)
# --------------------------------------------------------------------------------------
ABLATION_SETS = {
    "A: with collateral and debt": (["Age", "GuaranteeValue", "DebtBalance", "DaysSinceLastRecordedTransaction"], ["Gender", "Education", "BranchID"]),
    "A minus GuaranteeValue": (["Age", "DebtBalance", "DaysSinceLastRecordedTransaction"], ["Gender", "Education", "BranchID"]),
    "A minus DebtBalance": (["Age", "GuaranteeValue", "DaysSinceLastRecordedTransaction"], ["Gender", "Education", "BranchID"]),
    "B: without collateral and debt": (["Age", "DaysSinceLastRecordedTransaction"], ["Gender", "Education", "BranchID"]),
    "C: customer profile only": (["Age"], ["Gender", "Education", "BranchID"]),
    "Recency only": (["DaysSinceLastRecordedTransaction"], []),
    "Coverage ratio only (GuaranteeValue / |DebtBalance|)": (["CoverageRatio"], []),
}


def _ablation_job(name: str, family: str, numeric: list[str], categorical: list[str], x_tr: pd.DataFrame,
                  y_tr: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> tuple[list[float], np.ndarray]:
    spec = {"numeric": numeric, "categorical": categorical}
    params = {"C": 1.0} if family == "logistic" else BASELINES[space_key(family)]
    scale = needs_scaling(family)
    fold_ap, oof = [], np.zeros(len(y_tr))
    for fold in prepare_folds(x_tr[numeric + categorical], y_tr, spec, scale, splits):
        p, _ = fit_predict(family, params, SEED, fold.x_train, fold.y_train, fold.x_valid)
        oof[fold.valid_idx] = p
        fold_ap.append(average_precision_score(fold.y_valid, p))
    return fold_ap, oof


def feature_ablation(train_df: pd.DataFrame, y_tr: np.ndarray,
                     splits: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Pre-specified feature-set sensitivity using training CV only.

    This analysis is diagnostic. It cannot be used to choose a feature set from test
    performance; Specification B is justified independently by the training-only
    label-definition audit.
    """
    families = ["logistic", "tree_entropy", "rf", "hgb"]
    jobs = [(n, f) for n in ABLATION_SETS for f in families]
    out = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(_ablation_job)(n, f, *ABLATION_SETS[n], train_df, y_tr, splits) for n, f in jobs
    )
    rows = []
    for (name, family), (fold_ap, oof) in zip(jobs, out):
        thr = f1_optimal_threshold(y_tr, oof)
        mt = metrics(y_tr, oof, thr)
        rows.append({
            "feature_set": name, "family": family, "model": FAMILY_LABEL[family] + " (baseline configuration)",
            "analysis_role": "training-CV feature-set sensitivity; test subset not used",
            "cv_average_precision_mean": float(np.mean(fold_ap)),
            "cv_average_precision_sd": float(np.std(fold_ap, ddof=1)),
            "pooled_oof_average_precision": mt["average_precision_margin"],
            "pooled_oof_pr_auc": mt["pr_auc_margin"],
            "oof_f1": mt["f1_margin"], "oof_recall": mt["recall_margin"],
            "oof_precision": mt["precision_margin"], "threshold_from_oof": thr,
            "prevalence_train": float(y_tr.mean()),
        })
    return pd.DataFrame(rows)


def coverage_rule_benchmark(train_df: pd.DataFrame, test_df: pd.DataFrame, y_tr: np.ndarray, y_te: np.ndarray) -> pd.DataFrame:
    """Evaluate the supplied candidate rule for within-sample consistency.

    The relationship is first audited in the training partition. The identical rule is
    also checked in the designated test subset for internal consistency. The test
    subset was not fully independent of decisions across the research lifecycle.
    """
    rows = []
    for name, role, frame, y in (
        ("training set", "diagnostic audit of specified comparison", train_df, y_tr),
        ("test set", "internal consistency check; not fully independent of research development", test_df, y_te),
    ):
        pred = ((frame["GuaranteeValue"] + frame["DebtBalance"]) < 0).astype(int).to_numpy()
        tn, fp, fn, tp = confusion_counts(y, pred)
        mm = metrics_from_counts(tn, fp, fn, tp)
        rows.append({"rule": "Margin if GuaranteeValue < |DebtBalance| (no learning)", "partition": name,
                     "analysis_role": role, "tn": tn, "fp": fp, "fn": fn, "tp": tp, **mm})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Learning curves (sample adequacy)
# --------------------------------------------------------------------------------------
def _lc_job(ctx_spec: dict[str, Any], family: str, params: dict[str, Any], x: pd.DataFrame, y: np.ndarray,
            tr: np.ndarray, va: np.ndarray, fraction: float, fold: int, ann_seeds: int) -> dict[str, Any]:
    if fraction < 0.999:
        sub, _ = train_test_split(np.arange(len(tr)), train_size=fraction, stratify=y[tr], random_state=SEED + fold * 31 + int(fraction * 100))
        sub = tr[np.sort(sub)]
    else:
        sub = tr
    n_seed = ann_seeds if family in ANN_FAMILIES else 1
    tr_ap, va_ap = [], []
    if family in ANN_FAMILIES:
        for s in range(n_seed):
            seed_i = SEED + fold + 17 * s
            p_va, _, model, pre = ann_fit_predict_raw(
                family, params, seed_i, x.iloc[sub], y[sub], x.iloc[va], ctx_spec
            )
            a_all = np.asarray(pre.transform(x.iloc[sub]), dtype=np.float64)
            tr_ap.append(average_precision_score(y[sub], model.predict_proba(a_all)[:, 1]))
            va_ap.append(average_precision_score(y[va], p_va))
    else:
        pre = make_preprocessor(ctx_spec["numeric"], ctx_spec["categorical"], needs_scaling(family))
        a = np.asarray(pre.fit_transform(x.iloc[sub]), dtype=np.float64)
        b = np.asarray(pre.transform(x.iloc[va]), dtype=np.float64)
        for s in range(n_seed):
            model = make_model(family, params, SEED + fold + 17 * s)
            model.fit(a, y[sub])
            tr_ap.append(average_precision_score(y[sub], model.predict_proba(a)[:, 1]))
            va_ap.append(average_precision_score(y[va], model.predict_proba(b)[:, 1]))
    return {"family": family, "fold": fold + 1, "fraction": fraction, "n_training": len(sub),
            "n_training_margin": int(y[sub].sum()), "training_average_precision": float(np.mean(tr_ap)),
            "validation_average_precision": float(np.mean(va_ap))}


def learning_curves(ctx: SpecContext, tuned: dict[str, dict[str, Any]], profile: Profile) -> pd.DataFrame:
    fams = [("logistic", {"C": 1.0}), ("tree_entropy", tuned["tree_entropy"]), ("rf", tuned["rf"]),
            ("hgb", tuned["hgb"]), ("ann_relu", tuned["ann_relu"])]
    jobs = [(f, p, tr, va, fr, fi) for f, p in fams for fi, (tr, va) in enumerate(ctx.splits) for fr in profile.learning_fractions]
    out = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(_lc_job)(ctx.spec, f, p, ctx.x_train, ctx.y_train, tr, va, fr, fi, 3) for f, p, tr, va, fr, fi in jobs
    )
    frame = pd.DataFrame(out)
    frame.insert(0, "spec", ctx.key)
    return frame


# --------------------------------------------------------------------------------------
# Importance: raw and grouped permutation (test), drop-column refit (CV)
# --------------------------------------------------------------------------------------
def permutation_importance_raw(ctx: SpecContext, m: dict[str, Any], repeats: int, groups: dict[str, list[str]]) -> pd.DataFrame:
    family = m["family"]
    pre = ctx.pre_scaled if needs_scaling(family) else ctx.pre_raw
    model = m["fitted"][0]
    base = average_precision_score(ctx.y_test, model.predict_proba(pre.transform(ctx.x_test))[:, 1])
    rng = np.random.default_rng(SEED + 1200)
    items = {f: [f] for f in ctx.spec["numeric"] + ctx.spec["categorical"]}
    items.update(groups)
    rows = []
    for name, cols in items.items():
        drops = []
        for _ in range(repeats):
            permuted = ctx.x_test.copy()
            perm = rng.permutation(len(permuted))
            for c in cols:
                permuted[c] = permuted[c].to_numpy()[perm]
            prob = model.predict_proba(pre.transform(permuted))[:, 1]
            drops.append(base - average_precision_score(ctx.y_test, prob))
        rows.append({"spec": ctx.key, "model_key": m["key"], "feature": name, "grouped": len(cols) > 1,
                     "importance_mean_average_precision_drop": float(np.mean(drops)), "importance_sd": float(np.std(drops, ddof=1)) if repeats > 1 else 0.0,
                     "baseline_test_average_precision": float(base)})
    return pd.DataFrame(rows).sort_values("importance_mean_average_precision_drop", ascending=False)


def _drop_column_job(spec: dict[str, Any], family: str, params: dict[str, Any], drop: list[str], x: pd.DataFrame,
                     y: np.ndarray, splits: list[tuple[np.ndarray, np.ndarray]]) -> list[float]:
    numeric = [c for c in spec["numeric"] if c not in drop]
    categorical = [c for c in spec["categorical"] if c not in drop]
    sub = {"numeric": numeric, "categorical": categorical}
    aps = []
    for fold in prepare_folds(x[numeric + categorical], y, sub, needs_scaling(family), splits):
        p, _ = fit_predict(family, params, SEED + 444, fold.x_train, fold.y_train, fold.x_valid)
        aps.append(average_precision_score(fold.y_valid, p))
    return aps


def drop_column_importance(ctx: SpecContext, tuned: dict[str, dict[str, Any]], groups: dict[str, list[str]]) -> pd.DataFrame:
    fams = ["tree_gini", "tree_entropy", "rf", "hgb"]
    items = {"(none)": []} | {f: [f] for f in ctx.spec["numeric"] + ctx.spec["categorical"]} | groups
    jobs = [(f, n, cols) for f in fams for n, cols in items.items()]
    out = Parallel(n_jobs=N_JOBS, backend="loky")(
        delayed(_drop_column_job)(ctx.spec, f, tuned[f], cols, ctx.x_train, ctx.y_train, ctx.splits) for f, n, cols in jobs
    )
    full = {f: np.mean(aps) for (f, n, _), aps in zip(jobs, out) if n == "(none)"}
    rows = []
    for (f, n, cols), aps in zip(jobs, out):
        if n == "(none)":
            continue
        rows.append({"spec": ctx.key, "family": f, "model": FAMILY_LABEL[f] + " GA-tuned", "dropped": n,
                     "grouped": len(cols) > 1, "cv_average_precision_full": float(full[f]), "cv_average_precision_without": float(np.mean(aps)),
                     "drop_in_cv_average_precision": float(full[f] - np.mean(aps)), "sd_over_folds_without": float(np.std(aps, ddof=1))})
    return pd.DataFrame(rows).sort_values(["family", "drop_in_cv_average_precision"], ascending=[True, False])


# --------------------------------------------------------------------------------------
# Interpretable rules
# --------------------------------------------------------------------------------------
def format_number(value: float) -> str:
    a = abs(value)
    if a >= 1e9:
        return f"{value / 1e9:.2f} billion IRR"
    if a >= 1e6:
        return f"{value / 1e6:.1f} million IRR"
    return f"{value:,.0f} IRR"


def readable_condition(feature: str, operator: str, threshold: float, categorical: list[str]) -> str:
    raw = feature.split("__", 1)[1]
    if feature.startswith("num__"):
        if raw in {"GuaranteeValue", "DebtBalance"}:
            value = format_number(threshold)
        elif raw == "DaysSinceLastRecordedTransaction":
            value = f"{threshold:.1f} days"
        else:
            value = f"{threshold:.1f}"
        return f"{raw} {operator} {value}"
    matched = next((f for f in categorical if raw.startswith(f + "_")), raw)
    category = raw[len(matched) + 1:]
    return f"{matched} = {category}" if operator == ">" else f"{matched} != {category}"


def simplify_conditions(conditions: list[tuple[str, str, float]], categorical: list[str]) -> str:
    """Merge the path conditions of one leaf: numeric bounds become one interval per variable,
    and an '= category' condition makes '!= other category' conditions on the same variable redundant."""
    lower: dict[str, float] = {}
    upper: dict[str, float] = {}
    equals: dict[str, str] = {}
    not_equals: dict[str, list[str]] = {}
    order: list[str] = []
    for feature, op, thr in conditions:
        raw = feature.split("__", 1)[1]
        if feature.startswith("num__"):
            name = raw
            if op == "<=":
                upper[name] = min(upper.get(name, np.inf), thr)
            else:
                lower[name] = max(lower.get(name, -np.inf), thr)
        else:
            name = next((f for f in categorical if raw.startswith(f + "_")), raw)
            category = raw[len(name) + 1:]
            if op == ">":
                equals[name] = category
            else:
                not_equals.setdefault(name, []).append(category)
        if name not in order:
            order.append(name)

    def fmt(name: str, value: float) -> str:
        if name in {"GuaranteeValue", "DebtBalance"}:
            return format_number(value)
        if name == "DaysSinceLastRecordedTransaction":
            return f"{value:.1f} days"
        return f"{value:.1f}"

    parts = []
    for name in order:
        if name in lower or name in upper:
            lo, hi = lower.get(name), upper.get(name)
            if lo is not None and hi is not None:
                parts.append(f"{fmt(name, lo)} < {name} <= {fmt(name, hi)}")
            elif lo is not None:
                parts.append(f"{name} > {fmt(name, lo)}")
            else:
                parts.append(f"{name} <= {fmt(name, hi)}")
        elif name in equals:
            parts.append(f"{name} = {equals[name]}")
        else:
            parts.append(f"{name} not in {{{', '.join(sorted(not_equals[name]))}}}")
    return " AND ".join(parts)


def extract_margin_rules(ctx: SpecContext, m: dict[str, Any], max_rules: int = 8) -> pd.DataFrame:
    """Extract Margin-predicting leaves using the model's final training-derived threshold.

    Rule selection is based ONLY on training quantities. Test support/performance is
    appended afterwards for validation and never determines manuscript eligibility.
    """
    model: DecisionTreeClassifier = m["fitted"][0]
    threshold = float(m["thresholds"][0])
    names = ctx.pre_raw.get_feature_names_out(); tree = model.tree_
    leaves_train = model.apply(ctx.xtr_raw); leaves_test = model.apply(ctx.xte_raw)
    rules = []
    def visit(node: int, conds: list[tuple[str,str,float]]) -> None:
        if tree.feature[node] == _tree.TREE_UNDEFINED:
            weighted = tree.value[node][0].astype(float)
            leaf_prob = float(weighted[1] / weighted.sum()) if weighted.sum() else 0.0
            final_label = "Margin" if leaf_prob >= threshold else "Credit"
            if final_label != "Margin": return
            tr_mask, te_mask = leaves_train == node, leaves_test == node
            n_tr, n_te = int(tr_mask.sum()), int(te_mask.sum())
            m_tr, m_te = int(ctx.y_train[tr_mask].sum()), int(ctx.y_test[te_mask].sum())
            rules.append({
                "spec": ctx.key, "model_key": m["key"], "tree_leaf_id": int(node),
                "rule": simplify_conditions(conds, ctx.spec["categorical"]),
                "rule_path_unsimplified": " AND ".join(readable_condition(f,o,t,ctx.spec["categorical"]) for f,o,t in conds),
                "leaf_margin_probability_weighted": leaf_prob, "decision_threshold": threshold,
                "final_leaf_label": final_label,
                "train_support": n_tr, "train_margin": m_tr, "train_credit": n_tr-m_tr,
                "train_margin_rate": m_tr/n_tr if n_tr else np.nan,
                "test_support": n_te, "test_true_margin": m_te, "test_false_positive": n_te-m_te,
                "test_margin_rate": m_te/n_te if n_te else np.nan,
                "flag_no_margin_in_test": bool(n_te>0 and m_te==0), "flag_no_test_support": bool(n_te==0),
            }); return
        feat,thr = names[tree.feature[node]], float(tree.threshold[node])
        visit(tree.children_left[node], conds+[(feat,"<=",thr)]); visit(tree.children_right[node], conds+[(feat,">",thr)])
    visit(0,[])
    frame = pd.DataFrame(rules)
    if frame.empty: return frame
    # Pre-specified training-only display ranking; test outcomes do not filter rules.
    frame["eligible_for_manuscript"] = frame["train_support"].gt(0)
    frame = frame.sort_values(["train_margin","train_support","train_margin_rate"], ascending=False)
    frame["selected_for_manuscript"] = False
    frame.loc[frame.index[:max_rules], "selected_for_manuscript"] = True
    return frame.reset_index(drop=True)


# --------------------------------------------------------------------------------------
# Consistency checks
# --------------------------------------------------------------------------------------
def verify_internal_consistency(results: dict[str, dict[str, Any]], counts: dict[str, Any]) -> list[str]:
    problems, checks = [], 0
    for spec_key, res in results.items():
        for key, m in res["models"].items():
            for ri, r in enumerate(m["runs"]):
                y = res["y_test"]
                t = float(m["thresholds"][ri])
                mm = metrics(y, r, t)
                pred = (r >= t).astype(int)
                tn, fp, fn, tp = skm.confusion_matrix(y, pred, labels=[0, 1]).ravel()
                independent = {
                    "accuracy": skm.accuracy_score(y, pred),
                    "balanced_accuracy": skm.balanced_accuracy_score(y, pred),
                    "precision_margin": skm.precision_score(y, pred, zero_division=0),
                    "recall_margin": skm.recall_score(y, pred, zero_division=0),
                    "f1_margin": skm.f1_score(y, pred, zero_division=0),
                    "specificity_credit": skm.recall_score(y, pred, pos_label=0, zero_division=0),
                    "average_precision_margin": skm.average_precision_score(y, r),
                    "pr_auc_margin": trapezoidal_pr_auc(y, r),
                    "tn": tn, "fp": fp, "fn": fn, "tp": tp,
                }
                for metric, value in independent.items():
                    checks += 1
                    if not np.isclose(float(value), float(mm[metric]), atol=1e-12):
                        problems.append(f"{spec_key}/{key}: {metric} = {mm[metric]} but scikit-learn gives {value}")
                checks += 1
                if mm["tn"] + mm["fp"] + mm["fn"] + mm["tp"] != counts["test_total"]:
                    problems.append(f"{spec_key}/{key}: confusion matrix does not sum to the test size")
            perf = res["performance"].set_index("model_key").loc[key]
            recomputed = pd.DataFrame([metrics(res["y_test"], r, float(t)) for r, t in zip(m["runs"], m["thresholds"])]).mean(numeric_only=True)
            for metric in METRIC_COLUMNS:
                checks += 1
                if not np.isclose(perf[metric], recomputed[metric], atol=1e-12):
                    problems.append(f"{spec_key}/{key}: reported {metric} differs from recomputation")
    checks += 1
    if counts["train_credit"] + counts["train_margin"] + counts["test_credit"] + counts["test_margin"] != counts["n_rows"]:
        problems.append("Partition counts do not add up to the number of rows")
    counts["n_consistency_checks"] = checks
    return problems


# --------------------------------------------------------------------------------------
# Figures (print style; categorical palette validated for colour-vision deficiency;
# every series also carries a marker / line style so identity never relies on colour)
# --------------------------------------------------------------------------------------
def style_axes(ax: plt.Axes) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_2)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=8.5)
    ax.grid(color=GRID, linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def setup_matplotlib() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "legend.fontsize": 8, "legend.frameon": False, "savefig.dpi": 300, "figure.dpi": 110,
        "axes.edgecolor": INK_2, "lines.linewidth": 2.0,
    })


def savefig(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_crispdm(path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 3.0))
    ax.axis("off")
    labels = ["Business\nunderstanding", "Data understanding &\nlabel-definition audit", "Data preparation\n(train-only)",
              "Modelling: GA tuning\nwith train-only CV", "Held-out test evaluation\n(no tuning or selection)"]
    xs = np.linspace(0.09, 0.91, len(labels))
    for i, (x, label) in enumerate(zip(xs, labels)):
        ax.text(x, 0.6, label, ha="center", va="center", fontsize=9, color=INK,
                bbox=dict(boxstyle="round,pad=0.6", facecolor="#cde2fb" if i < 3 else "#9ec5f4", edgecolor=INK_2, linewidth=1))
        if i < len(labels) - 1:
            ax.annotate("", xy=(xs[i + 1] - 0.085, 0.6), xytext=(x + 0.085, 0.6),
                        arrowprops=dict(arrowstyle="->", color=INK_2, lw=1.4))
    ax.text(0.5, 0.08, "Adapted from CRISP-DM; deployment was outside the study scope", ha="center", fontsize=9, color=INK_2)
    savefig(fig, path)


def fig_label_definition(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    g = np.log10(1 + df["GuaranteeValue"].to_numpy())
    d = np.log10(-df["DebtBalance"].to_numpy())
    margin = (df["Status"] == POSITIVE).to_numpy()
    ax.scatter(d[~margin], g[~margin], s=6, color=PALETTE[0], alpha=0.35, linewidths=0, label=f"Credit (n = {(~margin).sum():,})", marker="o")
    ax.scatter(d[margin], g[margin], s=16, color=PALETTE[1], alpha=0.9, linewidths=0.3, edgecolors="white",
               label=f"Margin (n = {margin.sum():,})", marker="^")
    lim = (0, max(d.max(), g.max()) + 0.3)
    xx = np.linspace(0.01, lim[1], 200)
    ax.plot(xx, np.log10(1 + 10 ** xx), color=INK, linewidth=1.2, linestyle="--",
            label="Collateral = debt (coverage ratio = 1)")
    ax.set_xlim(lim)
    ax.set_ylim(-0.3, lim[1])
    ax.set_xlabel("log10 debt balance (|DebtBalance|, IRR)")
    ax.set_ylabel("log10 (1 + collateral value), IRR")
    ax.set_title("Recorded status versus collateral and debt")
    ax.text(lim[1] * 0.97, 0.15, "zero collateral", ha="right", va="bottom", fontsize=8, color=INK_2)
    style_axes(ax)
    ax.legend(loc="upper left")
    savefig(fig, path)


def fig_margin_by_recency(rates: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(rates))
    ax.bar(x, 100 * rates["margin_rate"], color=PALETTE[0], width=0.6, edgecolor="white", linewidth=2)
    for i, r in rates.iterrows():
        ax.text(i, 100 * r["margin_rate"] + 1.2, f"{100 * r['margin_rate']:.1f}%\n(n = {int(r['n']):,})", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_xticks(x, rates["band"].astype(str))
    ax.set_ylabel("Share of customers in Margin status (%)")
    ax.set_xlabel("Time since last recorded transaction (training set)")
    ax.set_ylim(0, max(100 * rates["margin_rate"].max() * 1.3, 10))
    style_axes(ax)
    ax.grid(axis="x", visible=False)
    savefig(fig, path)


def fig_correlation(pearson: pd.DataFrame, spearman: pd.DataFrame, path: Path) -> None:
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
    for ax, mat, title in ((axes[0], pearson, "Pearson"), (axes[1], spearman, "Spearman")):
        mask = np.triu(np.ones_like(mat, dtype=bool), k=1)
        data = np.ma.masked_where(mask, mat.to_numpy())
        im = ax.imshow(data, cmap=cmap, vmin=-1, vmax=1)
        for i in range(len(mat)):
            for j in range(len(mat)):
                if not mask[i, j]:
                    ax.text(j, i, f"{mat.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7.5, color=INK)
        ax.set_xticks(range(len(mat)), mat.columns, rotation=45, ha="right", fontsize=8)
        ax.set_yticks(range(len(mat)), mat.index, fontsize=8)
        ax.set_title(f"{title} correlation (training set)")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.colorbar(im, ax=axes, shrink=0.7)
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def fig_ablation(abl: pd.DataFrame, path: Path) -> None:
    sets = list(ABLATION_SETS)
    fams = ["logistic", "tree_entropy", "rf", "hgb"]
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    y = np.arange(len(sets))[::-1]
    offs = np.linspace(-0.27, 0.27, len(fams))
    for k, fam in enumerate(fams):
        sub = abl[abl["family"] == fam].set_index("feature_set").reindex(sets)
        st = FAMILY_STYLE[fam]
        ax.errorbar(sub["cv_average_precision_mean"], y + offs[k], xerr=sub["cv_average_precision_sd"],
                    fmt=MARKERS[st], color=PALETTE[st], ms=6, capsize=2, elinewidth=1.2, label=FAMILY_LABEL[fam])
    prev = abl["prevalence_train"].iloc[0]
    ax.axvline(prev, color=INK_2, linestyle=":", linewidth=1.2)
    ax.text(prev + 0.01, y[0] + 0.45, f"no-skill level = training prevalence {prev:.3f}", fontsize=8, color=INK_2, va="bottom")
    ax.set_yticks(y, sets, fontsize=8.5)
    ax.set_xlim(0, 1.03)
    ax.set_ylim(y[-1] - 0.6, y[0] + 0.8)
    ax.set_xlabel("Mean 5-fold training-CV Average Precision (AP) ± 1 SD")
    ax.set_title("Feature-set ablation with fixed baseline configurations (training CV only)")
    style_axes(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=8)
    savefig(fig, path)


def fig_pr_curves(results: dict[str, dict[str, Any]], spec_keys: list[str], path: Path) -> None:
    keys = ["logistic_baseline", "tree_gini_ga", "tree_entropy_ga", "rf_ga", "hgb_ga", "ann_logistic_ga", "ann_relu_ga"]
    fig, axes = plt.subplots(1, len(spec_keys), figsize=(6.0 * len(spec_keys), 5.0), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, sk in zip(axes, spec_keys):
        res = results[sk]
        y = res["y_test"]
        for key in keys:
            if key not in res["models"]:
                continue
            m = res["models"][key]
            aps = np.array([average_precision_score(y, r) for r in m["runs"]])
            rep = int(np.argmin(np.abs(aps - aps.mean())))
            p, r, _ = precision_recall_curve(y, m["runs"][rep])
            st = FAMILY_STYLE[m["family"]]
            label = f"{m['display']} (AP = {aps.mean():.3f})"
            ax.plot(r, p, color=PALETTE[st], linestyle=LINESTYLES[st], linewidth=1.8, label=label)
        ax.axhline(y.mean(), color=INK_2, linestyle=":", linewidth=1)
        ax.text(0.5, y.mean() - 0.012, f"prevalence {y.mean():.3f}", ha="center", va="top", fontsize=8, color=INK_2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall for Margin")
        ax.set_title(FEATURE_SPECS[sk]["label"])
        style_axes(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=7.5)
    axes[0].set_ylabel("Precision for Margin")
    savefig(fig, path)


def fig_threshold_sensitivity(sweep: pd.DataFrame, models: dict[str, Any], key: str, spec_label: str, path: Path) -> None:
    sub = sweep[sweep["model_key"] == key]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for i, (col, label) in enumerate((("oof_precision", "Precision"), ("oof_recall", "Recall"), ("oof_f1", "F1"))):
        ax.plot(sub["threshold"], sub[col], color=PALETTE[i], linestyle=LINESTYLES[i], label=label)
    thr = models[key]["threshold"]
    ax.axvline(0.5, color=INK_2, linestyle=":", linewidth=1.1)
    ax.axvline(thr, color=INK, linestyle="--", linewidth=1.1)
    ax.text(0.5 - 0.01, 1.04, "fixed 0.5", ha="right", fontsize=8, color=INK_2)
    right = thr <= 0.8
    ax.text(thr + 0.012 if right else thr - 0.012, 1.04, f"selected on\ntraining OOF\n= {thr:.3f}",
            ha="left" if right else "right", va="center", fontsize=8, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.12)
    ax.set_xlabel("Decision threshold for Margin")
    ax.set_ylabel("OOF training value")
    ax.set_title(f"Threshold sensitivity on OOF training predictions: {models[key]['display']} ({spec_label})", fontsize=9.5)
    style_axes(ax)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.5))
    savefig(fig, path)


def fig_cost(policies: pd.DataFrame, key: str, spec_label: str, path: Path) -> None:
    sub = policies[policies["model_key"] == key]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    show = [("Fixed 0.5", 0), ("F1-optimal on each run's OOF training predictions", 1)]
    for name, st in show:
        row = sub[sub["policy"] == name].iloc[0]
        vals = [row[f"cost_relative_to_no_screening_r{r}"] for r in COST_RATIOS]
        ax.plot(COST_RATIOS, vals, color=PALETTE[st], linestyle=LINESTYLES[st], marker=MARKERS[st], label=name)
    cost_vals = []
    for r in COST_RATIOS:
        row = sub[sub["policy"] == f"Cost-optimal on each run's OOF training predictions (FN:FP = {r}:1)"].iloc[0]
        cost_vals.append(row[f"cost_relative_to_no_screening_r{r}"])
    ax.plot(COST_RATIOS, cost_vals, color=PALETTE[2], linestyle=LINESTYLES[2], marker=MARKERS[2],
            label="Cost-optimal threshold for each ratio (chosen on training OOF)")
    ax.axhline(1.0, color=INK_2, linestyle=":", linewidth=1)
    ax.text(COST_RATIOS[-1], 1.02, "no screening", ha="right", fontsize=8, color=INK_2)
    ax.set_xscale("log")
    ax.set_xticks(COST_RATIOS, [str(r) for r in COST_RATIOS])
    ax.set_xlabel("Cost of a missed Margin relative to a false alarm (FN:FP)")
    ax.set_ylabel("Expected test-set cost relative to no screening")
    ax.set_title(f"Expected misclassification cost: {sub['model'].iloc[0]} ({spec_label})", fontsize=9.5)
    style_axes(ax)
    ax.legend(loc="upper right", fontsize=7.5)
    savefig(fig, path)


def fig_learning_curves(lc: pd.DataFrame, spec_label: str, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, col, title in ((axes[0], "validation_average_precision", "Cross-validation"), (axes[1], "training_average_precision", "Training (resubstitution)")):
        for fam, g in lc.groupby("family", sort=False):
            # folds differ by one or two observations at the same fraction; group by fraction
            agg = g.groupby("fraction").agg(n_training=("n_training", "mean"), mean=(col, "mean"), std=(col, "std")).reset_index()
            st = FAMILY_STYLE[fam]
            ax.plot(agg["n_training"], agg["mean"], color=PALETTE[st], linestyle=LINESTYLES[st], marker=MARKERS[st], ms=5, label=FAMILY_LABEL[fam])
            ax.fill_between(agg["n_training"], agg["mean"] - agg["std"], agg["mean"] + agg["std"], color=PALETTE[st], alpha=0.12, linewidth=0)
        ax.set_title(f"{title} Average Precision (AP)")
        ax.set_xlabel("Training observations")
        ax.set_ylim(0, 1.02)
        style_axes(ax)
    axes[0].set_ylabel(f"Average Precision (AP) for Margin ({spec_label})")
    axes[0].legend(loc="upper left", fontsize=7.5)
    savefig(fig, path)


def fig_importance(drop: pd.DataFrame, spec_label: str, path: Path) -> None:
    fams = ["tree_gini", "tree_entropy", "rf", "hgb"]
    feats = drop.groupby("dropped")["drop_in_cv_average_precision"].mean().sort_values().index.tolist()
    fig, ax = plt.subplots(figsize=(8.0, 0.55 * len(feats) + 1.6))
    y = np.arange(len(feats))
    h = 0.8 / len(fams)
    for k, fam in enumerate(fams):
        sub = drop[drop["family"] == fam].set_index("dropped").reindex(feats)
        st = FAMILY_STYLE[fam]
        ax.barh(y - 0.4 + h * (k + 0.5), sub["drop_in_cv_average_precision"], height=h * 0.9, color=PALETTE[st],
                label=FAMILY_LABEL[fam], edgecolor="white", linewidth=0.5,
                hatch=["", "///", "...", "xx"][k])
    ax.axvline(0, color=INK_2, linewidth=0.8)
    ax.set_yticks(y, feats, fontsize=8.5)
    ax.set_xlabel("Decrease in cross-validated Average Precision (AP) when the variable is removed and the model refitted")
    ax.set_title(f"Drop-column importance ({spec_label})")
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=7.5)
    savefig(fig, path)


def fig_ga(histories: dict[str, dict[str, pd.DataFrame]], search: pd.DataFrame, path: Path) -> None:
    spec_keys = list(histories)
    fig, axes = plt.subplots(len(spec_keys), 2, figsize=(11.5, 4.0 * len(spec_keys)), squeeze=False)
    for row, sk in enumerate(spec_keys):
        ax = axes[row, 0]
        for fam, h in histories[sk].items():
            st = FAMILY_STYLE[fam]
            ax.plot(h["generation"], h["best_average_precision"], color=PALETTE[st], linestyle=LINESTYLES[st], marker=MARKERS[st], ms=4, label=FAMILY_LABEL[fam])
        ax.set_xlabel("Generation")
        ax.set_ylabel("Best mean 5-fold CV Average Precision (AP)")
        ax.set_title(f"GA convergence ({FEATURE_SPECS[sk]['label']})")
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        style_axes(ax)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax = axes[row, 1]
        sub = search[search["spec"] == sk]
        fams = [f for f in TUNED_FAMILIES if f in sub["family"].unique()]
        strategies = ["Genetic algorithm", "Random search", "Exhaustive grid"]
        for j, strat in enumerate(strategies):
            for i, fam in enumerate(fams):
                vals = sub[(sub["family"] == fam) & (sub["strategy"] == strat)]["best_cv_average_precision"]
                if vals.empty:
                    continue
                xs = np.full(len(vals), i + (j - 1) * 0.22)
                ax.scatter(xs, vals, color=PALETTE[j], marker=MARKERS[j], s=26, alpha=0.85,
                           label=strat if i == 0 or (strat == "Exhaustive grid" and i == 0) else None, zorder=3)
        handles, labels = ax.get_legend_handles_labels()
        uniq = dict(zip(labels, handles))
        ax.legend(uniq.values(), uniq.keys(), fontsize=7.5)
        short = {"tree_gini": "DT Gini", "tree_entropy": "DT Entropy", "rf": "RF", "hgb": "HGB",
                 "ann_logistic": "ANN Sigmoid", "ann_relu": "ANN ReLU"}
        ax.set_xticks(range(len(fams)), [short[f] for f in fams], fontsize=8)
        ax.set_ylabel("Best mean 5-fold CV Average Precision (AP) found")
        ax.set_title("GA vs matched-budget random search; exhaustive grid is a tree-only reference")
        style_axes(ax)
    savefig(fig, path)


def fig_ann_history(results: dict[str, dict[str, Any]], spec_key: str, path: Path) -> None:
    res = results[spec_key]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, fam in zip(axes, ANN_FAMILIES):
        m = res["models"].get(f"{fam}_ga")
        if m is None:
            continue
        h = m["fitted"][0].history_
        ax.plot(h["epoch"], h["training_average_precision"], color=PALETTE[0], linestyle="-", label="Training Average Precision (AP)")
        ax.plot(h["epoch"], h["validation_average_precision"], color=PALETTE[1], linestyle="--", label="Internal validation Average Precision (AP)")
        be = m["fitted"][0].best_epoch_
        ax.axvline(be, color=INK, linestyle=":", linewidth=1.1)
        ax.text(0.98, 0.25, f"dotted line: restored epoch {be}", transform=ax.transAxes, fontsize=8, color=INK,
                ha="right", va="center")
        ax.set_title(f"{m['display']} ({FEATURE_SPECS[spec_key]['label']})", fontsize=9.5)
        ax.set_xlabel("Epoch")
        ax.set_ylim(0, 1.02)
        style_axes(ax)
    axes[0].set_ylabel("Average Precision (AP) for Margin")
    axes[0].legend(loc="lower right")
    savefig(fig, path)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Leakage-audited classification of recorded Credit/Margin status")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("analysis_outputs"))
    parser.add_argument("--profile", choices=sorted(PROFILES), default="full")
    parser.add_argument("--full-specs", nargs="+", default=["A_with_collateral_debt", "B_without_collateral_debt"],
                        help="Specifications that receive the complete analysis battery")
    parser.add_argument("--light-specs", nargs="+", default=["C_profile_only"],
                        help="Specifications evaluated with baseline models only")
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    out = args.output.resolve()
    figures, tables, cache_dir = out / "figures", out / "tables", out / "cache"
    for p in (figures, tables, cache_dir):
        p.mkdir(parents=True, exist_ok=True)
    setup_matplotlib()
    started = time.time()
    numbers: dict[str, Any] = {"profile": profile.name}

    log("[1] Loading data, stratified training/test subsets, and internal audits")
    df = load_data(args.data)
    data_sha256 = file_sha256(args.data)
    runtime_record = {"python": sys.version, "platform": platform.platform(),
                      "numpy": np.__version__, "pandas": pd.__version__,
                      "sklearn": sklearn.__version__, "scipy": scipy.__version__,
                      "source": file_sha256(Path(__file__))}
    runtime_tag = hashlib.sha256(json.dumps(runtime_record, sort_keys=True).encode()).hexdigest()[:12]
    cache_namespace = f"{ANALYSIS_VERSION}_{data_sha256[:12]}_{runtime_tag}_seed{SEED}_cv{CV_SPLITS}"
    numbers["analysis_version"] = ANALYSIS_VERSION
    y_all = (df["Status"] == POSITIVE).astype(int).to_numpy()
    tr_idx, te_idx = train_test_split(np.arange(len(df)), test_size=TEST_SIZE, stratify=y_all, random_state=SEED)
    train_df, test_df = df.iloc[tr_idx].copy().reset_index(drop=True), df.iloc[te_idx].copy().reset_index(drop=True)
    reference_date = add_recency(train_df, [test_df])
    for frame in (train_df, test_df):
        frame["CoverageRatio"] = frame["GuaranteeValue"] / (-frame["DebtBalance"])
    y_train = (train_df["Status"] == POSITIVE).astype(int).to_numpy()
    y_test = (test_df["Status"] == POSITIVE).astype(int).to_numpy()
    # Do not export individual identifiers, labels or split membership.
    counts = {
        "n_rows": int(len(df)), "n_columns_raw": int(len(EXPECTED_COLUMNS)),
        "missing_values_raw": int(pd.read_csv(args.data).isna().sum().sum()),
        "duplicate_rows_raw": int(pd.read_csv(args.data).duplicated().sum()),
        "unique_customer_ids": int(df["CustomerID"].nunique()),
        "duplicate_customer_ids": int(df["CustomerID"].duplicated().sum()),
        "credit": int((y_all == 0).sum()), "margin": int(y_all.sum()), "margin_percent": float(100 * y_all.mean()),
        "train_total": int(len(y_train)), "train_credit": int((y_train == 0).sum()), "train_margin": int(y_train.sum()),
        "test_total": int(len(y_test)), "test_credit": int((y_test == 0).sum()), "test_margin": int(y_test.sum()),
        "split_seed": SEED, "test_size": TEST_SIZE, "recency_reference_date": reference_date.strftime("%Y-%m-%d"),
        "recency_reference_date_jalali": RECENCY_REFERENCE_JALALI,
        "data_cutoff_interpretation": "Account snapshot 1402/09/15 and extraction 1402/12/29 orally confirmed by brokerage expert as reported by authors; first Margin onset is not recorded",
        "population_interpretation": "Customers with prior trading-credit history, observed at the source-reported 1402/09/15 snapshot",
        "age_zero_as_recorded": int((df["AgeRaw"] == 0).sum()),
        "age_under_18": int(((df["AgeRaw"] > 0) & (df["AgeRaw"] < 18)).sum()),
    }
    numbers["data"] = counts
    numbers["split_design_note"] = (
        "Primary split seed 2026 is fixed for all V5 corrections. Alternative splits are post-selection "
        "fixed-configuration sensitivity analyses and are not nested external validation."
    )

    # The same candidate is audited in each subset; no search over candidate rules is performed here.
    # Across the full research lifecycle, this subset was NOT wholly independent
    # of modelling decisions; this check is internal, not external validation.
    label_train_table, label_train_summary = label_definition_audit(train_df)
    label_test_table, label_test_summary = label_definition_audit(test_df)
    save_csv(label_train_table, tables / "label_definition_audit_training.csv")
    save_csv(label_test_table, tables / "label_definition_audit_test_confirmation.csv")
    numbers["label_definition_training"] = label_train_summary
    numbers["label_definition_test_confirmation"] = label_test_summary

    season_train_table, season_train_summary = season_coding_audit(train_df)
    season_test_table, season_test_summary = season_coding_audit(test_df)
    save_csv(season_train_table, tables / "season_coding_audit_training.csv")
    save_csv(season_test_table, tables / "season_coding_audit_test_confirmation.csv")
    numbers["season_coding_training"] = season_train_summary
    numbers["season_coding_test_confirmation"] = season_test_summary
    corr_rows, pearson, spearman = correlation_diagnostics(train_df)
    save_csv(corr_rows, tables / "correlation_diagnostics.csv")
    save_csv(pearson.reset_index(names="variable"), tables / "training_correlation_pearson.csv")
    save_csv(spearman.reset_index(names="variable"), tables / "training_correlation_spearman.csv")
    numbers["correlations"] = corr_rows.to_dict(orient="records")
    rates = margin_rate_by_recency(train_df)
    save_csv(rates, tables / "margin_rate_by_recency_training.csv")
    numbers["margin_rate_by_recency"] = rates.to_dict(orient="records")
    timing = measurement_timing_table(label_train_summary, corr_rows, season_train_summary)
    save_csv(timing, tables / "measurement_timing.csv")
    source_data_status = pd.DataFrame([
        ["Snapshot date", "Oral source confirmation", INFORMATION_CUTOFF_JALALI, SOURCE_CONFIRMATION],
        ["Extraction date", "Oral source confirmation", EXTRACTION_REFERENCE_JALALI, "Date of delivery/export, distinct from snapshot"],
        ["Population", "Source reported", "Customers with trading-credit history", "One record per customer"],
        ["Status rule", "Oral source explanation and numerical comparison", "GuaranteeValue + DebtBalance < 0", "No equality case observed; equality behavior not empirically tested"],
        ["Margin onset", "Not present", "No event history in this extract", "Not an input or estimated variable in this cross-sectional study"],
        ["Data availability", "Confidential account data", "No authorization to share study records", "Methods and synthetic examples only. No account data or row-level outputs are distributed."],
        ["Row update timestamps", "Not present", "Common snapshot reported by source", "No individual timestamps imputed"],
        ["Later financial outcomes", "Not present", "No collections or realized loss field", "Current shortfall used as an arithmetic quantity"],
    ], columns=["item","status","documented_value","analysis_consequence"])
    save_csv(source_data_status, tables / "source_data_status.csv")
    numbers["source_data_status"] = source_data_status.to_dict(orient="records")
    rule = coverage_rule_benchmark(train_df, test_df, y_train, y_test)
    save_csv(rule, tables / "coverage_rule_benchmark.csv")
    numbers["coverage_rule"] = rule.to_dict(orient="records")
    selection = pd.DataFrame([
        ["CustomerID", "Excluded", "Identifier"],
        ["ValueAtRisk", "Excluded", "Within 1 IRR of min(0, GuaranteeValue + DebtBalance) on all records; not exact in every record; reconstructed association only"],
        ["ActiveCredits", "Excluded", f"Near-proxy of DebtBalance (training Pearson {corr_rows.iloc[0]['pearson']:.4f})"],
        ["SeasonOfLastTransaction", "Replaced", "No fourth quarter recorded; replaced by DaysSinceLastRecordedTransaction from the exact date"],
        ["DateOfLastTransaction", "Transformed", f"DaysSinceLastRecordedTransaction = snapshot ({RECENCY_REFERENCE_JALALI}) - recorded transaction date; extraction date {EXTRACTION_REFERENCE_JALALI} is separate metadata"],
        ["GuaranteeValue, DebtBalance", "Specification A only", "Jointly define Margin (collateral below debt)"],
        ["Age", "All specifications", "Numeric as recorded; age=0 and under-18 records retained because the source contains an UnderLegalAge category; no age-based deletion is performed"],
        ["Gender, Education, BranchID", "All specifications", "Nominal; one-hot encoded inside each training fold"],
    ], columns=["variable", "decision", "basis"])
    save_csv(selection, tables / "feature_selection_decisions.csv")

    reviewer_evidence = pd.DataFrame([
        ["Reviewer 2", "Rationale for 70/30 split and robustness to alternative splits",
         "Primary 70/30 split (not fully independent over research lifecycle) plus fixed-configuration 80/20, 70/30, and 60/40 sensitivity analyses; learning curves assess sample-size behaviour.",
         "fixed_configuration_split_sensitivity.csv; fixed_configuration_split_sensitivity_summary.csv; learning_curves.csv"],
        ["Reviewer 2", "Reliability of ANN and GA with the available sample size",
         "Five-fold stratified training CV, 30 ANN final initialisations, GA seed-stability analysis, epoch-budget sensitivity, learning curves, and bootstrap uncertainty.",
         "ann_results_by_seed.csv; ga_seed_stability_summary.csv; ann_epoch_budget_summary.csv; learning_curves.csv; model_performance_bootstrap_95ci.csv"],
        ["Reviewer 3", "Target definition, temporal ambiguity, and leakage from collateral/debt variables",
         "Explicit candidate relationship compared with labels in training and test partitions. No external validation. Specifications A/B/C separate label-related balances and other information.",
         "label_definition_audit_training.csv; label_definition_audit_test_confirmation.csv; measurement_timing.csv; feature_selection_decisions.csv"],
        ["Reviewer 3", "Inconsistent SeasonOfLastTransaction coding",
         "Season coding is checked in both partitions; the recorded season variable is excluded and exact date is transformed to recency.",
         "season_coding_audit_training.csv; season_coding_audit_test_confirmation.csv; feature_selection_decisions.csv"],
        ["Reviewer 3", "15 epochs for tuning vs 50 for final ANN",
         "The same early-stopping rule is used in tuning and final fitting, with a maximum of 200 epochs; 25/50/100/200/400 epoch budgets are tested for sensitivity.",
         "ann_epoch_budget_sensitivity.csv; ann_epoch_budget_summary.csv; ann_training_history_*.csv"],
        ["Reviewer 3", "Fixed threshold 0.5 on a highly imbalanced target",
         "Primary thresholds are selected from OOF training predictions. Fixed 0.5 and cost-sensitive OOF thresholds are pre-specified sensitivity policies; the threshold grid is OOF-training only.",
         "threshold_policies_and_cost.csv; threshold_sweep.csv"],
        ["Reviewer 3", "Class imbalance",
         "None, class weights, random oversampling, SMOTE-NC, and random undersampling are compared inside training CV; the existing test subset is not independent of all research decisions.",
         "class_imbalance_strategies.csv"],
        ["Reviewer 3", "Only ten ANN random seeds",
         "The full profile uses 30 independent final ANN initialisations and exports every seed-specific result.",
         "ann_results_by_seed.csv"],
        ["Reviewer 3", "Uncertainty in Recall, F1, and PR-based metrics",
         "Two thousand shared stratified bootstrap resamples provide 95% CIs; paired bootstrap differences, exact McNemar tests, and Holm correction are exported.",
         "model_performance_bootstrap_95ci.csv; paired_tests.csv"],
        ["Reviewer 3", "Numerical contradictions across text/tables",
         "Every metric is recomputed from saved predictions/confusion counts; the run aborts on discrepancies. AP and trapezoidal PR-AUC are separate metrics.",
         "consistency_report.txt; model_performance.csv; confusion_matrix_counts.csv; predictions_*.npz"],
        ["Reviewer 3", "Overstating a single best model",
         "Best-by-CV selection is training-only; final model differences are accompanied by paired bootstrap CIs/p-values, exact McNemar tests, and Holm correction.",
         "cv_stage_vs_test.csv; paired_tests.csv"],
        ["Reviewer 3", "Permutation importance of collateral may reflect target definition",
         "Training-only target audit and CV drop-column refitting are primary; grouped permutation importance is supplementary.",
         "label_definition_audit_training.csv; drop_column_importance.csv; permutation_importance.csv"],
        ["Reviewer 3", "Need to justify GA for a limited tree search space",
         "Decision-tree GA is benchmarked against exhaustive grid and matched-budget random search; other families include matched-budget random search comparisons.",
         "search_strategy_comparison.csv; search_strategy_summary.csv"],
        ["Reviewer 3", "Need ensemble tree benchmarks",
         "Random Forest and Histogram Gradient Boosting are included as baseline and GA-tuned benchmark families.",
         "model_performance.csv; ga_selected_models.csv"],
        ["Reviewer 3", "Incorrect/unsupported tree rules",
         "Rules are derived from training leaves, raw class counts are reported separately, and test counts validate each rule; unsupported/credit-majority rules are flagged.",
         "interpretable_margin_rules.csv"],
    ], columns=["reviewer", "comment", "technical_response", "evidence_files"])
    # Complete evidence-map coverage: every reviewer comment receives a stable ID.
    # Non-code comments are explicitly marked as text/source-data items rather than
    # being falsely labelled as resolved by the existence of a table or figure.
    r1_titles = [
        "English abstract quality", "Data limited to 1402 / newer years", "Spelling and prose editing",
        "Strengthen introduction and recent Persian sources", "Problem-to-question path in introduction",
        "Difference from Mahjoub & Afsar", "Weak theoretical foundations / Persian sources",
        "Hypothesis-development heading without hypotheses", "Theory-behaviour-variable linkage",
        "Location of research questions", "Population/sample/data extraction ambiguity", "Figure 1 process quality",
        "Number formatting in data description", "Number formatting in train/test split",
        "Unsupported best-overall-balance claim", "Precision-recall figure quality", "Learning-curve figure quality",
        "ANN training-history figure quality", "Weak discussion/conclusion", "Generic practical recommendation",
        "Incomplete limitations", "Future research", "Reference formatting", "In-text/reference-list matching"
    ]
    r2_titles = [
        "Accounting relevance and journal scope", "Methods dominate theory", "Rationale for 70/30 split",
        "Model revision and re-testing cycle", "Sample adequacy for ANN and GA"
    ]
    r3_titles = [
        "Future-prediction claim without temporal ordering", "Timing and nature of variables",
        "Leakage not solved by removing ValueAtRisk", "Different ANN tuning/final epoch rules",
        "Unclear baseline-vs-tuned comparison", "Fixed 0.5 threshold", "No error-cost analysis",
        "Imbalance methods not compared", "Only ten ANN seeds", "Uncertainty with limited Margin sample",
        "Gini precision inconsistency", "Entropy F1 confidence interval", "Date-season coding inconsistency",
        "Margin rule vs observed/model classifications", "Full calculation/reproducibility audit",
        "Unsupported categorical superiority of Entropy", "Collateral-importance interpretation",
        "Justification of GA", "Missing random forest / gradient boosting",
        "Conflation of Margin, credit scoring and default", "Unclear gap and novelty",
        "Superiority claim versus recent literature", "Introduction/theory repetition",
        "Technical/typographic file problems", "Unreadable performance table",
        "English abstract vs ANN results", "Terminology/numbers/titles consistency"
    ]
    covered = []
    for reviewer, prefix, titles in [("Reviewer 1","R1",r1_titles),("Reviewer 2","R2",r2_titles),("Reviewer 3","R3",r3_titles)]:
        for i,title in enumerate(titles,1):
            covered.append({"reviewer":reviewer,"comment_id":f"{prefix}-{i:02d}","comment":title,
                            "response_type":"code/data/source/text as applicable",
                            "status":"mapped; final response requires corresponding manuscript/source-data action",
                            "technical_response":"See dedicated outputs and final manuscript revision; source-dependent items remain explicitly unresolved until documented.",
                            "evidence_files":"reviewer_evidence_map.csv"})
    coverage = pd.DataFrame(covered)
    # Preserve the detailed technical rows and assign them as supplemental evidence rows.
    reviewer_evidence["comment_id"] = "technical-supplement"
    reviewer_evidence["response_type"] = "technical evidence"
    reviewer_evidence["status"] = "implemented/output-generated"
    reviewer_evidence = pd.concat([coverage, reviewer_evidence], ignore_index=True, sort=False)
    save_csv(reviewer_evidence, tables / "reviewer_evidence_map.csv")

    splits = make_cv(y_train)
    boot = stratified_bootstrap_indices(y_test, profile.n_bootstrap, SEED + 900)
    results: dict[str, dict[str, Any]] = {}
    all_hist: dict[str, dict[str, pd.DataFrame]] = {}
    summaries, stabilities, searches, epochs_frames, epoch_summ = [], [], [], [], []
    perf_all, ci_all, conf_all, seeds_all, cv_all, pol_all, sweep_all, imb_all, rep_all, lc_all = ([] for _ in range(10))
    perm_all, drop_all, rules_all, pairs_all = [], [], [], []

    log("[2] Feature-set ablation with fixed baseline configurations")
    abl = feature_ablation(train_df, y_train, splits)
    save_csv(abl, tables / "feature_set_ablation.csv")
    numbers["ablation"] = abl.to_dict(orient="records")

    for spec_key in args.full_specs:
        log(f"[3] Specification {spec_key}: tuning")
        ctx = build_context(spec_key, train_df, test_df, y_train, y_test, splits)
        tun = tuning_stage(ctx, profile, cache_dir, tables, TUNED_FAMILIES, stability=True,
                           search_comparison=True, cache_namespace=cache_namespace)
        summaries.append(tun["summary"])
        save_csv(tun["summary"], tables / f"selected_{spec_key}.csv")
        (out / f"tuned_{spec_key}.json").write_text(json.dumps(tun["tuned"], indent=2), encoding="utf-8")
        stabilities.append(tun["stability"])
        searches.append(tun["search"])
        all_hist[spec_key] = tun["histories"]
        log(f"[4] Specification {spec_key}: ANN epoch-budget sensitivity")
        eb, eb_summary = epoch_budget_sensitivity(ctx, profile, tun["caches"])
        if not eb.empty:
            epochs_frames.append(eb)
            epoch_summ.append(eb_summary)
        log(f"[5] Specification {spec_key}: final models and single test evaluation")
        res = evaluate_spec(ctx, tun["tuned"], profile, boot)
        res["y_test"] = y_test
        for checkpoint in ("performance", "ci", "confusion", "cv_stage"):
            save_csv(res[checkpoint], tables / f"checkpoint_{checkpoint}_{spec_key}.csv")
        res["tuned"] = tun["tuned"]
        results[spec_key] = res
        for name, store in (("performance", perf_all), ("ci", ci_all), ("confusion", conf_all),
                            ("ann_seeds", seeds_all), ("cv_stage", cv_all)):
            store.append(res[name])
        # GA stability is assessed ONLY on training-fold CV fitness. The designated
        # test subset is not repeatedly queried for alternative GA seeds/configurations.
        stabilities[-1] = tun["stability"].copy()
        log(f"[6] Specification {spec_key}: thresholds, costs, paired tests")
        models = res["models"]
        pol = threshold_policies(ctx, models)
        pol_all.append(pol)
        best_key = max((k for k in models if k.endswith("_ga")), key=lambda k: np.mean(models[k]["oof_fold_ap"]))
        res["best_key_by_cv"] = best_key
        sweep_keys = sorted({best_key, "tree_entropy_ga", "tree_gini_ga"} & set(models))
        sw = threshold_sweep(ctx, models, sweep_keys)
        sweep_all.append(sw)
        pair_list = []
        for other in [k for k in models if k.endswith("_ga") and k != best_key] + ["logistic_baseline"]:
            pair_list.append((models[best_key]["display"], models[best_key], models[other]["display"], models[other]))
        if "tree_entropy_ga" in models and "tree_gini_ga" in models:
            pair_list.append((models["tree_entropy_ga"]["display"], models["tree_entropy_ga"],
                              models["tree_gini_ga"]["display"], models["tree_gini_ga"]))
        for fam in TUNED_FAMILIES:
            if f"{fam}_ga" in models:
                pair_list.append((models[f"{fam}_ga"]["display"], models[f"{fam}_ga"],
                                  models[f"{fam}_baseline"]["display"], models[f"{fam}_baseline"]))
        pairs_all.append(paired_tests(spec_key, pair_list, y_test))
        log(f"[7] Specification {spec_key}: class-imbalance strategies (inside folds)")
        imb_all.append(imbalance_comparison(ctx, tun["tuned"]))
        log(f"[8] Specification {spec_key}: fixed-configuration split sensitivity {profile.repeated_split_sizes} x {profile.repeated_split_repeats}")
        rep_all.append(repeated_splits(df, spec_key, tun["tuned"], profile))
        log(f"[9] Specification {spec_key}: learning curves")
        lc_all.append(learning_curves(ctx, tun["tuned"], profile))
        log(f"[10] Specification {spec_key}: importance and rules")
        groups = {"GuaranteeValue + DebtBalance (jointly)": ["GuaranteeValue", "DebtBalance"]} if "GuaranteeValue" in ctx.spec["numeric"] else {}
        for key in ("tree_gini_ga", "tree_entropy_ga", "rf_ga", "hgb_ga"):
            perm_all.append(permutation_importance_raw(ctx, models[key], profile.permutation_repeats, groups))
        drop_all.append(drop_column_importance(ctx, tun["tuned"], groups))
        for key in ("tree_gini_ga", "tree_entropy_ga"):
            rules_all.append(extract_margin_rules(ctx, models[key]))

    # Cross-specification paired comparison: how much do the label-defining balances add?
    if len(args.full_specs) >= 2:
        a, b = args.full_specs[0], args.full_specs[1]
        cross = []
        for fam in ("tree_gini", "tree_entropy", "rf", "hgb", "ann_relu"):
            ma, mb = results[a]["models"][f"{fam}_ga"], results[b]["models"][f"{fam}_ga"]
            cross.append((f"{FAMILY_LABEL[fam]} GA-tuned [{a}]", ma, f"{FAMILY_LABEL[fam]} GA-tuned [{b}]", mb))
        pairs_all.append(paired_tests("Cross-specification (A vs B)", cross, y_test))

    for spec_key in args.light_specs:
        log(f"[11] Specification {spec_key}: baseline models only")
        ctx = build_context(spec_key, train_df, test_df, y_train, y_test, splits)
        res = evaluate_spec(ctx, {}, profile, boot, include_tuned=False, ann_seeds=profile.profile_spec_ann_seeds)
        res["y_test"] = y_test
        results[spec_key] = res
        for name, store in (("performance", perf_all), ("ci", ci_all), ("confusion", conf_all),
                            ("ann_seeds", seeds_all), ("cv_stage", cv_all)):
            store.append(res[name])

    log("[12] Writing tables")
    cat = lambda xs: pd.concat([x for x in xs if x is not None and not x.empty], ignore_index=True) if any(x is not None and not x.empty for x in xs) else pd.DataFrame()
    tables_out = {
        "ga_selected_models.csv": cat(summaries), "ga_seed_stability.csv": cat(stabilities),
        "search_strategy_comparison.csv": cat(searches), "ann_epoch_budget_sensitivity.csv": cat(epochs_frames),
        "ann_epoch_budget_summary.csv": cat(epoch_summ), "model_performance.csv": cat(perf_all),
        "model_performance_bootstrap_95ci.csv": cat(ci_all), "confusion_matrix_counts.csv": cat(conf_all),
        "ann_results_by_seed.csv": cat(seeds_all), "cv_stage_vs_test.csv": cat(cv_all),
        "threshold_policies_and_cost.csv": cat(pol_all), "threshold_sweep.csv": cat(sweep_all),
        "class_imbalance_strategies.csv": cat(imb_all), "fixed_configuration_split_sensitivity.csv": cat(rep_all),
        "learning_curves.csv": cat(lc_all), "permutation_importance.csv": cat(perm_all),
        "drop_column_importance.csv": cat(drop_all), "interpretable_margin_rules.csv": cat(rules_all),
        "paired_tests.csv": cat(pairs_all),
    }
    for name, frame in tables_out.items():
        save_csv(frame, tables / name)

    # Put the non-learning collateral/debt rule beside model results as an explicit
    # benchmark.  This prevents high Specification-A performance from being
    # interpreted as independent predictive value beyond the accounting rule.
    rule_test = rule.loc[rule["partition"].eq("test set")].copy()
    benchmark_rows = []
    if not rule_test.empty:
        rr = rule_test.iloc[0]
        benchmark_rows.append({
            "spec":"Direct_rule","model_key":"coverage_rule_no_learning",
            "model":"Direct rule: Margin if GuaranteeValue < |DebtBalance|",
            "family":"deterministic rule","ga_tuned":False,"n_final_runs":1,
            "accuracy":rr["accuracy"],"balanced_accuracy":rr["balanced_accuracy"],
            "precision_margin":rr["precision_margin"],"recall_margin":rr["recall_margin"],
            "f1_margin":rr["f1_margin"],"specificity_credit":rr["specificity_credit"],
            "average_precision_margin":np.nan,"pr_auc_margin":np.nan,
            "interpretation":"Exact recorded-status benchmark using the two label-defining balances; not a learned future-risk model"
        })
    mp = tables_out["model_performance.csv"].copy()
    if not mp.empty:
        for _,r in mp.iterrows():
            benchmark_rows.append({
                "spec":r["spec"],"model_key":r["model_key"],"model":r["model"],"family":r["family"],
                "ga_tuned":r["ga_tuned"],"n_final_runs":r["n_final_runs"],
                **{c:r[c] for c in METRIC_COLUMNS},
                "interpretation":"Learned model; interpretation depends on feature specification"
            })
    direct_comparison = pd.DataFrame(benchmark_rows)
    save_csv(direct_comparison, tables / "direct_rule_and_model_comparison.csv")
    rep = tables_out["fixed_configuration_split_sensitivity.csv"]
    if not rep.empty:
        rep_summary = (rep.groupby(["spec", "test_size", "model"])[["average_precision_margin", "pr_auc_margin", "f1_margin", "recall_margin", "precision_margin", "n_test_margin"]]
                       .agg(["mean", "std", "min", "max"]).reset_index())
        rep_summary.columns = ["_".join(c).strip("_") for c in rep_summary.columns]
        save_csv(rep_summary, tables / "fixed_configuration_split_sensitivity_summary.csv")
    else:
        rep_summary = pd.DataFrame()
    stab_df = tables_out["ga_seed_stability.csv"]
    if not stab_df.empty:
        stab_summary = stab_df.groupby(["spec", "family"]).agg(
            ga_runs=("ga_run", "size"), cv_mean=("best_cv_average_precision", "mean"), cv_sd=("best_cv_average_precision", "std"),
            cv_min=("best_cv_average_precision", "min"), cv_max=("best_cv_average_precision", "max"),
        ).reset_index()
        stab_summary["analysis_role"] = "GA search-path stability on training CV only; test subset not used"
        save_csv(stab_summary, tables / "ga_seed_stability_summary.csv")
    else:
        stab_summary = pd.DataFrame()
    srch = tables_out["search_strategy_comparison.csv"]
    if not srch.empty:
        srch_summary = srch.groupby(["spec", "family", "strategy"]).agg(
            runs=("run", "size"), evaluations_mean=("evaluations", "mean"), best_mean=("best_cv_average_precision", "mean"),
            best_min=("best_cv_average_precision", "min"), best_max=("best_cv_average_precision", "max")).reset_index()
        save_csv(srch_summary, tables / "search_strategy_summary.csv")
    else:
        srch_summary = pd.DataFrame()

    log("[13] Consistency checks, saved predictions and manuscript numbers")
    for sk, res in results.items():
        arrays = {"y_test": res["y_test"], "y_train": y_train}
        for key, m in res["models"].items():
            arrays[f"{key}__runs"] = m["runs"]
            arrays[f"{key}__oof"] = m["oof"]
            arrays[f"{key}__threshold"] = np.asarray(m["thresholds"], dtype=float)
        np.savez_compressed(out / f"predictions_{sk}.npz", **arrays)
        hist = [m["fitted"][0].history_.assign(spec=sk, model_key=key) for key, m in res["models"].items()
                if m["family"] in ANN_FAMILIES and hasattr(m["fitted"][0], "history_")]
        if hist:
            save_csv(pd.concat(hist, ignore_index=True), tables / f"ann_training_history_{sk}.csv")
    problems = verify_internal_consistency(results, counts)
    ci_df = tables_out["model_performance_bootstrap_95ci.csv"]
    outside = [f"{r.spec}/{r.model_key}: {c.replace('_point_inside_ci', '')}" for _, r in ci_df.iterrows()
               for c in ci_df.columns if c.endswith("_point_inside_ci") and not r[c]]
    report = [f"Checks run: {counts['n_consistency_checks']}", f"Problems: {len(problems)}", *problems,
              f"Point estimates outside their bootstrap CI (informational, not an error): {len(outside)}", *outside]
    (out / "consistency_report.txt").write_text("\n".join(report), encoding="utf-8")
    if problems:
        raise RuntimeError("Internal consistency check failed; see consistency_report.txt")

    numbers["models"] = {}
    for sk, res in results.items():
        perf = res["performance"].set_index("model_key")
        ci = res["ci"].set_index("model_key")
        conf = res["confusion"].set_index("model_key")
        numbers["models"][sk] = {}
        for key in perf.index:
            entry = {"display": perf.loc[key, "model"], "threshold": perf.loc[key, "decision_threshold"],
                     "params": json.loads(perf.loc[key, "params"]), "n_runs": int(perf.loc[key, "n_final_runs"])}
            for metric in METRIC_COLUMNS:
                entry[metric] = {"mean": perf.loc[key, metric], "sd": perf.loc[key, f"{metric}_sd"],
                                 "ci95": [ci.loc[key, f"{metric}_lower95"], ci.loc[key, f"{metric}_upper95"]]}
            entry["confusion_mean"] = {c: conf.loc[key, f"{c}_mean"] for c in ("tn", "fp", "fn", "tp")}
            numbers["models"][sk][key] = entry
        if "best_key_by_cv" in res:
            numbers["models"][sk]["_best_by_cv"] = res["best_key_by_cv"]
    numbers["ga_selected"] = cat(summaries).to_dict(orient="records")
    numbers["ga_stability_summary"] = stab_summary.to_dict(orient="records")
    numbers["search_strategy_summary"] = srch_summary.to_dict(orient="records")
    numbers["ann_epoch_budget_summary"] = cat(epoch_summ).to_dict(orient="records")
    numbers["cv_stage_vs_test"] = tables_out["cv_stage_vs_test.csv"].to_dict(orient="records")
    numbers["class_imbalance"] = tables_out["class_imbalance_strategies.csv"].to_dict(orient="records")
    numbers["fixed_configuration_split_sensitivity_summary"] = rep_summary.to_dict(orient="records")
    numbers["paired_tests"] = tables_out["paired_tests.csv"].to_dict(orient="records")
    pol = tables_out["threshold_policies_and_cost.csv"]
    numbers["threshold_policies"] = pol.to_dict(orient="records") if not pol.empty else []
    numbers["drop_column_importance"] = tables_out["drop_column_importance.csv"].to_dict(orient="records")
    numbers["permutation_importance"] = tables_out["permutation_importance.csv"].to_dict(orient="records")
    numbers["rules"] = tables_out["interpretable_margin_rules.csv"].to_dict(orient="records")
    numbers["consistency"] = {"checks": counts["n_consistency_checks"], "problems": len(problems), "points_outside_ci": outside}
    (out / "manuscript_numbers.json").write_text(json.dumps(jsonable(numbers), ensure_ascii=False, indent=2), encoding="utf-8")

    figure_errors: list[str] = []
    def draw(fn: Callable[..., None], *a: Any, **k: Any) -> None:
        try:
            fn(*a, **k)
        except Exception as exc:  # a plotting problem must never discard computed results
            log(f"    figure {getattr(fn, '__name__', fn)} failed: {exc!r}")
            figure_errors.append(f"{getattr(fn, '__name__', fn)}: {exc!r}")

    log("[14] Figures")
    draw(fig_crispdm, figures / "fig01_crispdm_adapted.png")
    draw(fig_label_definition, train_df, figures / "fig02_label_definition_collateral_vs_debt_TRAINING.png")
    draw(fig_margin_by_recency, rates, figures / "fig03_margin_rate_by_recency.png")
    draw(fig_correlation, pearson, spearman, figures / "fig04_training_correlations.png")
    draw(fig_ablation, abl, figures / "fig05_feature_set_ablation.png")
    if args.full_specs:
        draw(fig_pr_curves, results, args.full_specs, figures / "fig06_precision_recall_curves.png")
        primary = args.full_specs[-1]
        bk = results[primary]["best_key_by_cv"]
        draw(fig_threshold_sensitivity, tables_out["threshold_sweep.csv"].query("spec == @primary"), results[primary]["models"], bk,
                                  FEATURE_SPECS[primary]["label"], figures / "fig07_threshold_sensitivity.png")
        draw(fig_cost, tables_out["threshold_policies_and_cost.csv"].query("spec == @primary"), bk, FEATURE_SPECS[primary]["label"],
                 figures / "fig08_expected_cost.png")
        for sk in args.full_specs:
            draw(fig_learning_curves, tables_out["learning_curves.csv"].query("spec == @sk"), FEATURE_SPECS[sk]["label"],
                                figures / f"fig09_learning_curves_{sk}.png")
            draw(fig_importance, tables_out["drop_column_importance.csv"].query("spec == @sk"), FEATURE_SPECS[sk]["label"],
                           figures / f"fig10_drop_column_importance_{sk}.png")
            draw(fig_ann_history, results, sk, figures / f"figS2_ann_training_history_{sk}.png")
        draw(fig_ga, all_hist, srch, figures / "figS1_ga_convergence_and_search_strategy.png")

    if figure_errors:
        (out / "figure_errors.txt").write_text("\n".join(figure_errors), encoding="utf-8")
    manifest = {
        "analysis_version": ANALYSIS_VERSION,
        "study_design": STUDY_DESIGN, "snapshot_date": str(SNAPSHOT_DATE.date()),
        "extraction_date": str(EXTRACTION_REFERENCE_DATE.date()), "source_confirmation": SOURCE_CONFIRMATION,
        "script": Path(__file__).name, "script_sha256": file_sha256(Path(__file__)),
        "data_file": args.data.name, "data_sha256": data_sha256, "cache_namespace": cache_namespace,
        "profile": profile.__dict__, "seed": SEED, "test_size": TEST_SIZE, "cv_splits": CV_SPLITS,
        "ann_final_seeds": [3101 + i for i in range(profile.ann_final_seeds)],
        "bootstrap_seed": SEED + 900, "n_jobs": N_JOBS,
        "python": sys.version, "platform": platform.platform(),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                     "scipy": scipy.__version__, "matplotlib": matplotlib.__version__,
                     "imbalanced-learn": __import__("imblearn").__version__},
        "runtime_minutes": round((time.time() - started) / 60, 1),
        "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    manifest_tmp = out / "run_manifest.tmp.json"
    manifest_tmp.write_text(json.dumps(jsonable(manifest), indent=2), encoding="utf-8")
    manifest_tmp.replace(out / "run_manifest.json")
    log(f"[done] {manifest['runtime_minutes']} min. Outputs in {out}")


if __name__ == "__main__":
    main()
