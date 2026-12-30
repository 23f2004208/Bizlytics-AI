"""Market basket and customer segmentation experiments.

Market basket — ablation of the significance filter, on the real baskets and on a null:
* ``with_filter`` is the production rule set (Fisher exact test + Benjamini–Hochberg FDR 5%);
* ``without_filter`` keeps every rule that meets support / confidence / lift, as in the usual
  Apriori pipeline of the 2024–2026 retail papers;
* the null data shuffle products across baskets (same basket sizes and product frequencies,
  associations destroyed), so every rule found there is spurious.

Customer segmentation — the production RFM + K-Means against other clusterings on the same
log-standardised RFM features, scored with silhouette, Davies–Bouldin and Calinski–Harabasz, plus
a null (each RFM column shuffled independently) showing the silhouette of structureless data.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from app.services import customer_segmentation_service as seg
from app.services import feature_engineering_service as features
from app.services import market_basket_service as mb

from .common import markdown_table, write_table

logger = logging.getLogger("experiments.patterns")


def _no_filter(found: list[dict[str, Any]], transactions: int) -> dict[frozenset[str], float]:
    return {row["itemsets"]: 0.0 for row in found if len(row["itemsets"]) == 2}


def _rules(baskets: pd.DataFrame, *, significance: bool) -> int:
    original = mb.significant_pairs
    if not significance:
        mb.significant_pairs = _no_filter
    try:
        return int(mb.run(baskets).metrics["rules"])
    except features.InsufficientData:
        return 0
    finally:
        mb.significant_pairs = original


def _shuffled(baskets: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    shuffled = baskets.copy()
    shuffled["product"] = rng.permutation(shuffled["product"].to_numpy())
    return shuffled.drop_duplicates()


def market_basket(frame: pd.DataFrame, out: Path, *, seeds: int = 20) -> pd.DataFrame | None:
    usable = frame.dropna(subset=["transaction", "product"])
    if usable.empty:
        logger.info("Market basket skipped: no Transaction ID + Product.")
        return None
    baskets = usable[["transaction", "product"]].drop_duplicates()
    rows = [{"data": "real", "seed": None, "with_filter": _rules(baskets, significance=True),
             "without_filter": _rules(baskets, significance=False)}]
    for seed in range(seeds):
        null = _shuffled(baskets, np.random.default_rng(seed))
        rows.append({"data": "null (shuffled)", "seed": seed, "with_filter": _rules(null, significance=True),
                     "without_filter": _rules(null, significance=False)})
    raw = write_table(rows, out / "basket_runs.csv")
    summary = raw.groupby("data")[["with_filter", "without_filter"]].agg(["mean", "max"]).reset_index()
    summary.columns = ["data", "rules_with_filter_mean", "rules_with_filter_max", "rules_without_filter_mean",
                       "rules_without_filter_max"]
    write_table(summary, out / "basket_summary.csv")
    (out / "basket_summary.md").write_text("## Market basket: significance-filter ablation\n\n" + markdown_table(summary, ".2f"),
                                           encoding="utf-8")
    return summary


def _rfm(frame: pd.DataFrame) -> pd.DataFrame:
    usable = frame.dropna(subset=["customer"])
    reference = frame["date"].max().date()
    grouped = usable.groupby("customer")
    records = [
        {
            "customer": customer,
            "last_purchase": rows["date"].max().date(),
            "purchase_days": int(rows["date"].dt.normalize().nunique()),
            "transactions": int(rows["transaction"].nunique()) if rows["transaction"].notna().any() else 0,
            "monetary": float(rows["amount"].sum()),
        }
        for customer, rows in grouped
    ]
    return features.rfm_frame(records, reference=reference, use_transactions=frame["transaction"].notna().any())


def _scores(matrix: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    if len(set(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    return {"silhouette": float(silhouette_score(matrix, labels)),
            "davies_bouldin": float(davies_bouldin_score(matrix, labels)),
            "calinski_harabasz": float(calinski_harabasz_score(matrix, labels))}


def _rfm_quintile_labels(rfm: pd.DataFrame) -> np.ndarray:
    """Classic RFM scoring: quintile scores 1-5 per dimension, summed into low / mid / high bands."""
    def score(column: pd.Series, ascending: bool) -> pd.Series:
        ranked = column.rank(method="first", ascending=ascending)
        return pd.qcut(ranked, 5, labels=False) + 1

    total = score(rfm["recency"], False) + score(rfm["frequency"], True) + score(rfm["monetary"], True)
    return pd.cut(total, bins=[2, 7, 11, 15], labels=False).to_numpy()


def segmentation(frame: pd.DataFrame, out: Path, *, seeds: int = 5) -> pd.DataFrame | None:
    if frame["customer"].isna().all():
        logger.info("Segmentation skipped: no Customer ID.")
        return None
    rfm = _rfm(frame)
    if len(rfm) < seg.MIN_CUSTOMERS:
        logger.info("Segmentation skipped: %d customers.", len(rfm))
        return None
    outcome = seg.run(rfm, reference_date=frame["date"].max().date(),
                      frequency_basis="transactions" if frame["transaction"].notna().any() else "purchase days")
    matrix, _ = seg.scale_features(rfm)
    k = int(outcome.metrics.get("clusters") or 0) or 3
    rows: list[dict[str, Any]] = [{"method": "bizlytics (RFM + K-Means, k by silhouette)", "k": outcome.metrics.get("clusters"),
                                   "reported": outcome.metrics.get("clusters", 0) > 0,
                                   **_scores(matrix, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(matrix))}]
    for seed in range(seeds):
        rows.append({"method": "gaussian mixture", "k": k, "seed": seed,
                     **_scores(matrix, GaussianMixture(n_components=k, random_state=seed).fit_predict(matrix))})
    rows.append({"method": "agglomerative (ward)", "k": k, **_scores(matrix, AgglomerativeClustering(n_clusters=k).fit_predict(matrix))})
    try:
        rows.append({"method": "RFM quintile scoring (3 bands)", "k": 3, **_scores(matrix, _rfm_quintile_labels(rfm))})
    except ValueError as exc:
        logger.info("RFM quintile scoring skipped: %s", exc)
    rng = np.random.default_rng(0)
    null = np.column_stack([rng.permutation(matrix[:, j]) for j in range(matrix.shape[1])])
    rows.append({"method": "null: K-Means on shuffled RFM", "k": k,
                 **_scores(null, KMeans(n_clusters=k, n_init=10, random_state=42).fit_predict(null))})
    raw = write_table(rows, out / "segmentation_runs.csv")
    summary = raw.groupby("method", sort=False)[["k", "silhouette", "davies_bouldin", "calinski_harabasz"]].mean().reset_index()
    summary.insert(1, "customers", len(rfm))
    write_table(summary, out / "segmentation_summary.csv")
    (out / "segmentation_summary.md").write_text("## Customer segmentation\n\n" + markdown_table(summary), encoding="utf-8")
    return summary
