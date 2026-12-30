"""Customer segmentation: RFM features, then K-Means when customers really form groups.

Pipeline::

    customer transactions -> RFM features -> log + standardise -> K-Means (k = 2..6)
        -> silhouette score -> segments named from their actual characteristics

* **RFM** follows the practitioner convention: recency = days since the last
  purchase as of the dataset's last sale date, frequency = number of purchases,
  monetary = total net spend. (The marketing-science literature — Fader, Hardie &
  Lee, 2005 — measures recency forward in time and monetary as the average per
  transaction; the convention used here is the common one in RFM segmentation.)
* **Scaling.** K-Means minimises Euclidean distances, so a feature measured in large
  units would dominate. Each feature is log-transformed (purchase counts and spend
  are heavily right-skewed) and then standardised to mean 0, variance 1.
* **Number of clusters.** k from 2 up to 6 (never more than one cluster per five
  customers) is tried and the k with the highest average silhouette is kept.
* **Honesty.** If even the best k has a silhouette of 0.25 or less ("no substantial
  structure"), no segments are reported — only the RFM table. Segment names are
  derived from each cluster's medians relative to the median customer, so a name
  can never claim something the numbers do not show.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from app.services import explainability_service as xai
from app.services import model_evaluation_service as evaluation
from app.services.feature_engineering_service import InsufficientData

logger = logging.getLogger("bizlytics.ml.segments")

MIN_CUSTOMERS = 10
MAX_CLUSTERS = 6
MIN_AVERAGE_CLUSTER_SIZE = 5
# At or below this the silhouette indicates "no substantial structure".
MIN_SILHOUETTE = 0.25
# scikit-learn's default (n_init="auto") runs k-means++ once; ten restarts make the
# result stable against an unlucky start.
KMEANS_RESTARTS = 10
RANDOM_STATE = 42
# A cluster is "high" ("low") on a dimension when its median is at least 1.5x
# (at most 1/1.5x) the median customer's.
LEVEL_RATIO = 1.5
TOP_CUSTOMERS = 10

FEATURES = ("recency", "frequency", "monetary")


@dataclass
class SegmentationOutcome:
    model_key: str
    model_name: str
    selection_reason: str
    parameters: dict[str, Any]
    metrics: dict[str, Any]
    result: dict[str, Any]


def scale_features(rfm: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """log1p then standardise each RFM feature; features with no variation are dropped.

    Net-negative spend (a customer with only refunds) is treated as zero spend here;
    the RFM table still shows the true value.
    """
    raw = np.column_stack(
        [
            np.log1p(rfm["recency"].to_numpy(dtype="float64")),
            np.log1p(rfm["frequency"].to_numpy(dtype="float64")),
            np.log1p(np.clip(rfm["monetary"].to_numpy(dtype="float64"), 0.0, None)),
        ]
    )
    keep = [column for column in range(raw.shape[1]) if np.ptp(raw[:, column]) > 0]
    if not keep:
        return np.empty((len(rfm), 0)), []
    return StandardScaler().fit_transform(raw[:, keep]), [FEATURES[column] for column in keep]


def max_clusters(customers: int, distinct_rows: int) -> int:
    return min(MAX_CLUSTERS, customers // MIN_AVERAGE_CLUSTER_SIZE, distinct_rows - 1)


def evaluate_k(matrix: np.ndarray, k: int) -> tuple[np.ndarray, float, float]:
    """(labels, silhouette, inertia) for one k."""
    model = KMeans(n_clusters=k, n_init=KMEANS_RESTARTS, random_state=RANDOM_STATE).fit(matrix)
    return model.labels_, evaluation.silhouette(matrix, model.labels_, random_state=RANDOM_STATE), float(model.inertia_)


# --- Naming segments from what the numbers show -----------------------------------------


def _level(value: float, reference: float, *, lower_is_better: bool = False) -> str:
    """'high' | 'typical' | 'low' relative to the median customer (for recency: recent/lapsed)."""
    if reference <= 0:
        if value <= 0:
            return "typical"
        return "low" if lower_is_better else "high"
    ratio = value / reference
    if ratio >= LEVEL_RATIO:
        return "low" if lower_is_better else "high"
    if ratio <= 1 / LEVEL_RATIO:
        return "high" if lower_is_better else "low"
    return "typical"


def segment_label(recency: str, frequency: str, monetary: str) -> str:
    """Name a cluster from its levels. ``recency`` 'high' means bought recently."""
    lapsed = recency == "low"
    if monetary == "high" and frequency == "high":
        return "Lapsed high-value customers" if lapsed else "High-value customers"
    if monetary == "high":
        return "Lapsed big spenders" if lapsed else "Big spenders"
    if frequency == "high":
        return "Lapsed frequent customers" if lapsed else "Frequent customers"
    if lapsed:
        return "Low-engagement customers"
    if recency == "high":
        return "Recent customers"
    if frequency == "low" or monetary == "low":
        return "Occasional customers"
    return "Typical customers"


def _describe(levels: dict[str, str], medians: dict[str, float], overall: dict[str, float], basis: str) -> str:
    """One sentence stating how the cluster's median customer compares with the overall median."""
    parts = []
    spend = medians["monetary"] / overall["monetary"] if overall["monetary"] > 0 else None
    if spend is not None and levels["monetary"] != "typical":
        parts.append(f"spends about {spend:.1f}x the median customer")
    elif levels["monetary"] == "typical":
        parts.append("spends about as much as the median customer")
    often = medians["frequency"] / overall["frequency"] if overall["frequency"] > 0 else None
    if often is not None and levels["frequency"] != "typical":
        parts.append(f"has about {often:.1f}x as many {basis}")
    elif levels["frequency"] == "typical":
        parts.append(f"has a typical number of {basis}")
    recency = {
        "high": "bought more recently than most",
        "low": "has not bought for longer than most",
        "typical": "last bought about as recently as most",
    }[levels["recency"]]
    parts.append(recency)
    return "The median customer in this group " + ", ".join(parts[:-1]) + (", and " if len(parts) > 1 else "") + parts[-1] + "."


def summarise_segments(rfm: pd.DataFrame, labels: np.ndarray, basis: str) -> list[dict[str, Any]]:
    overall = {name: float(rfm[name].median()) for name in FEATURES}
    total_customers, total_spend = len(rfm), float(rfm["monetary"].sum())
    segments = []
    for cluster in sorted(set(labels.tolist())):
        members = rfm[labels == cluster]
        medians = {name: float(members[name].median()) for name in FEATURES}
        levels = {
            "recency": _level(medians["recency"], overall["recency"], lower_is_better=True),
            "frequency": _level(medians["frequency"], overall["frequency"]),
            "monetary": _level(medians["monetary"], overall["monetary"]),
        }
        spend = float(members["monetary"].sum())
        purchases = float(members["frequency"].sum())
        segments.append(
            {
                "cluster": int(cluster),
                "label": segment_label(**levels),
                "description": _describe(levels, medians, overall, basis),
                "levels": levels,
                "customers": int(len(members)),
                "customer_share": round(len(members) / total_customers, 4),
                "revenue": round(spend, 2),
                "revenue_share": round(spend / total_spend, 4) if total_spend > 0 else None,
                "median_recency_days": medians["recency"],
                "median_frequency": medians["frequency"],
                "median_monetary": round(medians["monetary"], 2),
                "mean_recency_days": round(float(members["recency"].mean()), 1),
                "mean_frequency": round(float(members["frequency"].mean()), 2),
                "mean_monetary": round(float(members["monetary"].mean()), 2),
                "average_order_value": round(spend / purchases, 2) if purchases > 0 else None,
            }
        )
    # Two clusters can earn the same name (e.g. two tiers of high-value customers): tell them apart.
    by_label: dict[str, list[dict[str, Any]]] = {}
    for segment in segments:
        by_label.setdefault(segment["label"], []).append(segment)
    for label, group in by_label.items():
        if len(group) > 1:
            group.sort(key=lambda item: -item["median_monetary"])
            for position, segment in enumerate(group):
                tier = "higher spend" if position == 0 else "lower spend" if position == len(group) - 1 else "middle spend"
                segment["label"] = f"{label} ({tier})"
    return sorted(segments, key=lambda item: -item["revenue"])


# --- Entry point ---------------------------------------------------------------------------


def _quartiles(series: pd.Series) -> dict[str, float]:
    low, q1, median, q3, high = (float(v) for v in np.percentile(series.to_numpy(dtype="float64"), [0, 25, 50, 75, 100]))
    return {"min": round(low, 2), "q1": round(q1, 2), "median": round(median, 2), "q3": round(q3, 2), "max": round(high, 2)}


def run(
    rfm: pd.DataFrame,
    *,
    reference_date: date,
    frequency_basis: str,
    unattributed_records: int = 0,
    clusters: int | None = None,
) -> SegmentationOutcome:
    """RFM summary plus K-Means segments. ``clusters`` forces k; None chooses it by silhouette.

    ``rfm`` has columns customer, last_purchase, recency, frequency, monetary.
    Raises ``InsufficientData`` when there are too few customers.
    """
    customers = len(rfm)
    if customers < MIN_CUSTOMERS:
        raise InsufficientData(f"Needs at least {MIN_CUSTOMERS} customers; this dataset has {customers}.")
    rfm = rfm.reset_index(drop=True)
    notes: list[str] = []
    if unattributed_records:
        notes.append(f"{unattributed_records} sales records have no Customer ID and are not part of this analysis.")
    refunds_only = int((rfm["monetary"] <= 0).sum())
    if refunds_only:
        notes.append(f"{refunds_only} customer(s) have zero or negative net spend (refunds); they are grouped as zero spend.")
    repeat_customers = int((rfm["frequency"] >= 2).sum())

    matrix, used = scale_features(rfm)
    dropped = [name for name in FEATURES if name not in used]
    if dropped:
        notes.append(f"{', '.join(name.capitalize() for name in dropped)} is the same for every customer, so it was not used for grouping.")
    distinct = len(np.unique(matrix, axis=0)) if used else 0
    limit = max_clusters(customers, distinct) if used else 0

    candidates: list[dict[str, Any]] = []
    fits: dict[int, np.ndarray] = {}
    for k in range(2, limit + 1):
        labels, score, inertia = evaluate_k(matrix, k)
        fits[k] = labels
        candidates.append(
            {"k": k, "silhouette": round(score, 4), "inertia": round(inertia, 4),
             "smallest_cluster": int(np.bincount(labels).min())}  # fmt: skip
        )

    overview = {
        "customers": customers,
        "repeat_customers": repeat_customers,
        "repeat_share": round(repeat_customers / customers, 4),
        "reference_date": reference_date.isoformat(),
        "frequency_basis": frequency_basis,
        "recency_days": _quartiles(rfm["recency"]),
        "frequency": _quartiles(rfm["frequency"]),
        "monetary": _quartiles(rfm["monetary"]),
        "total_revenue": round(float(rfm["monetary"].sum()), 2),
    }

    chosen: dict[str, Any] | None = None
    if clusters is not None:
        chosen = next((item for item in candidates if item["k"] == clusters), None)
        if chosen is None:
            raise InsufficientData(
                f"{clusters} groups cannot be formed here: with {customers} customers at most {max(limit, 0)} "
                "groups are supported."
                if limit >= 2
                else "The customers are too alike to be split into groups."
            )
    elif candidates:
        # Highest silhouette; on a tie (to two decimals) the smaller k wins.
        chosen = max(candidates, key=lambda item: (round(item["silhouette"], 2), -item["k"]))

    quality, interpretation = evaluation.silhouette_interpretation(chosen["silhouette"]) if chosen else evaluation.NO_STRUCTURE
    clustered = chosen is not None and (clusters is not None or chosen["silhouette"] > MIN_SILHOUETTE)

    def customer_rows(labels_by_row: list[str | None]) -> list[dict[str, Any]]:
        order = rfm["monetary"].to_numpy().argsort()[::-1][:TOP_CUSTOMERS]
        return [
            {
                "customer": str(rfm["customer"].iloc[i]),
                "last_purchase": rfm["last_purchase"].iloc[i].isoformat(),
                "recency_days": int(rfm["recency"].iloc[i]),
                "frequency": int(rfm["frequency"].iloc[i]),
                "monetary": round(float(rfm["monetary"].iloc[i]), 2),
                "segment": labels_by_row[i],
            }
            for i in order
        ]

    if not clustered:
        if not candidates:
            reason = (
                "Customers are too alike, or too few, to be split into groups, so only the RFM analysis is shown."
            )
        else:
            reason = (
                f"K-Means was tried with 2 to {limit} groups, but the best average silhouette was only "
                f"{chosen['silhouette']:.2f} (0.25 or less means no substantial structure). "
                "Reporting segments would overstate the data, so only the RFM analysis is shown."
            )
        return SegmentationOutcome(
            model_key="rfm",
            model_name="RFM analysis (no clustering)",
            selection_reason=reason,
            parameters={"features": used, "k_tried": [item["k"] for item in candidates]},
            metrics={"customers": customers, "silhouette": chosen["silhouette"] if chosen else None,
                     "silhouette_quality": "none", "clusters": 0},  # fmt: skip
            result={
                "clustered": False,
                "rfm": overview,
                "segments": [],
                "k_candidates": candidates,
                "silhouette": {"score": chosen["silhouette"] if chosen else None, "quality": "none",
                               "interpretation": evaluation.NO_STRUCTURE[1]},  # fmt: skip
                "top_customers": customer_rows([None] * customers),
                "notes": notes,
            },
        )

    labels = fits[chosen["k"]]
    segments = summarise_segments(rfm, labels, frequency_basis)
    names = {segment["cluster"]: segment["label"] for segment in segments}
    try:
        # Explainable AI: the segments as simple rules on the raw RFM values, with their fidelity.
        explanation = xai.segment_rules(rfm, labels, names, used)
    except Exception:  # noqa: BLE001 - an explanation failing must never lose the segments
        logger.exception("Segment rules could not be built")
        explanation = None
    if clusters is not None:
        reason = f"You asked for {clusters} groups."
        if chosen["silhouette"] <= MIN_SILHOUETTE:
            notes.append(
                f"With {clusters} groups the silhouette is only {chosen['silhouette']:.2f}: "
                "these groups overlap heavily and should not be relied on."
            )
    else:
        reason = (
            f"K-Means was run with 2 to {limit} groups on the standardised RFM features; {chosen['k']} groups gave "
            f"the highest average silhouette ({chosen['silhouette']:.2f})."
        )
    return SegmentationOutcome(
        model_key="kmeans",
        model_name=f"K-Means on RFM features (k = {chosen['k']})",
        selection_reason=reason,
        parameters={
            "k": chosen["k"],
            "features": used,
            "transform": "log1p, then standardised (mean 0, variance 1)",
            "restarts": KMEANS_RESTARTS,
            "k_tried": [item["k"] for item in candidates],
        },
        metrics={
            "customers": customers,
            "clusters": chosen["k"],
            "silhouette": chosen["silhouette"],
            "silhouette_quality": quality,
            "inertia": chosen["inertia"],
        },
        result={
            "clustered": True,
            "rfm": overview,
            "segments": segments,
            "k_candidates": candidates,
            "silhouette": {"score": chosen["silhouette"], "quality": quality, "interpretation": interpretation},
            "top_customers": customer_rows([names[int(label)] for label in labels]),
            "explanation": explanation,
            "notes": notes,
        },
    )
