"""The offline experiment harness runs end to end on a small sample (smoke test)."""

from __future__ import annotations

import csv

from experiments.run_all import main
from tests.ml_data import retail_sheet


def test_quick_run_writes_every_table(tmp_path):
    data = tmp_path / "sample.csv"
    with data.open("w", newline="") as handle:
        csv.writer(handle).writerows(retail_sheet(60))
    out = tmp_path / "results"
    assert main(["--data", str(data), "--out", str(out), "--quick", "--only",
                 "forecasting,anomalies,basket,segmentation,grounding,mapping"]) == 0
    for name in ("dataset_description.csv", "forecast_summary.csv", "forecast_significance.csv", "anomaly_summary.csv",
                 "basket_summary.csv", "segmentation_summary.csv", "grounding_summary.csv", "mapping_summary.csv",
                 "RESULTS.md"):
        assert (out / name).exists(), name
