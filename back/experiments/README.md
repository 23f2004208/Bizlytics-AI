# Experiments — the evidence for the paper

One command runs the application's own services on a sales file and writes every table the
paper needs. Nothing here changes the app; it imports the same code the web app runs.

```bash
cd back
pip install -r requirements-experiments.txt
python -m experiments.run_all --data /path/to/sales.csv --out results/real_shop --locale en_IN
#   --quick                     fast smoke run (minutes)
#   --only forecasting,grounding   pick experiments
#   --truth "date=Bill Date,sales_amount=Net Amount"   confirm the column mapping by hand
```

`results/real_shop/RESULTS.md` is an overview; each experiment also writes CSVs.
A 90-day, ~1,000-row file takes about 2–5 minutes with the default settings (most of it ARIMA).

## What each experiment answers (and the paper section it feeds)

| Experiment | Files | Question | Paper use |
|---|---|---|---|
| dataset | `dataset_description.*` | What data, how clean, how mapped? | Dataset table |
| forecasting | `forecast_summary.*`, `forecast_significance.csv`, `forecast_errors.csv`, `forecast_selected_models.csv` | Is the automatic selector better than each single model, ETS, XGBoost, LightGBM and the base paper's weighted ensemble? | Main results table + significance |
| anomalies | `anomaly_summary.*` | Precision / recall / F1 on injected anomalies; false-alarm rate on the clean series | Anomaly table; ablation of the robust-deviation condition (vs default Isolation Forest) |
| basket | `basket_summary.*` | How many rules does the Fisher + FDR filter remove, on real and on shuffled (null) baskets? | Ablation |
| segmentation | `segmentation_summary.*` | RFM + K-Means vs GMM, Ward, RFM quintile scoring; null silhouette | Segmentation table |
| grounding | `grounding_summary.*`, `grounding_cases.csv`, `case_study_*.json` | Does the checker catch each kind of unsupported statement, and wrongly reject correct text? | Headline novelty result |
| mapping | `mapping_summary.*` | Does schema mapping survive renamed / misspelled / reordered headers, vs exact matching? | Robustness table |
| scalability | `scalability.*` | Time and memory for 1k / 10k / 50k rows | Performance paragraph |

## Protocol details (copy into the Methodology section)

* **Forecasting.** Rolling origin with `--origins` non-overlapping windows of `--horizon` days at the end of
  the series. At each origin every method sees only earlier days. Series: overall daily revenue plus the
  top `--top-products` products (each product's days without sales are zero). Metrics: MAE, RMSE, MASE
  (scaled by in-sample seasonal-naive MAE, m = 7), sMAPE, mean rank. Tests: Wilcoxon signed-rank on per-window
  MASE and Diebold–Mariano (HLN-corrected) on pooled errors, `auto` vs each method.
  `auto` is the production selector, which itself keeps a final window aside before choosing.
* **Base-paper ensemble.** The base paper gives no weights or code; it is re-implemented as a weighted average
  of XGBoost and LightGBM (+ Prophet if installed) on the same lag/calendar features, weights = 1 / MAE on the
  last `horizon` days of each training history. Say so in the paper.
* **Anomalies.** For each of `--seeds` seeds, 3 days are shifted by 3, 5 or 8 robust SDs of the week-on-week
  change. Days a method flags on the unmodified series are excluded from its FP count.
* **Grounding.** Every rule-written insight (faithful) and controlled corruptions of it, one error type at a time;
  includes the two blind spots documented in the main README (swapped figures, lower-case invented names).

## The real-model hallucination study (strongly recommended)

```bash
export AI_PROVIDER=ollama AI_MODEL=qwen2.5:7b        # or openai / huggingface with AI_API_KEY
python -m experiments.run_all --data sales.csv --out results/qwen7b --only grounding
# open results/qwen7b/llm_outputs.csv, fill human_faithful with 1 / 0 for every row, then:
python -m experiments.run_all --score-annotations results/qwen7b/llm_outputs.csv
```

Repeat for 3 models of different sizes (e.g. a 1–3B, a 7–8B and a hosted model). The scores give the
hallucination rate users would see **without** and **with** the checker — the number the paper's main claim needs.
Have two people label independently and report Cohen's kappa.

## Limits of a 3-month dataset (state them)

* Random forest needs 88 days of training and is never applicable at 90 days; Prophet (56) and ARIMA (50) are.
* No yearly seasonality or festival effects can be learned or tested from one quarter.
* Results on one business do not generalise: add one public dataset (e.g. UCI *Online Retail II*, which has
  invoice, product, quantity, price and customer columns) and run the same command on it.
