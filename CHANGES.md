# Changes in this round (research-readiness fixes)

## Fixed
* **Forecast accuracy was optimistically biased.** The chosen model's MAE/RMSE came from the same
  windows used to choose it. `forecasting_service.run` now keeps the final `horizon` periods aside,
  chooses on the rolling windows before them, and reports accuracy on the untouched final window
  (`evaluation.scheme = "rolling_origin_with_holdout"`, `holdout_periods`, and each candidate's
  `selection_rmse`). Very short histories fall back to the old scheme with an explicit
  "may be optimistic" note. The Forecast panel text says which scheme was used.
* `_choose_folds` no longer raises when no model can be used at all.
* **Grounding checker:** a superlative in a sentence that names nothing ("the best result of any
  product") is now rejected unless the cited wording itself uses that superlative (found by the new
  grounding benchmark).

## Added
* `back/experiments/` — one command (`python -m experiments.run_all --data sales.csv`) that runs the
  app's own services on a sales file and writes the paper's tables: forecasting benchmark with
  ETS / XGBoost / LightGBM / the base paper's weighted ensemble and Wilcoxon + Diebold–Mariano tests;
  anomaly injection benchmark with textbook baselines; Fisher+FDR ablation on real and shuffled
  baskets; segmentation vs GMM / Ward / RFM scoring + null; grounding-checker benchmark with
  controlled corruptions and an optional human-labelled LLM study; schema-mapping robustness vs exact
  matching; pipeline scalability. See `back/experiments/README.md`.
* Tests: holdout scheme, short-history fallback, unnamed superlatives, experiment smoke test.
* `.env.example`, `.gitignore`, `Dockerfile`, `docker-compose.yml`, `back/requirements-experiments.txt`.

## Added in the "no OAuth needed" round
* **File upload** (CSV / Excel .xlsx, up to 10 MB) and **shared Google Sheet links** (read as CSV with no
  Google sign-in) as data sources: `app/services/simple_sources.py`, `app/services/source_gateway.py`,
  migration `0005`, endpoints `POST /api/data-sources/upload`, `/link`, `/{id}/upload`.
* A new version of an uploaded file goes through the same row-by-row change detection as a sync, so
  unchanged analytics are kept. Linked sheets are re-read by the scheduler (no Google connection needed);
  uploaded files are never re-read. Sync Now on an upload answers `409 UPLOAD_REQUIRED`.
* Frontend: an *Add your sales data* page (`/onboarding/source`) with the two options and Google as an
  optional extra; onboarding no longer starts with Google; the Data Source page offers *Upload new version*
  for uploads; the landing page describes the new flow.
* Tests: 25 backend (`tests/test_simple_sources.py`) and 5 frontend tests.
* `openpyxl` added to `requirements.txt` (reading .xlsx).

## Removed in the "Google OAuth removed" round
* **Connecting a Google account (OAuth) is gone.** Sales data comes from an uploaded file or a Google Sheet
  shared by link only. Removed: `app/api/google.py` (`/api/google/*`), `POST /api/data-sources` (connect by
  spreadsheet id), `app/services/google_oauth_service.py`, `app/services/google_sheets_service.py`,
  `app/models/google_connection.py`, `app/schemas/google.py`, the `GOOGLE_SHEETS` provider, the `GOOGLE_*`
  error codes and settings (`GOOGLE_CLIENT_ID`, `GOOGLE_CLIENT_SECRET`, `GOOGLE_REDIRECT_URI`,
  `GOOGLE_HTTP_TIMEOUT_SECONDS`, `OAUTH_STATE_TTL_MINUTES`; leftover values in a `.env` are ignored), and
  `google-auth`, `google-auth-httplib2`, `google-api-python-client`, `httplib2` from `requirements.txt`.
  The sheet types the readers share moved to `app/services/sheet_types.py`.
* Migration `0006` drops `google_connections` and `oauth_states`. A data source that was read through a Google
  account is kept, with its data and analytics, as an uploaded-file source (update it by uploading a file).
* Background sync no longer requires Google to be configured: it runs when `SYNC_INTERVAL_MINUTES > 0` and
  `SYNC_SCHEDULER_ENABLED=true`, and re-reads shared-link sheets.
* `GET /api/health` no longer reports `google_oauth_configured`; the session's `onboarding` and the admin user
  detail no longer carry `google_connected` / `google_status`.
* Frontend: the Google connection and spreadsheet-picker pages (`/onboarding/google`, `/onboarding/spreadsheet`),
  the optional *Connect a Google account* card, the Profile page's Google card, the admin user detail's Google
  line and every *Reconnect Google* link are removed, with the helpers only they used.
* Tests: `test_google_oauth.py` and `test_google_sheets_service.py` removed; the fake Google gateway and OAuth
  server fixtures are replaced by `shared_sheets` (a Google Sheet shared by link, served as CSV over a mocked
  transport) and `connect_sheet`.
* `TOKEN_ENCRYPTION_KEY` is still required by the configuration, although nothing is encrypted with it now.

## Added in the explainable-AI round
* `app/services/explainability_service.py`: forecast attributions (exact linear terms, TreeSHAP for the
  random forest, rule-based for benchmarks, honest "not available" for ARIMA/Prophet) with an additivity
  check; model-agnostic what-if (occlusion) analysis by re-fitting the selected model; anomaly
  contributors by product; segment rules from a surrogate decision tree with fidelity; per-sentence
  evidence traces for AI insights, including why a model's wording was rejected.
* Results: `forecast.result.explanation`, `anomalies[].contributors` / `contributors_text`,
  `segmentation.result.explanation`, `insights[].explanation` (API schema `InsightExplanationOut`).
* Frontend: `components/ml/Explain.tsx` — "Why this forecast?", "Which products caused it?",
  "How the segments are defined", "Why am I seeing this?".
* Experiments: `experiments/xai.py` (additivity, SHAP deletion test, surrogate fidelity, planted
  contributor recovery), included in `run_all`.
* Tests: `tests/test_xai.py` (17), an insight-rejection check, `Explain.test.tsx` (5).
* `shap==0.54.1` added to `requirements.txt`.

## Removed
* Shipped `__pycache__` folders (they carried a local Windows path).

## Note
The README still says `backend/` and `frontend/`; this archive uses `back/` and `front/`. Rename the
folders back, or read those paths accordingly.
