# Bizlytics AI

**Explainable sales intelligence for small and medium businesses.**

Bizlytics AI takes the sales sheet a business already keeps, works out what's in it on its own, keeps itself in sync
with it, and turns it into three layers of analysis. It runs end to end: you bring in your data, and the dashboard,
the machine-learning analytics, the explanations and the AI-written business insights are all generated
automatically.

| Layer | Question it answers | Built from |
|---|---|---|
| **Dashboard** | What happened? | Exact aggregates over the cleaned sales records |
| **ML Analytics** | What patterns are there, and what is likely to happen? | Forecasting, anomaly detection, product analytics, market basket analysis, customer segmentation |
| **AI Insights** | What should the business consider doing? | The two layers above, with the evidence behind every statement shown |

Every prediction comes with an explanation, and every explanation is checked against the model it explains.

---

## How it works

```text
  CSV / Excel upload ──┐
                       ├─▶ ingestion ─▶ profiling ─▶ schema mapping ─▶ cleaning ─▶ sales records
  Google Sheet link ───┘                                                              │
        ▲                                                                             │
        │ re-read on a schedule, changes detected row by row                          ▼
   sync scheduler                                              capability detection (what the data supports)
                                                                                      │
                                          ┌───────────────────────────────────────────┤
                                          ▼                                           ▼
                                    Dashboard (SQL)                     ML analytics + explanations
                                          └─────────────────────┬─────────────────────┘
                                                                ▼
                                            evidence (facts with ids, sources, values)
                                                                ▼
                              insights drafted by rules ─▶ language model wording ─▶ grounding check
                                                                ▼
                                                 AI Insights · Ask Bizlytics
```

1. **Bring your data in.** Upload a CSV or Excel file, or paste a Google Sheet link. You don't need a Google account
   or any cloud setup.
2. **The app reads the sheet.** Schema mapping recognises the columns under any naming, including typos and
   reordered headers: date, transaction, product, category, quantity, amount, customer, location.
3. **The data is cleaned.** Dates and numbers are parsed with the sheet's locale in mind, duplicates are detected,
   and bad rows are set aside with a reason. Each import gets a data-quality score.
4. **The app adapts to the data.** Capability detection decides which analyses this dataset can support. A bakery
   sheet without customer IDs gets everything except customer analytics, and is told why. A shop with customer IDs
   also gets segmentation.
5. **The analytics run.** Models train in the background and their results are stored and reused.
6. **Everything is explained.** Each model's output comes with a check that its explanation is faithful.
7. **Insights are written.** The insights are drafted from computed evidence and can be re-worded by a language
   model. Every sentence the model writes is checked against that evidence before anyone sees it.
8. **The data stays in sync.** A linked sheet is re-read on a schedule. Only analytics whose underlying data changed
   are recalculated.

---

## Features

### Data in
| Feature | What it does |
|---|---|
| **File upload** | CSV or Excel (`.xlsx`), up to 10 MB. Uploading a new version is compared row by row, like a sync |
| **Google Sheet link** | Any sheet shared as *Anyone with the link → Viewer*. No sign-in, no API keys |
| **Schema mapping** | Recognises the columns under any naming, including typos. You can override the mapping by hand |
| **Cleaning and quality** | Locale-aware parsing, duplicate detection, rejected rows set aside with reasons, a data-quality score |
| **Capability detection** | Every analysis the data can't support is listed with the reason, and never guessed |

### Dashboard
KPIs, the sales trend, and breakdowns by product, category, location, distribution and customer. It shows only what
the data supports.

### ML analytics
| Module | Models | How it works |
|---|---|---|
| **Sales forecasting** | Historical mean, naive, seasonal naive, linear regression, ARIMA (Hyndman–Khandakar automatic order selection), random forest, Prophet (optional install) | Each model is evaluated on held-out data it never saw (rolling-origin evaluation). The best one is chosen, and among near-equal models the simplest wins. Results include MAE, RMSE, MASE, WAPE and, where the model provides them, prediction intervals |
| **Anomaly detection** | Isolation Forest, rolling baseline, modified z-score, IQR | The method is chosen to fit the data. Every period is compared with an expected value it didn't influence, and severity is graded low, medium or high |
| **Product analytics** | Totals, share of revenue, rank, growth, Mann–Kendall trend test | A product is only called rising or falling when the trend is statistically significant |
| **Market basket** | Apriori / FP-Growth with a Fisher exact test and false-discovery-rate control | Only statistically significant associations are reported, each in a plain-language sentence |
| **Customer segmentation** | RFM + K-Means, with k chosen by silhouette score | Segments get names from their numbers ("High-value", "Low-engagement") and are reported only when the structure is real |

### Explainable AI
Each model's output comes with an explanation, and the explanation's faithfulness is measured and shown in the app.

| Module | Explanation | Technique | Faithfulness check shown in the app |
|---|---|---|---|
| Forecast (linear and benchmark models) | Each period split into starting level, trend and weekday/month effect | The model's own exact terms | The parts add up exactly to the forecast |
| Forecast (random forest) | Each period split into recent days, same weekday in recent weeks, recent average and calendar | **TreeSHAP** (Shapley values), plus global mean \|SHAP\| | The parts add up exactly to the forecast |
| Forecast (every model, including ARIMA and Prophet) | "What if…?": unusual days removed, last cycle repeated, last cycle 10% higher | **Counterfactual / occlusion re-fitting** of the chosen model | These are the model's own responses, not estimates |
| Anomalies | Which products account for the gap between actual and expected sales | Per-product contribution to the gap | The share of the gap explained |
| Customer segments | The K-Means segments as readable rules ("Frequency ≥ 11 purchases → High-value") | **Global surrogate decision tree** | How often the rules agree with K-Means (fidelity), in-sample and cross-validated |
| Market basket | Every rule in plain words, with support, confidence and lift | Rules you can read directly | — |
| AI insights | "Why am I seeing this?": the rule behind the insight and the fact behind every figure, name and date | Evidence tracing | Each sentence marked *verified*, *general* or *unmatched* |

**Measured faithfulness** (`python -m experiments.run_all --only xai`, on a simulated 240-day shop dataset of about
2,000 sales rows):

| Check | Result |
|---|---|
| Additivity: forecast parts sum to the forecast (mean, naive, seasonal naive, linear regression, random forest) | **0.0000** maximum error for all five |
| SHAP deletion test: removing the input SHAP ranks highest vs. removing a random input | **3.19×** larger change in the prediction |
| Segment rule fidelity at tree depths 2, 3 and 4 | **100%** in-sample, **100%** cross-validated |
| Planted anomaly: the spiked product is named as the top contributor | **20 / 20** |

### AI insights
- **Eight insight types:** sales growth, sales decline, forecast, anomaly, product performance, product association,
  customer segment and recommendation.
- **What each insight carries:** a title, type, summary, its evidence, the source analysis, a qualification, the
  time it was generated, and who wrote it (the rules or the model).
- **How they're written:** rules decide which insights exist and what each one rests on. The language model only
  improves the wording.
- **Grounding check:** every number, date, name, superlative, causal claim and certainty word the model writes is
  checked against the facts behind it. Wording that fails any check is replaced by the rule-written text, and every
  insight shows its evidence right next to it.
- **Tested with a real language model** (gemma3 via Ollama): everything that got through the checks was correct.
  Invented figures, false trends, unsupported customer claims and an injected *"sales rose 500% because of the
  weather"* were all caught and replaced.
- **Supported providers:** Ollama (local), any OpenAI-compatible API (OpenAI, Groq, OpenRouter, LM Studio, vLLM)
  and Hugging Face. There's also a built-in rule-based mode that needs no model at all.

### Ask Bizlytics
Ask a question in plain English and the answer comes only from your computed analytics, with the evidence it used.
When the data can't answer, it says so and explains why. "Why" questions get what the data shows, plus a clear
statement of what it doesn't prove.

### Live sync
- **Scheduled re-reads:** linked sheets are re-read on a schedule, and new, updated and removed rows are detected
  row by row.
- **Incremental updates:** analytics whose data didn't change are kept, and the rest are recalculated.
- **Sync status:** each source shows `CONNECTED`, `SYNCING`, `SUCCESS` or `FAILED`, with the last sync, row counts,
  duration and history. Sync Now, Reconnect and Disconnect are available.
- **Failure handling:** a failed sync explains what went wrong and leaves the existing data and dashboard intact.

### Admin
The admin area has an overview, user management (view, disable, delete) and sync health. Administrators never see
any business's sales data.

### Security
- **Accounts:** passwords hashed with Argon2id, httpOnly session cookies, `USER` and `ADMIN` roles.
- **Request protection:** rate limiting, Content-Security-Policy, HSTS and origin checks.
- **Tenant isolation:** every query is scoped to the signed-in business. Another business's ID returns 404, and
  tests enforce this.
- **Error handling:** errors share one consistent shape, and stack traces never reach the browser.

---

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, SQLAlchemy 2, Alembic, Pydantic |
| Database | SQLite (development), PostgreSQL (production) |
| ML | NumPy, pandas, SciPy, scikit-learn, statsmodels, mlxtend, SHAP; Prophet optional |
| AI | Ollama, OpenAI-compatible and Hugging Face APIs over plain HTTP (no vendor SDK) |
| Background work | A thread pool plus a scheduler thread (no broker or extra service) |
| Frontend | React 19, React Router 7, TypeScript, Vite, Tailwind CSS 4, Recharts |
| Tests | pytest, Vitest, Testing Library, oxlint |

---

## Project structure

```text
bizz_v4/
├── back/                      # FastAPI backend
│   ├── app/
│   │   ├── api/               # auth, data, sync, analytics, ml, ai, admin, health
│   │   ├── core/              # config, database, security, middleware, rate limiting
│   │   ├── models/            # database models
│   │   ├── schemas/           # request / response models
│   │   └── services/          # the pipeline, ML models, explainability, AI insights, sync
│   ├── alembic/               # database migrations
│   ├── experiments/           # one-command evaluation: forecasting, anomalies, XAI, grounding, …
│   └── tests/
├── front/                     # React web app
│   └── src/                   # pages, components, hooks, typed API client
├── RUN.md                     # step-by-step run instructions
├── Dockerfile
└── docker-compose.yml
```

---

## Running it

Run the API and the web app, each in its own terminal (Windows PowerShell):

```powershell
# Terminal 1: API
cd back
.\.venv\Scripts\python -m alembic upgrade head
.\.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000
```

```powershell
# Terminal 2: web app
cd front
npm run dev
```

Open **http://localhost:5173**, create an account, and upload a sales file or paste a Google Sheet link.

To use a language model for the insights, set `AI_PROVIDER`, `AI_MODEL` and `AI_API_KEY` in `.env`. With
`AI_PROVIDER=none`, the built-in summariser writes every insight and the app works fully.

First-time setup (dependencies, `.env`, the admin account) is in **[RUN.md](RUN.md)**.

---

## Tested

| Suite | Result |
|---|---|
| Backend (pytest) | **1,028 passed**, 0 failed (2 skipped: the optional PostgreSQL and Prophet checks) |
| Frontend (Vitest) | **129 passed**, 0 failed |
| Explainable-AI faithfulness | All checks hold (see above) |

The project has also been run live in its production configuration (PostgreSQL, a real browser, the background
scheduler on): sign-in, the dashboard, ML analytics, AI insights, Ask Bizlytics, sync, automatic background sync,
failed-sync recovery, the admin pages, tenant isolation and the phone-width layout were all exercised.

```powershell
# from back/
.\.venv\Scripts\python -m pytest                                                   # backend tests
.\.venv\Scripts\python -m experiments.run_all --data your_sales.csv --out results  # full evaluation

# from front/
npm test                                                                           # frontend tests
```
