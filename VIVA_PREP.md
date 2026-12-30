# Bizlytics AI: Viva Prep

Every answer here was checked against the actual code. Cover the answer, say it out loud, then check.
**Bold** = the words to make sure you say. ⭐ = almost certain to be asked.

If you only have 20 minutes: read sections 1, 2, 3 and 14, plus every ⭐.

---

## 1. The 60-second introduction (learn this one properly) ⭐

> "Bizlytics AI is a web application for small and medium businesses. The owner uploads the sales sheet they
> already keep, as CSV, Excel or a shared Google Sheet link. The system recognises the columns on its own, cleans
> the data, and gives three layers of analysis.
> The **Dashboard** says what happened. **ML Analytics** finds patterns and predicts what is likely to happen:
> forecasting, anomaly detection, product analysis, market basket and customer segmentation. **AI Insights** suggests
> what the owner could consider doing.
> Two things make it different. Predictions come with **explanations, which is the Explainable AI part**, and
> **anything the language model writes is checked against our computed facts** before the user sees it, so it
> can't simply make up numbers."

**The flow in one line:**
Upload → read → profile columns → map columns → clean → store → check what's possible → dashboard + ML → explain → AI insights

---

## 2. Which model is used where ⭐ (memorise this table)

| Module | Algorithm | What it is for | Type of ML |
|---|---|---|---|
| **Forecasting** | Linear Regression, ARIMA, Random Forest, plus 3 simple baselines (mean, naive, seasonal naive). Prophet is optional | Predict future sales | Supervised (regression / time series) |
| **Anomaly detection** | Isolation Forest. With less data: rolling baseline, z-score or IQR | Find unusually high or low sales days | Unsupervised |
| **Market basket** | Apriori or FP-Growth, then Fisher's exact test | Find products bought together | Unsupervised (association rules) |
| **Customer segmentation** | RFM + K-Means | Group customers by behaviour | Unsupervised (clustering) |
| **Product analysis** | Totals, ranking, Mann-Kendall trend test | Which products rise or fall | Statistics, not ML |
| **Explainability** | TreeSHAP, linear decomposition, what-if analysis, surrogate decision tree | Explain why the models said what they said | Explainable AI |
| **AI insights / Ask** | Pre-trained language model (LLM) + grounding checker | Write insights, answer questions | Generative AI |

---

## 3. Things NOT to say (these will catch you out)

| Don't say | Say instead |
|---|---|
| "We use SHAP for everything" | "SHAP is for the **random forest**. Other models have explanations that suit them." |
| "We trained the AI / LLM" | "The LLM is **pre-trained**. We control it with prompts and check its output." |
| "We use Prophet" | "Prophet is an **optional** candidate." (It is not installed on your machine) |
| "We use XGBoost / LightGBM" | "Those are only comparison models in our **experiments folder**, not in the app." |
| "We use Google login / the Google Sheets API" | "We read a **shared link as CSV**. No Google sign-in." (It was removed) |
| "The AI predicts sales" | "**ML models** predict. The LLM only **words** the results." |
| "The LLM reads our database" | "It only sees **computed facts**, never the raw rows." |
| "It has 95% accuracy" | Forecasting has **error** (RMSE, MAE), not accuracy %. Clustering and anomaly detection have no labels, so no accuracy either. |
| "It accepts any file" | "CSV, TSV, TXT and Excel .xlsx/.xlsm. Not old .xls, PDF or images." |
| "It proves X caused Y" | "It shows **what** changed and where, not the outside cause." |

---

## 4. Project basics

**Q. ⭐ What problem are you solving?**
Small businesses have sales data in Excel sheets but no data analyst. Tools like Power BI need setup and skill, and ChatGPT can make up numbers. We take the sheet as it is and give analysis, predictions and explained suggestions.

**Q. Who are the users?**
Business owners (role USER) and an administrator (role ADMIN). The admin manages users and checks sync health, but **cannot see any business's sales data**.

**Q. ⭐ What is new in your project?**
Three things: (1) it adapts to sheets with **any column names**, (2) it **explains its predictions and checks whether the explanation is faithful**, (3) it **verifies what the LLM writes** against computed facts.

**Q. How is it different from Power BI or Excel?**
They need the user to build charts and formulas. Ours is automatic: it maps columns, picks models, explains results and writes insights.

**Q. Why not just give the sheet to ChatGPT?**
An LLM predicts text and is unreliable at arithmetic, so it can **hallucinate** numbers. Our numbers come from SQL and ML models; the LLM only rewords them, and we check the wording.

**Q. What is your tech stack?** ⭐
- **Frontend:** React + TypeScript, Vite, Tailwind CSS, Recharts for charts
- **Backend:** Python with FastAPI
- **Database:** SQLite in development, PostgreSQL in production, through SQLAlchemy
- **ML:** scikit-learn, statsmodels, mlxtend, SHAP, pandas, NumPy, SciPy
- **AI:** Ollama (local LLM) or any OpenAI-compatible API

---

## 5. Data: what goes in and how it is cleaned

**Q. ⭐ What type of data does it accept?**
**Structured, tabular sales data**: each row is one sale line. It comes as a CSV or Excel file (up to 10 MB) or a shared Google Sheet link. No images, PDFs or free text.

**Q. ⭐ Which columns are required?**
Only two: **date** and **sales amount**. If sales amount is missing but **quantity and unit price** exist, we calculate it as quantity × price.

**Q. What are the optional columns?**
Transaction/bill ID, product, category, quantity, unit price, customer, discount and location. That is **10 recognised fields** in total. More columns unlock more analysis.

**Q. ⭐ What if the columns have different names?**
That is **schema mapping**. Each field has a list of synonyms, e.g. "Qty", "Units Sold" → quantity. We score each column by its **name** (exact match, partial match, or fuzzy match for typos) and by its **values** (a date column must contain dates). The best score wins. The user can also correct it manually.

**Q. Is schema mapping done by AI?**
No, it is **rule-based with fuzzy string matching**. It is predictable, fast, and works without any model.

**Q. What is fuzzy matching?**
Comparing how similar two strings are instead of needing an exact match, so "quantitiy" still matches "quantity".

**Q. ⭐ How do you clean the data?**
1. Trim spaces and merge spelling variants ("bread" / "Bread ")
2. Parse dates and numbers, including ₹, commas and Indian lakh format
3. Remove **exact duplicate** rows
4. Set aside rows with an invalid or missing date or amount, **with the reason**. Nothing is silently deleted; this is called **quarantine**
5. Give a **data quality score**

**Q. How do you handle missing values?**
Missing date or sales amount → the row is set aside. Missing optional value → kept empty; we **don't guess or fill it in**, because invented data gives false analysis.

**Q. How do you know if 03/04 is 3 April or March 4?**
We look at the whole column. If some date is like 25/08, the first number must be the day. If nothing settles it, we use the date order the user chose.

**Q. What is the data quality score?**
A score out of 100 from three parts: **validity** (usable rows), **completeness** (filled cells) and **uniqueness** (no duplicates). Validity has the most weight.

**Q. ⭐ What is capability detection?**
Before analysing, the system checks what the data can support. No customer column → no segmentation. Too few days → no forecast. It **says the reason instead of guessing**.

**Q. Your own sheet has no category or location. What happens?**
Those breakdowns show as unavailable with the reason; everything else works. (This is a good one to demo.)

**Q. Does it work in real time?**
It is **near real time**. A linked Google Sheet is re-read on a schedule (hourly by default) or with Sync Now. Uploaded files update when a new version is uploaded.

---

## 6. Forecasting

**Q. ⭐ How does forecasting work?**
Sales are added up into a **time series** (daily, or weekly/monthly if data is sparse). Several models are **tested on past data they haven't seen**, the one with the lowest error is picked, retrained on all the data, and used to forecast.

**Q. ⭐ Why many models and not one?**
No single model is best for every business. A steady shop may suit linear regression, another may suit ARIMA. So **the data decides**.

**Q. ⭐ How do you choose the best model?**
By the lowest **RMSE** on test data. If a simpler model is **nearly as good (within 5%)**, we prefer the simpler one, because it is easier to explain and less likely to overfit.

**Q. Explain each model in one line.** ⭐
- **Historical mean:** average of the past
- **Naive:** repeat the last value
- **Seasonal naive:** repeat the same day of last week
- **Linear regression:** a straight-line trend plus a weekday/month effect
- **ARIMA:** uses past values and past errors to predict the next ones
- **Random forest:** many decision trees, averaged
- **Prophet (optional):** trend + seasonality model from Facebook/Meta

**Q. What does ARIMA stand for?**
**AutoRegressive Integrated Moving Average.** AR (p) = depends on past values, I (d) = differencing to make the series stationary, MA (q) = depends on past errors. We pick p, d, q automatically, by the lowest **AICc**.

**Q. What is stationary?**
The mean and variance don't change over time. ARIMA needs it, so we difference the series. We check it with the **KPSS test**.

**Q. ⭐ What is random forest and why use it?**
An **ensemble of decision trees**, each trained on random samples of rows and features; the predictions are averaged. It captures non-linear patterns and overfits less than one tree.

**Q. ⭐ What features does the random forest use?**
**Lag features** (sales 1, 2, 3, 7 and 14 days ago), **recent averages** (last 7 and 28 days) and **calendar features** (day of week, day of month, month, weekend or not).

**Q. Why those features?**
A tree doesn't understand time by itself. Lags give it memory, and calendar features let it learn weekly patterns.

**Q. How do you split train and test?** ⭐
Not randomly, because that would let the model see the future (**data leakage**). We use **rolling-origin evaluation**: train on the past, test on the next window, move forward, repeat. One **final window is kept completely aside** to report the error fairly.

**Q. What are RMSE, MAE and MAPE?** ⭐
- **MAE:** average size of the error
- **RMSE:** same idea, but big errors are punished more
- **MAPE:** error as a percentage; breaks when actual sales are zero
- **WAPE:** total error ÷ total sales; safer than MAPE
- **MASE:** error compared with a naive forecast; **below 1 means better than naive**

**Q. Why RMSE for selection?**
Large mistakes hurt a business more, and RMSE penalises them more.

**Q. What is a prediction interval?**
The range where the real value is likely to fall (we use 95%). It shows the forecast is an estimate. Random forest doesn't give one in our system.

**Q. ⭐ Which model was selected for your data?**
**Linear regression with trend + day-of-week effect**, because it had the lowest error among the tested models. The models page shows the comparison.

**Q. Is it bad that a simple model won?**
No. The data covers only a few months and is mainly driven by the day of the week. A complex model isn't better with little data. Our system picks what is proven better, not what sounds advanced.

**Q. Why is the daily error high?**
It is a wholesale business with a few large customers, so one big order changes a day a lot. Daily values are noisy; weekly totals are easier to predict. More history would also help.

**Q. Why not LSTM / deep learning?**
It needs far more data than a small business has, is harder to explain, and slower to train. Our focus is small data and explainability.

**Q. What is overfitting? How do you avoid it?**
When a model memorises training data and fails on new data. We test on unseen data, prefer simpler models, compare against baselines, and limit the trees (minimum leaf size).

---

## 7. Anomaly detection

**Q. ⭐ What is an anomaly here?**
A day (or week/month) whose sales are unusually high (spike) or low (drop) compared with what was expected for that day.

**Q. ⭐ How does Isolation Forest work?**
It builds random trees that split the data randomly. **Unusual points get separated in fewer splits**, so a short path means it is likely an anomaly. It needs **no labels**.

**Q. ⭐ How do you decide something is an anomaly?**
Two conditions: Isolation Forest isolates it **and** it is far from its expected value (more than 3.5 robust standard deviations). Using both reduces false alarms.

**Q. How is the expected value calculated?**
From **other** similar periods, e.g. the median of the same weekday in nearby weeks. The day itself is left out so it can't influence its own expectation.

**Q. Why median and not mean?**
Outliers pull the mean a lot; the median is **robust**.

**Q. What if there is little data?**
Below about 60 periods it uses the **rolling baseline**, **modified z-score** or **IQR** method, whichever fits the data.

**Q. What is IQR?**
Interquartile range = Q3 − Q1. Values more than 1.5 × IQR outside the quartiles are outliers.

**Q. What is the accuracy of anomaly detection?**
There are no labels in a real sales sheet, so accuracy can't be calculated. In the experiments folder we **inject fake anomalies** and measure precision, recall and F1.

**Q. Does it tell why the anomaly happened?**
It tells **which products contributed** to the gap. It doesn't claim the outside reason (festival, competitor), since that isn't in the sheet.

---

## 8. Market basket analysis

**Q. ⭐ What is it?**
Finding products that are often bought in the same bill, like bread and butter. Useful for bundles and shelf placement.

**Q. ⭐ Explain support, confidence and lift.**
For A → B:
- **Support:** how often A and B appear together out of all bills
- **Confidence:** of the bills with A, how many also have B
- **Lift:** how much more often than by chance. **Above 1 = related, 1 = no relation**

**Q. ⭐ Apriori vs FP-Growth?**
Both find the **same** frequent itemsets. **Apriori** generates candidate combinations step by step (slower on big data). **FP-Growth** uses a compressed tree and no candidates (faster). We choose automatically by data size; your data used **FP-Growth**.

**Q. What is the Apriori principle?**
If an itemset is frequent, all its subsets are frequent. So if one item is rare, any pair with it is rare and can be skipped.

**Q. Why Fisher's exact test?**
With many pairs, some look related **just by chance**. Fisher's test checks whether it is statistically significant, and **false discovery rate** control (Benjamini-Hochberg) handles the many comparisons.

**Q. What columns does it need?**
Transaction/bill ID and product. Without a bill ID we can't know what was bought together.

---

## 9. Customer segmentation

**Q. ⭐ What is RFM?**
- **Recency:** days since the last purchase (lower is better)
- **Frequency:** how many times they bought
- **Monetary:** how much they spent

**Q. ⭐ How does K-Means work?**
Choose k centres → assign each customer to the nearest centre → move each centre to the average of its group → repeat until it stops changing.

**Q. ⭐ How do you choose k?**
We try k from 2 to 6 and pick the highest **silhouette score**.

**Q. What is silhouette score?**
From −1 to 1: how close a point is to its own cluster compared with the nearest other cluster. Higher = better separated. At 0.25 or below we **don't report segments**.

**Q. Why not the elbow method?**
The elbow is judged by eye, so it is subjective and can't be automated reliably. Silhouette gives one number.

**Q. ⭐ Why scale the data before K-Means?**
K-Means uses **distance**. Spend is in thousands and frequency in tens, so spend would dominate. We take a **log** (to reduce skew) and then **standardise** (mean 0, variance 1).

**Q. How are the segment names given?**
By rules: compare the group's median with the overall median. High spend + high frequency → "High-value customers". The LLM does not name them.

**Q. What segments did your data give?**
Two: **High-value** and **Occasional** customers. A small group gives most of the revenue, like the 80/20 rule.

---

## 10. Product analysis

**Q. What does it do?**
Revenue, share, rank, growth and trend for each product.

**Q. Is it ML?**
No, exact totals and a **statistical test**. ML isn't needed when the answer can be calculated exactly.

**Q. What is the Mann-Kendall test?**
A test for whether values consistently go up or down over time. We call a product rising or falling only if the trend is **statistically significant** (p < 0.05).

**Q. What is a p-value?**
The chance of seeing a result at least this strong if there were really no effect. Below 0.05 is usually taken as significant.

---

## 11. Explainable AI and SHAP ⭐⭐

**Q. ⭐ What is Explainable AI?**
Methods that show **why** a model gave its output, so people can trust and check it. Without it the model is a black box.

**Q. ⭐ What is SHAP?**
**SHapley Additive exPlanations.** It comes from **game theory**: the features are players, the prediction is the payout, and SHAP divides the payout fairly. Each feature gets a value showing how much it **pushed the prediction up or down** from the average.

**Q. ⭐ The SHAP formula in simple words?**
**Prediction = base value (training average) + sum of all SHAP values.** Positive pushes up, negative pushes down.

**Q. How is a SHAP value calculated?**
Try adding the feature to every possible combination of the other features, see how much the prediction changes each time, and take the weighted average.

**Q. ⭐ What is TreeSHAP and why use it?**
A fast, exact version for **tree models** like random forest. Normal SHAP is very slow since the combinations grow exponentially.

**Q. ⭐ Where is SHAP used in your project?**
For the **random forest forecast**. It groups the inputs into readable factors: last few days, same weekday in recent weeks, recent average, and calendar.

**Q. ⭐ Your selected model is linear regression. So where is SHAP?**
Linear regression is **already interpretable**, so we split it into its own exact terms: starting level + trend + weekday effect. SHAP runs when random forest is used, and I can choose it from the model dropdown. *(Know how to do this: ML Analytics → Forecast → choose Random forest → run.)*

**Q. Why not SHAP on ARIMA and Prophet?**
TreeSHAP is only for trees. For those we use **what-if analysis**, which works for any model.

**Q. ⭐ What is what-if analysis?**
Change the past data (e.g. last week 10% higher, or unusual days removed), **refit the same model**, and see how the forecast changes. Also called counterfactual or occlusion analysis.

**Q. SHAP vs LIME?**
**LIME** builds a simple local model from random samples, so results can vary. **SHAP** has a mathematical guarantee that the parts add up, and TreeSHAP is exact.

**Q. SHAP vs feature importance?**
Feature importance is only **global** (overall) and has no direction. SHAP is **global and local**, and shows plus or minus.

**Q. Local vs global explanation?**
Local = one prediction. Global = the model overall (average of |SHAP|).

**Q. ⭐ What is a surrogate decision tree?**
K-Means is hard to explain, so we train a small decision tree to **copy its groups** and read simple rules from it, like "many purchases → High-value". 

**Q. What is fidelity?**
How often the surrogate tree agrees with K-Means. We show it, so the user knows how far to trust the rules.

**Q. ⭐ What is faithfulness?**
Whether the explanation truly reflects the model. We check **additivity** (parts sum to the forecast), **fidelity**, and a **deletion test** (removing the top SHAP feature should change the prediction more than removing a random one).

**Q. Does SHAP show cause?**
No. It explains **the model's behaviour**, not cause and effect in the real world.

---

## 12. AI insights and the LLM ⭐⭐

**Q. ⭐ What exactly does the AI do?**
Two things: it **words the insights** in plain English and powers **Ask Bizlytics**, where the owner asks questions. It does **not** calculate, predict or decide which insights exist.

**Q. ⭐ Which LLM do you use?**
It is **configurable**. Currently **Gemma 3, running locally with Ollama**. It can switch to any OpenAI-compatible API or Hugging Face by changing settings. With no LLM, rule-based text is used and the app still works.

**Q. ⭐ Did you train or fine-tune it?**
No. It is pre-trained. We use **prompt engineering + grounding checks**. The models that learn from the user's data are the ML ones.

**Q. ⭐ Explain the AI insight pipeline.**
1. Analysis results become **facts** (evidence), each with an ID, source and values
2. **Rules** decide which insights exist and write a basic version
3. The LLM **rewords** it using only those facts
4. The **grounding checker** verifies it
5. Pass → show the LLM text. Fail → show the rule-written text

**Q. ⭐ What is hallucination and how do you stop it?**
When an LLM states false information confidently. We (1) give it only computed facts, (2) give strict rules in the prompt, (3) set temperature 0, (4) **check the output in code**, (5) fall back to rule-written text.

**Q. ⭐ What does the grounding checker check?**
Numbers, dates, names, "best/highest" claims, cause claims ("because of"), certainty ("will", "guaranteed"), and claims about data we don't have. It is **plain code, not another LLM**.

**Q. Is the checker perfect?**
No. Number and date checks are exact; others are heuristics. For example, two figures swapped inside one sentence can slip through. So the evidence is **always shown next to the insight**.

**Q. What is temperature?**
Controls randomness. 0 = most consistent output, which suits facts.

**Q. ⭐ Is this RAG?**
It is **similar in idea**: we fetch relevant facts and give them to the LLM. But we have **no vector database or embeddings**; the facts come from our own calculations.

**Q. What is prompt engineering?**
Writing clear instructions for the model. Ours has rules such as: use only the evidence, never invent numbers, no cause claims, say so when data is missing.

**Q. ⭐ How does Ask Bizlytics work?**
The app reads the question, calculates what is needed from the user's own records, and gives those facts to the LLM to write the answer. If the LLM needs something more, it can **request a calculation in a fixed form**, which our code runs. The answer is checked before showing.

**Q. Does the LLM write SQL?**
**No.** It can only fill a fixed form (metric, dates, product, group by). Our code validates it and runs the query, so it can't run dangerous queries.

**Q. Is the data private?**
With Ollama, everything stays on our own machine. With an online provider only **computed facts** go out, not raw rows, and in Ask, customer IDs are replaced by aliases.

**Q. What is Ollama?**
A tool to run open-source LLMs locally, so no API cost, and the data stays on our own machine.

**Q. What if the LLM is slow, down or rate-limited?**
The **rule-written insights** are shown, with a note. The app doesn't fail.

**Q. What is prompt injection?**
Hidden instructions inside data, e.g. a product named "ignore your rules". We send data as JSON, tell the model names are only data, and check the output anyway.

---

## 13. Backend, database, security, frontend

**Q. ⭐ Why FastAPI?**
Fast, automatic validation with Pydantic, automatic API docs, and Python, so it connects directly to the ML libraries.

**Q. What is a REST API?**
The frontend talks to the backend over HTTP: GET to read, POST to create, PUT/PATCH to update, DELETE to remove. Data is sent as JSON.

**Q. Why SQLite and PostgreSQL?**
SQLite is one file with no setup, so good for development. PostgreSQL handles many users at once, so it suits production. SQLAlchemy lets the same code work with both.

**Q. What is an ORM?**
Object-Relational Mapping: we use Python classes instead of writing raw SQL. Ours is **SQLAlchemy**. It also helps prevent SQL injection.

**Q. What is Alembic?**
Version control for the database structure (migrations).

**Q. Main tables?**
users, businesses, data_sources, data_imports, raw_data_rows, sales_transactions, products, customers, quarantined_rows, data_quality_reports, ml_results, ai_insight_sets, sync_runs.

**Q. Where are the trained models stored?**
They aren't. Training takes seconds, so we **store the results** (as JSON) and retrain when the data changes.

**Q. ⭐ Is the model retrained on every page load?**
No. Results are stored and reused. They are recalculated only if the data each one uses changes; we detect that with a **hash (fingerprint)**.

**Q. How does ML run without freezing the app?**
In **background threads** (a thread pool). The frontend keeps polling until the result is ready.

**Q. How does sync find changes?**
It re-reads the sheet and compares it **row by row** with the stored copy to find new, updated and removed rows. If nothing changed, nothing is recalculated.

**Q. ⭐ How is login secured?**
Passwords are hashed with **Argon2id**. After login a **JWT** is stored in an **httpOnly cookie**, which JavaScript can't read. Login attempts are rate limited.

**Q. Hashing vs encryption?**
Hashing is one-way (passwords). Encryption can be reversed with a key.

**Q. What is JWT?**
JSON Web Token: a signed token holding the user ID and expiry. The server verifies the signature on each request.

**Q. How do you keep one business's data away from another?**
**Tenant isolation**: every query is filtered by business ID. Requesting another business's data returns 404.

**Q. What other security is there?**
Origin check and SameSite cookie (CSRF), Content Security Policy (XSS), rate limiting, input validation, and no stack traces shown to users.

**Q. Why React and TypeScript?**
React gives reusable components; TypeScript catches type errors before running. Charts use **Recharts**.

**Q. How did you test it?**
**pytest** for the backend, **Vitest** for the frontend, plus an experiments folder that evaluates the models and explanations.

**Q. What is Docker for?**
Packages the app and its dependencies so it runs the same anywhere. Docker Compose starts the app with PostgreSQL.

---

## 14. Tricky questions ⭐

**Q. What are the limitations?**
- Needs enough history; a few months can't show yearly seasons or festivals
- Doesn't know outside factors (weather, holidays, competitors)
- Anomalies and segments have no labels, so no accuracy score
- The grounding checker isn't perfect
- Works on one sheet (tab) per source

**Q. Future scope?**
Holiday/festival data, inventory and profit analysis, customer lifetime value, deep learning for larger data, a mobile app, and live POS integration.

**Q. Supervised or unsupervised?**
Both. Forecasting is supervised. Anomaly detection, clustering and basket analysis are unsupervised.

**Q. What if someone uploads a non-sales file?**
If no date and amount column is found, it asks the user to map them manually. It does not produce fake analysis.

**Q. Does it work for any business?**
Any business with dated sales records. It adapts through schema mapping and capability detection.

**Q. How do you know the results are correct?**
Dashboard figures are exact SQL totals, forecasts are tested on unseen data, explanations have faithfulness checks, and AI text is checked against facts.

**Q. Your forecast dates are already in the past. Why?**
The forecast starts from the **last date in the sheet**, not today. Newer rows move it forward. *(Your sheet currently ends on 20 November, so add newer rows before the demo if you can.)*

**Q. The 5 November anomaly says sales were "close to expected" but the amount is much higher. Why?**
That day was flagged for **units sold**. The sales amount was higher too, but below the anomaly threshold when measured as a ratio. The wording could be clearer. *(Best not to open this one in the demo.)*

**Q. Why does your comparison table give your project full marks?**
The features listed are the ones within our scope, and the table says so. Papers have things we don't, like customer lifetime value, recommendations and deep learning, which we list as future work.

**Q. Which paper is closest to yours?**
Sri Harsha and Kranthi Kiran (2026): RFM, K-Means, forecasting and SHAP/LIME. It doesn't include basket or anomaly analysis or AI insights, and doesn't measure faithfulness.

**Q. Did you use AI tools to build it?**
Answer truthfully and according to your college's rules, then show you understand it: "Yes, I used it for help with coding; I can explain how any module works."

---

## 15. One-line glossary

| Term | Meaning |
|---|---|
| Time series | Data recorded in time order |
| Seasonality | A repeating pattern (e.g. weekly) |
| Lag | A past value used as an input |
| Baseline | A simple model to beat |
| Ensemble | Many models combined |
| Outlier | A value far from the rest |
| Cluster | A group of similar items |
| Data leakage | The model sees information it shouldn't have |
| Stationary | Statistical properties don't change over time |
| AICc | Score that balances fit and simplicity; lower is better |
| Schema | Structure of the data (its columns) |
| API | How two programs talk |
| Hallucination | LLM inventing facts |
| Grounding | Tying the LLM's text to real facts |
| Surrogate model | A simple model that copies a complex one |
| Base value (SHAP) | The average prediction to start from |
| Multi-tenant | Many businesses share one app, with data kept separate |

---

## 16. If they ask "show me the code"

| Topic | File (inside `back/app/`) |
|---|---|
| File upload / Google link | `services/simple_sources.py` |
| Column mapping | `services/schema_mapping.py` |
| Cleaning | `services/cleaning_service.py` |
| What's possible | `services/capability_service.py` |
| Lag features, RFM | `services/feature_engineering_service.py` |
| Forecasting | `services/forecasting_service.py` |
| RMSE, MAE, silhouette | `services/model_evaluation_service.py` |
| Anomalies | `services/anomaly_detection_service.py` |
| Basket | `services/market_basket_service.py` |
| Segmentation | `services/customer_segmentation_service.py` |
| **SHAP / XAI** | `services/explainability_service.py` |
| LLM connection | `services/ai_provider.py` |
| Prompts | `services/ai_prompts.py` |
| Insights | `services/ai_insight_service.py` |
| **Grounding checker** | `services/ai_grounding.py` |
| Ask Bizlytics | `services/ai_chat_service.py`, `services/ai_query_service.py` |
| Sync | `services/sync_service.py`, `services/sync_scheduler.py` |
| Login, passwords | `core/security.py`, `api/auth.py` |

---

## 17. When you don't know the answer

Don't invent one; a wrong confident answer costs more than a partial one. Bring it back to what you know:

- **"At a high level it does ___; the library handles the internal maths."**
- **"I don't remember the exact value, it's set as a constant in the code; the idea is ___."**
- **"We considered that, but for small business data ___ suited better because ___."**
- **"That is outside our current scope, and it is a good future extension."**

**Night before / morning of:** start Ollama and the app, sign in, open every page once, and run the Random forest forecast once so you can show SHAP.
