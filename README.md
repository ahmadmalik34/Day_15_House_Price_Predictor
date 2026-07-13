# Day 15 · House Price Predictor 📊

**Linear Regression — scikit-learn Pipelines & Regularization.** An end-to-end
regression study on the **California Housing** dataset that makes one point: on
this problem the *preprocessing* — feature engineering, scaling, regularization
— moves the needle, not swapping to a fancier algorithm. Six models are trained,
scored on a held-out set, and compared; the whole study is wrapped in a Django
app ("Regression Lab") with a live benchmark table, matplotlib figures, and a
`/predict/` endpoint served by the winning pipeline.

> Phase 2 · the Data Science track — the first regression build, and the day
> "clean your data" stops being advice and becomes a measurable RMSE drop.

## What this project demonstrates (the Day 15 checklist)

| Concept | Where to look |
|---------|---------------|
| `train_test_split` (one shared split for a fair comparison) | [`predictor/ml.py`](predictor/ml.py) |
| `LinearRegression` — `fit`, `predict`, `coef_` | `predictor/ml.py` |
| Metrics — `r2_score`, `mean_squared_error` (RMSE), `mean_absolute_error` | `predictor/ml.py` |
| `StandardScaler` **inside a Pipeline** (no data leakage) | `predictor/ml.py` |
| `make_pipeline` / `Pipeline`, `named_steps` | `predictor/ml.py` |
| `Ridge` (L2), `Lasso` (L1 → feature selection), `ElasticNet` (`l1_ratio`) | `predictor/ml.py` |
| `PolynomialFeatures(degree=2)` | `predictor/ml.py` |
| `cross_val_score(cv=5, scoring='r2')` | `predictor/ml.py` |
| Feature engineering — log transforms + interaction/ratio terms | `predictor/ml.py` (`engineer`) |
| Residual / predicted-vs-actual / coefficient plots (flat matplotlib) | [`predictor/charts.py`](predictor/charts.py) |

## The result (honest numbers)

Same `LinearRegression` family throughout — only the data prep changes:

| Model | Preprocessing | Test R² | RMSE | CV R² |
|-------|---------------|:------:|:----:|:-----:|
| Linear · raw features | 8 raw columns, none | 0.636 | $59,561 | 0.624 |
| Linear · engineered + scaled | logs, ratios, StandardScaler | 0.645 | $58,807 | 0.631 |
| Ridge (L2) | + L2 | 0.645 | $58,808 | 0.631 |
| Lasso (L1) | + L1 | 0.645 | $58,818 | 0.631 |
| ElasticNet | + L1/L2 | 0.645 | $58,816 | 0.631 |
| **Polynomial(2) · Ridge** | **+ degree-2 interactions** | **0.699** | **$54,125** | **0.688** |

**~9% lower RMSE and R² 0.64 → 0.70** with no gradient boosting and no neural
net — purely feature engineering + regularization. *(Numbers reproduce with
`random_state=42`; they'll shift slightly with library versions.)*

## Three lessons the code encodes

1. **No data leakage.** The `StandardScaler` lives *inside* every Pipeline, so
   `cross_val_score` re-fits it on each training fold only — the test fold's
   statistics never leak into training. Scaling the full dataset before the
   split is the classic silent bug; this avoids it by construction.
2. **L1 does feature selection.** Ridge shrinks every coefficient; Lasso drives
   weak ones to *exactly* zero. FIG. 2 shows Lasso (α=0.05) zeroing 2 features
   the Ridge model keeps.
3. **Residual plots reveal what R² hides** — heteroscedasticity and the $500k
   target cap are visible in FIG. 3, invisible in a single score.

## Endpoints

| Method | URL | Purpose |
|--------|-----|---------|
| `GET`  | `/` | the study dashboard (benchmark table + 4 figures + predict form) |
| `POST` | `/predict/` | JSON of the 8 raw features → predicted price in dollars |

```bash
# Predict a block's median value from the command line
curl -X POST http://127.0.0.1:8000/predict/ -H "Content-Type: application/json" \
  -d '{"MedInc":8.3,"HouseAge":18,"AveRooms":6.8,"AveBedrms":1.0,
       "Population":900,"AveOccup":2.4,"Latitude":37.79,"Longitude":-122.41}'
# → {"price": 410231, "price_100k": 4.102}
```

## The front end — "Regression Lab"

A server-rendered dashboard (charts are inline matplotlib PNGs) plus a small
predict form. The theme is a flat **"lab report / notebook"** style —
light neutral canvas, one violet accent, grotesk headings + mono numbers,
boxed "figure" panels with numbered captions. **No serif, no gradients, no
glow** — deliberately distinct from Day 12 (warm paper), Day 13 (dark vault),
and Day 14 (cool showroom).

## Run it

```bash
cd Day_15_House_Price_Predictor

# 1. virtual environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # macOS/Linux

# 2. dependencies (Django + scikit-learn + pandas + matplotlib)
pip install -r requirements.txt

# 3. base tables + train the benchmark (downloads California Housing once)
python manage.py migrate
python manage.py train           # fits 6 models, writes artifacts/

# 4. run
python manage.py runserver
```

- Dashboard → <http://127.0.0.1:8000/>
- Predict API → `POST http://127.0.0.1:8000/predict/`

### Tests

```bash
python manage.py test
```

8 tests cover feature engineering (log transforms, ratio terms, divide-by-zero
safety), the metrics helper, and the endpoints — kept **fast + offline** (they
don't download the dataset or train; that heavy path is exercised by
`manage.py train`).

## Project layout

```
config/               Django project — settings, urls
predictor/
  ml.py               the study: data, feature engineering, 6-model benchmark,
                      cross_val_score, joblib persistence, predict_one()
  charts.py           flat matplotlib figures (residual / fit / RMSE / coef)
  views.py            dashboard (cached charts) + /predict/ JSON endpoint
  urls.py             / and /predict/
  tests.py            8 offline unit + endpoint tests
  templates/predictor/index.html   (Regression Lab dashboard)
  static/predictor/   app.css (flat lab theme) · app.js (predict form)
  management/commands/train.py      python manage.py train
artifacts/            model.joblib + results.json  (created by `train`)
```

---
*Part of the [50-Day Django × Data Science Roadmap](../roadmap.html) · Day 15 —
Linear Regression: Pipelines & Regularization.*
