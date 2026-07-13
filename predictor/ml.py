"""The machine-learning core — Day 15.

An end-to-end regression study on the California Housing dataset that makes ONE
point: preprocessing, not the algorithm, moves the needle. We build a benchmark
of six models, from a naive baseline to a tuned pipeline, and let the RMSE
column tell the story.

Everything the checklist asks for lives here:
  train_test_split · LinearRegression · StandardScaler (inside a Pipeline, so
  it can't leak) · Ridge / Lasso / ElasticNet · PolynomialFeatures ·
  cross_val_score(cv=5) · r2 / RMSE / MAE.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

import joblib

ARTIFACTS = Path(__file__).resolve().parent.parent / 'artifacts'
MODEL_PATH = ARTIFACTS / 'model.joblib'
RESULTS_PATH = ARTIFACTS / 'results.json'

RANDOM_STATE = 42
# Target is in units of $100,000 — multiply predictions by this for dollars.
TARGET_SCALE = 100_000

# The eight raw predictors that ship with the dataset.
RAW_FEATURES = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
                'Population', 'AveOccup', 'Latitude', 'Longitude']


# ── Data + feature engineering ───────────────────────────────────────
def load_frame() -> pd.DataFrame:
    """California Housing as a DataFrame (downloads + caches on first call)."""
    bunch = fetch_california_housing(as_frame=True)
    df = bunch.frame.rename(columns={'MedHouseVal': 'target'})
    # A handful of rows have absurd AveRooms/AveOccup (survey artefacts); clip
    # the worst outliers so they don't dominate the scaler.
    df = df[(df['AveRooms'] < 20) & (df['AveOccup'] < 10) & (df['target'] < 5.0)]
    return df.reset_index(drop=True)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Turn the 8 raw columns into a richer, better-behaved feature set.

    Two ideas the checklist calls out:
      • LOG TRANSFORMS on right-skewed money/count columns — pulls in the long
        tail so a linear model can fit the bulk of the data.
      • INTERACTION / RATIO TERMS — ratios the raw columns only imply
        (rooms per person, bedroom share, people per household).
    """
    out = pd.DataFrame(index=df.index)

    # Log transforms (log1p is safe at zero).
    out['log_MedInc'] = np.log1p(df['MedInc'])
    out['log_Population'] = np.log1p(df['Population'])
    out['log_AveOccup'] = np.log1p(df['AveOccup'])

    # Kept roughly linear already.
    out['HouseAge'] = df['HouseAge']
    out['Latitude'] = df['Latitude']
    out['Longitude'] = df['Longitude']

    # Interaction / ratio features.
    out['rooms_per_person'] = df['AveRooms'] / df['AveOccup']
    out['bedroom_ratio'] = df['AveBedrms'] / df['AveRooms']
    out['income_per_room'] = df['MedInc'] / df['AveRooms']
    out['income_x_rooms'] = df['MedInc'] * df['AveRooms']    # interaction term

    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


# ── Metrics helper ───────────────────────────────────────────────────
def _score(y_true, y_pred) -> dict:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    return {
        'r2': float(r2_score(y_true, y_pred)),
        'rmse': rmse,
        'rmse_usd': rmse * TARGET_SCALE,
        'mae': float(mean_absolute_error(y_true, y_pred)),
    }


# ── The benchmark ────────────────────────────────────────────────────
def train_and_evaluate() -> dict:
    """Fit six models, score them on a held-out test set, pick a winner,
    and persist the winner + a results bundle for the dashboard."""
    df = load_frame()
    y = df['target'].to_numpy()

    X_raw = df[RAW_FEATURES]
    X_eng = engineer(df)

    # One split, reused everywhere, so every model sees the same test rows.
    Xr_tr, Xr_te, y_tr, y_te = train_test_split(
        X_raw, y, test_size=0.2, random_state=RANDOM_STATE)
    Xe_tr, Xe_te, _, _ = train_test_split(
        X_eng, y, test_size=0.2, random_state=RANDOM_STATE)

    # (label, estimator, X_train, X_test, note)
    specs = [
        ('Linear · raw features',
         LinearRegression(), Xr_tr, Xr_te,
         'Baseline: 8 raw columns, no scaling, no engineering.'),
        ('Linear · engineered + scaled',
         make_pipeline(StandardScaler(), LinearRegression()), Xe_tr, Xe_te,
         'Same algorithm — log transforms, ratios, StandardScaler.'),
        ('Ridge (L2)',
         make_pipeline(StandardScaler(), Ridge(alpha=1.0)), Xe_tr, Xe_te,
         'L2 shrinks every coefficient toward zero.'),
        ('Lasso (L1)',
         make_pipeline(StandardScaler(), Lasso(alpha=0.001, max_iter=5000)), Xe_tr, Xe_te,
         'L1 zeroes weak features outright — built-in selection.'),
        ('ElasticNet',
         make_pipeline(StandardScaler(), ElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=5000)), Xe_tr, Xe_te,
         'Blends L1 + L2 (l1_ratio = 0.5).'),
        ('Polynomial(2) · Ridge',
         make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), Ridge(alpha=1.0)), Xe_tr, Xe_te,
         'Degree-2 interactions on the engineered features.'),
    ]

    rows = []
    best = None
    for label, est, X_tr, X_te, note in specs:
        est.fit(X_tr, y_tr)
        test = _score(y_te, est.predict(X_te))
        # cross_val_score with a Pipeline: the scaler is re-fit inside every
        # fold, so no test-fold statistics leak into training. THIS is why you
        # scale inside a Pipeline, not before the split.
        cv = cross_val_score(est, X_tr, y_tr, cv=5, scoring='r2')
        row = {'model': label, 'note': note,
               'cv_r2_mean': float(cv.mean()), 'cv_r2_std': float(cv.std()),
               **test}
        rows.append(row)
        if best is None or test['rmse'] < best['rmse']:
            best = {**row, '_est': est, '_Xte': X_te}

    # Predictions of the winning model for the residual / fit plots.
    y_pred_best = best['_est'].predict(best['_Xte'])

    # Coefficients: Ridge vs Lasso on the engineered features, to show L1
    # driving some weights to exactly zero (feature selection). We deliberately
    # use a STRONGER Lasso here (alpha=0.05) than in the benchmark above: at the
    # benchmark's accuracy-optimal alpha L1 barely selects, so this higher alpha
    # makes the "L1 zeroes weak features" behaviour visible (the trade-off is a
    # little accuracy — which is exactly the point of the figure).
    LASSO_SELECT_ALPHA = 0.05
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xe_tr, y_tr)
    lasso = make_pipeline(
        StandardScaler(), Lasso(alpha=LASSO_SELECT_ALPHA, max_iter=10000)).fit(Xe_tr, y_tr)
    coefs = {
        'features': list(X_eng.columns),
        'ridge': [float(c) for c in ridge.named_steps['ridge'].coef_],
        'lasso': [float(c) for c in lasso.named_steps['lasso'].coef_],
        'lasso_alpha': LASSO_SELECT_ALPHA,
    }

    results = {
        'rows': [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows],
        'best_model': best['model'],
        'n_samples': int(len(df)),
        'n_features_raw': len(RAW_FEATURES),
        'n_features_eng': X_eng.shape[1],
        'baseline_rmse_usd': rows[0]['rmse_usd'],
        'best_rmse_usd': best['rmse_usd'],
        'improvement_pct': (rows[0]['rmse'] - best['rmse']) / rows[0]['rmse'] * 100,
        'coefs': coefs,
        # Sub-sample the test set for plotting (keeps the JSON light).
        'plot': {
            'y_true': [float(v) for v in y_te[:1200]],
            'y_pred': [float(v) for v in y_pred_best[:1200]],
        },
        'lasso_dropped': int(sum(1 for c in coefs['lasso'] if abs(c) < 1e-6)),
        'features_eng': list(X_eng.columns),
        'feature_medians': {c: float(df[c].median()) for c in RAW_FEATURES},
    }

    ARTIFACTS.mkdir(exist_ok=True)
    joblib.dump({'pipeline': best['_est'], 'engineered': best['model'] != 'Linear · raw features'},
                MODEL_PATH)
    RESULTS_PATH.write_text(json.dumps(results), encoding='utf-8')
    return results


# ── Inference (used by the /predict endpoint) ────────────────────────
def load_results() -> dict | None:
    if RESULTS_PATH.exists():
        return json.loads(RESULTS_PATH.read_text(encoding='utf-8'))
    return None


def predict_one(raw: dict) -> float:
    """raw = {MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup,
    Latitude, Longitude} → predicted price in US dollars."""
    bundle = joblib.load(MODEL_PATH)
    row = pd.DataFrame([{f: float(raw[f]) for f in RAW_FEATURES}])
    X = engineer(row) if bundle['engineered'] else row[RAW_FEATURES]
    value = float(bundle['pipeline'].predict(X)[0])
    return max(0.0, value) * TARGET_SCALE
