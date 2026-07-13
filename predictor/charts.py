"""Flat, editorial matplotlib charts for the dashboard.

Rendered headless (Agg), returned as base64 PNGs the template drops straight
into <img src>. Design rules match the rest of the series: white surface,
hairline grid, ONE accent (violet), a fixed muted categorical palette, tabular
figures, no gradients, no glow.
"""
from __future__ import annotations

import base64
import io

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

# ── Palette (from the validated dataviz reference, tuned violet) ─────
INK = '#16181d'
MUTED = '#8a8f99'
GRID = '#e7e8ec'
SURFACE = '#ffffff'
VIOLET = '#5a4bd8'
VIOLET_SOFT = '#c9c3f2'
AMBER = '#e0a32e'
TEAL = '#1b9e8a'
CATEGORICAL = ['#5a4bd8', '#1b9e8a', '#e0a32e', '#2e9e5b', '#d9534f', '#9a4f9e']

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 11,
    'axes.edgecolor': '#c9ccd3',
    'axes.linewidth': 0.8,
    'axes.grid': True,
    'grid.color': GRID,
    'grid.linewidth': 0.8,
    'text.color': INK,
    'axes.labelcolor': INK,
    'xtick.color': MUTED,
    'ytick.color': MUTED,
    'figure.facecolor': SURFACE,
    'axes.facecolor': SURFACE,
    'svg.fonttype': 'none',
})


def _b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=150, bbox_inches='tight',
                facecolor=SURFACE)
    plt.close(fig)
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()


def _clean(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.set_axisbelow(True)


def residual_plot(results) -> str:
    y = np.array(results['plot']['y_true'])
    p = np.array(results['plot']['y_pred'])
    resid = y - p
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.axhline(0, color=INK, lw=1.1, zorder=3)
    ax.scatter(p, resid, s=13, c=VIOLET, alpha=0.28, edgecolors='none', zorder=2)
    ax.set_xlabel('Predicted value  ($100k)')
    ax.set_ylabel('Residual  (actual − predicted)')
    _clean(ax)
    return _b64(fig)


def fit_plot(results) -> str:
    y = np.array(results['plot']['y_true'])
    p = np.array(results['plot']['y_pred'])
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    lo, hi = 0, max(y.max(), p.max())
    ax.plot([lo, hi], [lo, hi], color=INK, lw=1.1, ls='--', zorder=3,
            label='perfect fit')
    ax.scatter(y, p, s=13, c=TEAL, alpha=0.30, edgecolors='none', zorder=2)
    ax.set_xlabel('Actual value  ($100k)')
    ax.set_ylabel('Predicted value  ($100k)')
    ax.legend(frameon=False, loc='upper left', fontsize=10)
    _clean(ax)
    return _b64(fig)


def benchmark_bar(results) -> str:
    rows = results['rows']
    labels = [r['model'] for r in rows]
    rmse = [r['rmse_usd'] for r in rows]
    best = results['best_model']
    colors = [VIOLET if r['model'] == best else VIOLET_SOFT for r in rows]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ypos = np.arange(len(labels))[::-1]
    ax.barh(ypos, rmse, color=colors, height=0.66, zorder=2)
    for yv, v in zip(ypos, rmse):
        ax.text(v + max(rmse) * 0.01, yv, f'${v/1000:,.1f}k',
                va='center', fontsize=9.5, color=INK)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=10, color=INK)
    ax.set_xlabel('Test RMSE  (US$, lower = better)')
    ax.set_xlim(0, max(rmse) * 1.16)
    ax.grid(axis='y', visible=False)
    _clean(ax)
    return _b64(fig)


def coefficient_plot(results) -> str:
    c = results['coefs']
    feats = c['features']
    ridge = np.array(c['ridge'])
    lasso = np.array(c['lasso'])
    order = np.argsort(np.abs(ridge))
    feats = [feats[i] for i in order]
    ridge, lasso = ridge[order], lasso[order]
    y = np.arange(len(feats))
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    ax.axvline(0, color=INK, lw=1.0, zorder=3)
    lasso_label = f"Lasso (L1, α={c.get('lasso_alpha', 0.05)})"
    ax.barh(y + 0.2, ridge, height=0.38, color=CATEGORICAL[0], label='Ridge (L2, α=1)', zorder=2)
    ax.barh(y - 0.2, lasso, height=0.38, color=CATEGORICAL[2], label=lasso_label, zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(feats, fontsize=9.5, color=INK)
    ax.set_xlabel('Coefficient (scaled features)')
    ax.legend(frameon=False, loc='lower right', fontsize=10)
    ax.grid(axis='y', visible=False)
    _clean(ax)
    return _b64(fig)


def all_charts(results) -> dict:
    return {
        'residual': residual_plot(results),
        'fit': fit_plot(results),
        'benchmark': benchmark_bar(results),
        'coefficient': coefficient_plot(results),
    }
