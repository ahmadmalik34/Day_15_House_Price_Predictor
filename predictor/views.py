"""Views — a dashboard that renders the study, and a JSON predict endpoint.

Charts are rendered once from the results bundle and cached in memory (keyed by
the results file's mtime), so the page stays snappy and matplotlib never runs
on the hot path more than once per retrain.
"""
import json

from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt, ensure_csrf_cookie
from django.views.decorators.http import require_POST

from . import charts, ml

_CHART_CACHE = {'mtime': None, 'charts': None}


def _charts_for(results):
    mtime = ml.RESULTS_PATH.stat().st_mtime if ml.RESULTS_PATH.exists() else 0
    if _CHART_CACHE['mtime'] != mtime:
        _CHART_CACHE['charts'] = charts.all_charts(results)
        _CHART_CACHE['mtime'] = mtime
    return _CHART_CACHE['charts']


@ensure_csrf_cookie
def dashboard(request):
    results = ml.load_results()
    context = {'trained': results is not None}
    if results:
        best_row = next(r for r in results['rows']
                        if r['model'] == results['best_model'])
        baseline_row = results['rows'][0]
        context.update({
            'results': results,
            'rows': results['rows'],
            'best': best_row,
            'baseline': baseline_row,
            'charts': _charts_for(results),
            'defaults': results['feature_medians'],
        })
    return render(request, 'predictor/index.html', context)


@csrf_exempt  # stateless, side-effect-free inference → safe to expose for API use
@require_POST
def predict(request):
    """POST JSON of the 8 raw features → predicted price in dollars."""
    try:
        payload = json.loads(request.body or '{}')
        raw = {f: float(payload[f]) for f in ml.RAW_FEATURES}
    except (ValueError, KeyError, TypeError) as exc:
        return JsonResponse(
            {'error': f'Provide all 8 numeric features ({exc}).'}, status=400)

    if not ml.MODEL_PATH.exists():
        return JsonResponse(
            {'error': 'Model not trained. Run: python manage.py train'}, status=409)

    price = ml.predict_one(raw)
    return JsonResponse({'price': round(price), 'price_100k': round(price / 100_000, 3)})
