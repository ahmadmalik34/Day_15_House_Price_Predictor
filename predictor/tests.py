"""Tests for the House Price Predictor.

Kept fast + offline: they exercise the feature-engineering, metrics and the
Django endpoints WITHOUT downloading California Housing or training (that heavy
path is verified by running `python manage.py train`).
"""
import numpy as np
import pandas as pd
from django.test import TestCase

from . import ml


class FeatureEngineeringTests(TestCase):
    def setUp(self):
        self.df = pd.DataFrame([{
            'MedInc': 3.5, 'HouseAge': 25, 'AveRooms': 5.0, 'AveBedrms': 1.0,
            'Population': 1200, 'AveOccup': 3.0, 'Latitude': 34.0, 'Longitude': -118.0,
        }])

    def test_engineer_creates_expected_features(self):
        out = ml.engineer(self.df)
        for col in ('log_MedInc', 'rooms_per_person', 'bedroom_ratio',
                    'income_x_rooms'):
            self.assertIn(col, out.columns)

    def test_log_transform_is_applied(self):
        out = ml.engineer(self.df)
        self.assertAlmostEqual(out['log_MedInc'].iloc[0], np.log1p(3.5), places=6)

    def test_ratio_features_are_correct(self):
        out = ml.engineer(self.df)
        self.assertAlmostEqual(out['rooms_per_person'].iloc[0], 5.0 / 3.0, places=6)
        self.assertAlmostEqual(out['income_x_rooms'].iloc[0], 3.5 * 5.0, places=6)

    def test_engineer_handles_divide_by_zero(self):
        bad = self.df.copy()
        bad['AveOccup'] = 0.0  # rooms_per_person would be inf
        out = ml.engineer(bad)
        self.assertTrue(np.isfinite(out.to_numpy()).all())


class MetricsTests(TestCase):
    def test_score_perfect_prediction(self):
        y = np.array([1.0, 2.0, 3.0])
        s = ml._score(y, y)
        self.assertAlmostEqual(s['r2'], 1.0)
        self.assertAlmostEqual(s['rmse'], 0.0)

    def test_rmse_usd_scales_target(self):
        s = ml._score(np.array([1.0]), np.array([1.5]))
        self.assertAlmostEqual(s['rmse_usd'], 0.5 * ml.TARGET_SCALE, places=3)


class EndpointTests(TestCase):
    def test_dashboard_renders_untrained(self):
        # No artifacts in a fresh test run → the "train me first" state.
        res = self.client.get('/')
        self.assertEqual(res.status_code, 200)

    def test_predict_rejects_incomplete_payload(self):
        res = self.client.post('/predict/', {'MedInc': 3.5},
                               content_type='application/json')
        self.assertEqual(res.status_code, 400)
        self.assertIn('error', res.json())
