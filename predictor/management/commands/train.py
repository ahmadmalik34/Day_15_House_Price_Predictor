"""Train the benchmark and persist the winner + results bundle.

Run: `python manage.py train`

Downloads California Housing on first run (cached afterwards), fits all six
models, prints the benchmark table, and writes artifacts/model.joblib and
artifacts/results.json for the dashboard to read.
"""
from django.core.management.base import BaseCommand

from predictor import ml


class Command(BaseCommand):
    help = 'Train the regression benchmark and save artifacts.'

    def handle(self, *args, **options):
        self.stdout.write('Loading data + fitting six models…')
        results = ml.train_and_evaluate()

        header = f'{"model":30}  {"test R2":>8}  {"RMSE $":>10}  {"CV R2":>8}'
        self.stdout.write(header)
        self.stdout.write('-' * len(header))
        for r in results['rows']:
            self.stdout.write(
                f'{r["model"]:30}  {r["r2"]:8.3f}  '
                f'{r["rmse_usd"]:>10,.0f}  {r["cv_r2_mean"]:8.3f}')

        self.stdout.write(self.style.SUCCESS(
            f'\nBest: {results["best_model"]}  ·  '
            f'RMSE ${results["best_rmse_usd"]:,.0f}  ·  '
            f'{results["improvement_pct"]:.1f}% better than the raw baseline  ·  '
            f'Lasso dropped {results["lasso_dropped"]} feature(s).'))
