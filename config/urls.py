"""Root URL configuration for the House Price Predictor project.

Everything lives under the predictor app: `/` is the study dashboard and
`/predict/` is the JSON inference endpoint.
"""
from django.contrib import admin
from django.urls import include, path

urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('predictor.urls')),
]
