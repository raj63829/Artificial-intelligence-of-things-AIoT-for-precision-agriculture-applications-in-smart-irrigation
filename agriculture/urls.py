from django.urls import path
from . import views

urlpatterns = [
    # Dashboard
    path('', views.dashboard, name='dashboard'),

    # Sensor data
    path('sensor/', views.sensor_input, name='sensor_input'),
    path('sensor/all/', views.all_sensor_readings, name='sensor_list'),
    path('sensor/<int:pk>/result/', views.prediction_detail, name='prediction_detail'),

    # Disease detection
    path('disease/', views.disease_detection, name='disease_detection'),
    path('disease/<int:pk>/result/', views.disease_result, name='disease_result'),
    path('disease/history/', views.disease_history, name='disease_history'),

    # CSV import
    path('import/', views.import_csv, name='import_csv'),

    # JSON APIs
    path('api/irrigation/', views.api_predict_irrigation, name='api_irrigation'),
    path('api/nutrients/', views.api_nutrient_analysis, name='api_nutrients'),
    path('api/stats/', views.api_dashboard_stats, name='api_stats'),

    # Model analytics
    path('analytics/', views.model_analytics, name='model_analytics'),
]
