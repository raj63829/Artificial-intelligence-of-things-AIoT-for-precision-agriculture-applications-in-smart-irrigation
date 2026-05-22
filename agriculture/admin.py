from django.contrib import admin
from .models import SensorData, IrrigationPrediction, NutrientRecommendation, DiseaseDetection


@admin.register(SensorData)
class SensorDataAdmin(admin.ModelAdmin):
    list_display = ['crop', 'soil_moisture', 'temperature', 'humidity', 'ph', 'recorded_at']
    list_filter = ['crop', 'recorded_at']
    search_fields = ['crop']
    ordering = ['-recorded_at']


@admin.register(IrrigationPrediction)
class IrrigationPredictionAdmin(admin.ModelAdmin):
    list_display = ['sensor_data', 'irrigation_needed', 'confidence', 'predicted_at']
    list_filter = ['irrigation_needed']


@admin.register(NutrientRecommendation)
class NutrientRecommendationAdmin(admin.ModelAdmin):
    list_display = ['sensor_data', 'nitrogen_level', 'phosphorus_level',
                    'potassium_level', 'predicted_at']
    list_filter = ['nitrogen_level', 'phosphorus_level', 'potassium_level']


@admin.register(DiseaseDetection)
class DiseaseDetectionAdmin(admin.ModelAdmin):
    list_display = ['crop_name', 'predicted_disease', 'status', 'confidence', 'detected_at']
    list_filter = ['status', 'crop_name']
    search_fields = ['predicted_disease', 'crop_name']
