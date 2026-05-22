from django.db import models
from django.utils import timezone


class SensorData(models.Model):
    """Stores IoT sensor readings (simulated from CSV dataset)."""
    crop = models.CharField(max_length=100)
    soil_moisture = models.FloatField(help_text="Percentage (%)")
    temperature = models.FloatField(help_text="Celsius (°C)")
    humidity = models.FloatField(help_text="Percentage (%)")
    nitrogen = models.FloatField(help_text="mg/kg")
    phosphorus = models.FloatField(help_text="mg/kg")
    potassium = models.FloatField(help_text="mg/kg")
    ph = models.FloatField(help_text="pH value (5.5 - 7.5)")
    recorded_at = models.DateTimeField(default=timezone.now)

    class Meta:
        ordering = ['-recorded_at']
        verbose_name = "Sensor Reading"
        verbose_name_plural = "Sensor Readings"

    def __str__(self):
        return f"{self.crop} | {self.recorded_at.strftime('%Y-%m-%d %H:%M')}"


class IrrigationPrediction(models.Model):
    """Stores results of irrigation predictions."""
    sensor_data = models.OneToOneField(
        SensorData, on_delete=models.CASCADE, related_name='irrigation_prediction'
    )
    irrigation_needed = models.BooleanField()
    confidence = models.FloatField(default=0.0, help_text="Model confidence (0-1)")
    recommendation = models.TextField(blank=True)
    predicted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-predicted_at']
        verbose_name = "Irrigation Prediction"

    def __str__(self):
        status = "Required" if self.irrigation_needed else "Not Required"
        return f"{self.sensor_data.crop} - Irrigation {status}"


class NutrientRecommendation(models.Model):
    """Nutrient level analysis and fertilizer recommendations."""
    LEVEL_CHOICES = [
        ('low', 'Low'),
        ('optimal', 'Optimal'),
        ('high', 'High'),
    ]
    sensor_data = models.OneToOneField(
        SensorData, on_delete=models.CASCADE, related_name='nutrient_recommendation'
    )
    nitrogen_level = models.CharField(max_length=10, choices=LEVEL_CHOICES)
    phosphorus_level = models.CharField(max_length=10, choices=LEVEL_CHOICES)
    potassium_level = models.CharField(max_length=10, choices=LEVEL_CHOICES)
    ph_status = models.CharField(max_length=20)
    fertilizer_suggestion = models.TextField()
    predicted_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-predicted_at']
        verbose_name = "Nutrient Recommendation"

    def __str__(self):
        return f"Nutrients for {self.sensor_data.crop}"


class DiseaseDetection(models.Model):
    """Stores plant disease detection results from CNN model."""
    STATUS_CHOICES = [
        ('healthy', 'Healthy'),
        ('diseased', 'Diseased'),
    ]
    crop_name = models.CharField(max_length=100)
    uploaded_image = models.ImageField(upload_to='disease_images/')
    predicted_disease = models.CharField(max_length=200)
    status = models.CharField(max_length=10, choices=STATUS_CHOICES, default='healthy')
    confidence = models.FloatField(default=0.0, help_text="Model confidence (0-1)")
    treatment_suggestion = models.TextField(blank=True)
    detected_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-detected_at']
        verbose_name = "Disease Detection"
        verbose_name_plural = "Disease Detections"

    def __str__(self):
        return f"{self.crop_name} - {self.predicted_disease}"


class DashboardStat(models.Model):
    """Aggregated stats for the dashboard."""
    date = models.DateField(unique=True)
    total_sensor_readings = models.IntegerField(default=0)
    irrigation_alerts = models.IntegerField(default=0)
    disease_detections = models.IntegerField(default=0)

    class Meta:
        ordering = ['-date']

    def __str__(self):
        return f"Stats for {self.date}"
