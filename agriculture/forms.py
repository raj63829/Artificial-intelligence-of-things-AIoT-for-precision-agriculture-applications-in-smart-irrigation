from django import forms
from .models import SensorData, DiseaseDetection


class SensorDataForm(forms.ModelForm):
    class Meta:
        model = SensorData
        fields = ['crop', 'soil_moisture', 'temperature', 'humidity',
                  'nitrogen', 'phosphorus', 'potassium', 'ph']
        widgets = {
            'crop': forms.Select(attrs={'class': 'form-select'}),
            'soil_moisture': forms.NumberInput(attrs={
                'class': 'form-control', 'placeholder': '10 – 80 %', 'step': '0.1', 'min': 0, 'max': 100
            }),
            'temperature': forms.NumberInput(attrs={
                'class': 'form-control', 'placeholder': '15 – 40 °C', 'step': '0.1'
            }),
            'humidity': forms.NumberInput(attrs={
                'class': 'form-control', 'placeholder': '20 – 95 %', 'step': '0.1', 'min': 0, 'max': 100
            }),
            'nitrogen': forms.NumberInput(attrs={
                'class': 'form-control', 'placeholder': '0 – 150 mg/kg', 'step': '0.1', 'min': 0
            }),
            'phosphorus': forms.NumberInput(attrs={
                'class': 'form-control', 'placeholder': '0 – 100 mg/kg', 'step': '0.1', 'min': 0
            }),
            'potassium': forms.NumberInput(attrs={
                'class': 'form-control', 'placeholder': '0 – 300 mg/kg', 'step': '0.1', 'min': 0
            }),
            'ph': forms.NumberInput(attrs={
                'class': 'form-control', 'placeholder': '5.5 – 7.5', 'step': '0.01', 'min': 0, 'max': 14
            }),
        }

    CROP_CHOICES = [
        ('', '— Select Crop —'),
        ('Apple', 'Apple'), ('Cherry', 'Cherry'), ('Grape', 'Grape'),
        ('Tomato', 'Tomato'), ('Potato', 'Potato'), ('Strawberry', 'Strawberry'),
        ('Soybean', 'Soybean'), ('Pepper', 'Pepper'), ('Peach', 'Peach'),
        ('Orange', 'Orange'), ('Raspberry', 'Raspberry'), ('Squash', 'Squash'),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['crop'].widget = forms.Select(
            choices=self.CROP_CHOICES, attrs={'class': 'form-select'}
        )
        for field in self.fields:
            self.fields[field].label = self.get_label(field)

    @staticmethod
    def get_label(field):
        labels = {
            'crop': 'Crop Type',
            'soil_moisture': 'Soil Moisture (%)',
            'temperature': 'Temperature (°C)',
            'humidity': 'Humidity (%)',
            'nitrogen': 'Nitrogen – N (mg/kg)',
            'phosphorus': 'Phosphorus – P (mg/kg)',
            'potassium': 'Potassium – K (mg/kg)',
            'ph': 'Soil pH',
        }
        return labels.get(field, field.replace('_', ' ').title())


class DiseaseImageForm(forms.ModelForm):
    class Meta:
        model = DiseaseDetection
        fields = ['crop_name', 'uploaded_image']
        widgets = {
            'crop_name': forms.Select(attrs={'class': 'form-select'}),
            'uploaded_image': forms.FileInput(attrs={
                'class': 'form-control', 'accept': 'image/*'
            }),
        }

    CROP_CHOICES = [
        ('', '— Select Crop —'),
        ('Apple', 'Apple'), ('Cherry', 'Cherry'), ('Grape', 'Grape'),
    ]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields['crop_name'].widget = forms.Select(
            choices=self.CROP_CHOICES, attrs={'class': 'form-select'}
        )
        self.fields['crop_name'].label = 'Crop Type'
        self.fields['uploaded_image'].label = 'Upload Leaf Image'
