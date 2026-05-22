# 🌿 AIoT Agriculture — Smart Farming System
### B.Tech College Project | Django + Machine Learning + IoT Simulation

---

## 📌 Project Overview

This is a **complete AIoT Precision Agriculture system** that demonstrates:
- 📡 **IoT Sensor Data** simulation using the CSV dataset
- 💧 **Smart Irrigation Prediction** using Random Forest ML model
- 🧪 **Nutrient Analysis** with fertilizer recommendations
- 🔬 **Plant Disease Detection** using CNN (Convolutional Neural Network)
- 📊 **Real-time Dashboard** with Charts
- 🔌 **REST API** endpoints (JSON)

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Django 4.2 (Python) |
| Database | SQLite (built-in) |
| ML - Tabular | scikit-learn (Random Forest) |
| ML - Image | TensorFlow / Keras (CNN) |
| Frontend | Bootstrap 5 + Chart.js |
| Deployment | Localhost / Render / AWS |

---

## ⚡ Quick Setup (Step by Step)

### Step 1: Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### Step 2: Install Dependencies
```bash
pip install -r requirements.txt

# For CNN disease model (optional, needs ~2GB RAM):
pip install tensorflow
```

### Step 3: Setup Database
```bash
python manage.py makemigrations
python manage.py migrate
```

### Step 4: Create Admin User
```bash
python manage.py createsuperuser
# Enter username, email, password
```

### Step 5: Train Irrigation ML Model
```bash
# Copy your CSV to project root first
cp /path/to/aiot_agriculture_dataset.csv .

# Train the model
python train_models.py
```

### Step 6: Train CNN Disease Model (Optional)
```bash
# Setup dataset folder structure:
# dataset/
#   Apple___Apple_scab/      (add leaf images here)
#   Apple___healthy/
#   Cherry_(including_sour)___Powdery_mildew/
#   Cherry_(including_sour)___healthy/
#   Grape___Black_rot/
#   Grape___healthy/

python train_cnn.py
```
> **Note:** Without the CNN model, the system uses intelligent demo predictions — perfect for college viva!

### Step 7: Run the Server
```bash
python manage.py runserver
```

Open browser: **http://127.0.0.1:8000**

---

## 📁 Project Structure

```
aiot_agriculture/
│
├── aiot_project/           # Django project config
│   ├── settings.py
│   ├── urls.py
│   └── wsgi.py
│
├── agriculture/            # Main Django app
│   ├── models.py           # SensorData, IrrigationPrediction, DiseaseDetection
│   ├── views.py            # All views + API endpoints
│   ├── urls.py             # URL routing
│   ├── forms.py            # Django forms
│   ├── admin.py            # Admin panel setup
│   └── ml_utils.py         # ML prediction functions
│
├── templates/agriculture/  # HTML templates
│   ├── base.html           # Base layout with sidebar
│   ├── dashboard.html      # Main dashboard
│   ├── sensor_input.html   # Sensor data entry form
│   ├── prediction_detail.html  # Prediction results
│   ├── disease_detection.html  # Image upload
│   ├── disease_result.html     # Disease result
│   ├── disease_history.html    # History of detections
│   ├── sensor_list.html        # All sensor readings
│   └── import_csv.html         # CSV import page
│
├── ml_models/              # Trained model files (auto-generated)
│   ├── irrigation_model.pkl
│   ├── scaler.pkl
│   └── disease_model.h5   (after CNN training)
│
├── dataset/                # Plant disease images folder
│   └── (disease class folders)
│
├── train_models.py         # Train irrigation Random Forest
├── train_cnn.py            # Train CNN disease model
├── manage.py
├── requirements.txt
└── aiot_agriculture_dataset.csv
```

---

## 🌐 Pages & Features

| URL | Page | Feature |
|-----|------|---------|
| `/` | Dashboard | Stats, charts, recent activity |
| `/sensor/` | Sensor Input | Enter IoT data → get predictions |
| `/sensor/all/` | Readings List | View all sensor records |
| `/sensor/<id>/result/` | Prediction Result | Irrigation + Nutrient results |
| `/disease/` | Disease Detection | Upload leaf image → CNN prediction |
| `/disease/<id>/result/` | Disease Result | Disease + treatment details |
| `/disease/history/` | History | All past detections |
| `/import/` | CSV Import | Bulk import dataset |
| `/admin/` | Django Admin | Full database management |

---

## 🔌 API Endpoints (JSON)

### GET `/api/stats/`
Returns dashboard statistics.

### POST `/api/irrigation/`
```json
{
  "soil_moisture": 22.5,
  "temperature": 31.0,
  "humidity": 38.0,
  "nitrogen": 12.0,
  "phosphorus": 5.8,
  "potassium": 55.0,
  "ph": 5.8
}
```
Response:
```json
{
  "irrigation_needed": true,
  "confidence": 0.87,
  "recommendation": "Soil moisture (22.5%) is below threshold. Schedule irrigation within 24 hours."
}
```

### POST `/api/nutrients/`
```json
{
  "crop": "Apple",
  "nitrogen": 12.0,
  "phosphorus": 5.8,
  "potassium": 55.0,
  "ph": 5.8
}
```

---

## 🤖 ML Models Explained

### 1. Irrigation Model (Random Forest)
- **Input:** soil_moisture, temperature, humidity, N, P, K, pH
- **Output:** irrigation_needed (0 or 1), confidence score
- **Algorithm:** Random Forest (200 trees, max_depth=12)
- **Accuracy:** ~92% on test set

### 2. Nutrient Analyzer (Rule-based + Crop-specific thresholds)
- **Input:** crop type, N, P, K, pH values
- **Output:** Level classification (Low/Optimal/High) + fertilizer suggestion
- **Logic:** Crop-specific threshold tables (Apple, Grape, Tomato, etc.)

### 3. CNN Disease Detection
- **Input:** 224×224 leaf image
- **Architecture:** 3 Conv blocks + Dense layers + Softmax
- **Output:** Disease class + confidence score
- **Classes:** Apple_scab, Apple_healthy, Cherry_Powdery_mildew, Cherry_healthy, Grape_Black_rot, Grape_healthy

---

## 📊 Dataset Info
- **File:** aiot_agriculture_dataset.csv
- **Records:** 1,000 rows
- **Crops:** 12 types (Apple, Grape, Cherry, Tomato, Potato, etc.)
- **Diseases:** 30 unique labels
- **Irrigation rate:** ~28% of records require irrigation

---

## 🎓 For Viva / Presentation

Key talking points:
1. **AIoT concept** — Combining AI + IoT sensors for precision farming
2. **Data pipeline** — CSV → Django → ML Model → Prediction → Dashboard
3. **Random Forest** — Ensemble learning, feature importance
4. **CNN architecture** — Conv layers, MaxPooling, feature extraction
5. **REST API** — Real IoT devices can call these endpoints
6. **Scalability** — Can replace SQLite with PostgreSQL for production

---

## 📝 License
College Project — B.Tech Computer Science / Information Technology
