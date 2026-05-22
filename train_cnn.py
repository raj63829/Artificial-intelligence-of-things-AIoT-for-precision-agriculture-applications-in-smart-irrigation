"""
CNN Disease Detection Model Training Script.

Dataset folder structure required:
    dataset/
        Apple___Apple_scab/          (*.jpg, *.png leaf images)
        Apple___healthy/
        Cherry_(including_sour)___Powdery_mildew/
        Cherry_(including_sour)___healthy/
        Grape___Black_rot/
        Grape___healthy/

Run from project root:
    python train_cnn.py

Output:
    ml_models/disease_model.h5
"""

import os
import sys
from pathlib import Path

MODEL_DIR = Path(__file__).parent / 'ml_models'
DATASET_DIR = Path(__file__).parent / 'plant_images_dataset'

print("=" * 60)
print("  AIoT Agriculture — CNN Disease Model Training")
print("=" * 60)

# ── Check TensorFlow ───────────────────────────────────────────────────────
try:
    import tensorflow as tf
    print(f"\n  TensorFlow version: {tf.__version__}")
except ImportError:
    print("\n  ERROR: TensorFlow not installed!")
    print("  Run: pip install tensorflow")
    sys.exit(1)

# ── Check dataset ──────────────────────────────────────────────────────────
if not DATASET_DIR.exists():
    print(f"\n  ERROR: dataset/ folder not found at {DATASET_DIR}")
    print("  Please create the folder structure as described above.")
    sys.exit(1)

classes = [d for d in os.listdir(DATASET_DIR)
           if os.path.isdir(DATASET_DIR / d)]
if not classes:
    print("  ERROR: No class folders found inside dataset/")
    sys.exit(1)

print(f"\n  Found {len(classes)} disease classes:")
for c in sorted(classes):
    n = len(list((DATASET_DIR / c).glob('*.[jJpP][pPnN]*')))
    print(f"     {c}: {n} images")

# ── Data Generators ────────────────────────────────────────────────────────
from tensorflow.keras.preprocessing.image import ImageDataGenerator

IMG_SIZE = (224, 224)
BATCH    = 32
EPOCHS   = 15

train_gen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.25,
    rotation_range=20,
    width_shift_range=0.15,
    height_shift_range=0.15,
    horizontal_flip=True,
    zoom_range=0.15,
)

print(f"\n  Loading training data (75% train / 25% val)...")
train_data = train_gen.flow_from_directory(
    str(DATASET_DIR), target_size=IMG_SIZE, batch_size=BATCH,
    class_mode='categorical', subset='training', shuffle=True
)
val_data = train_gen.flow_from_directory(
    str(DATASET_DIR), target_size=IMG_SIZE, batch_size=BATCH,
    class_mode='categorical', subset='validation', shuffle=False
)
print(f"  Classes: {train_data.class_indices}")

# ── Build CNN Model ────────────────────────────────────────────────────────
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

n_classes = train_data.num_classes
print(f"\n  Building CNN for {n_classes} classes...")

model = models.Sequential([
    # Block 1
    layers.Conv2D(32, (3,3), activation='relu', padding='same', input_shape=(224, 224, 3)),
    layers.BatchNormalization(),
    layers.Conv2D(32, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.25),

    # Block 2
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Conv2D(64, (3,3), activation='relu', padding='same'),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.25),

    # Block 3
    layers.Conv2D(128, (3,3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D(2,2),
    layers.Dropout(0.3),

    # Dense
    layers.Flatten(),
    layers.Dense(256, activation='relu'),
    layers.BatchNormalization(),
    layers.Dropout(0.5),
    layers.Dense(n_classes, activation='softmax'),
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)
model.summary()

# ── Train ──────────────────────────────────────────────────────────────────
callbacks = [
    EarlyStopping(patience=5, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=3, min_lr=1e-6, verbose=1),
    ModelCheckpoint(str(MODEL_DIR / 'disease_model_best.h5'), save_best_only=True, verbose=1),
]

print(f"\n  Training for up to {EPOCHS} epochs...")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=EPOCHS,
    callbacks=callbacks,
)

# ── Evaluate & Save ────────────────────────────────────────────────────────
val_loss, val_acc = model.evaluate(val_data, verbose=0)
print(f"\n  Final Validation Accuracy: {val_acc*100:.2f}%")

MODEL_DIR.mkdir(exist_ok=True)
model.save(str(MODEL_DIR / 'disease_model.h5'))
print(f"\n  ✅ disease_model.h5 saved to {MODEL_DIR}")
print("=" * 60)
