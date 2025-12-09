# train_multiclass.py
"""
Train a 5-class Diabetic Retinopathy classifier.
Requires dataset folder structure:
data/
  train/
    no dr/
    mild/
    moderate/
    severe/
    proliferate_dr/
  val/
    (same subfolders)
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, optimizers, callbacks
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.utils import class_weight

# ----------------------------
# 1️⃣ Config
# ----------------------------
IMG_SIZE = 224
BATCH = 1
EPOCHS = 1
DATA_DIR = "data"
MODEL_PATH = "dr_multiclass.h5"
LR = 1e-4
CLASS_NAMES = ['no_dr', 'mild', 'moderate', 'severe', 'proliferate_dr']

train_dir = os.path.join(DATA_DIR, "train")
val_dir = os.path.join(DATA_DIR, "val")

# ----------------------------
# 2️⃣ Data Generators
# ----------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.08,
    height_shift_range=0.08,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_gen = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    classes=CLASS_NAMES,
    class_mode='categorical',
    shuffle=True
)

val_gen = val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH,
    classes=CLASS_NAMES,
    class_mode='categorical',
    shuffle=False
)

# ----------------------------
# 3️⃣ Class Weights (corrected for all 5 classes)
# ----------------------------
y_train = train_gen.classes
classes = np.arange(len(CLASS_NAMES))  # ensures 0,1,2,3,4
cw = class_weight.compute_class_weight('balanced', classes=classes, y=y_train)
class_weights = dict(enumerate(cw))
print("Class indices:", train_gen.class_indices)
print("Class weights:", class_weights)

# ----------------------------
# 4️⃣ Model (EfficientNetB0 backbone)
# ----------------------------
base = tf.keras.applications.EfficientNetB0(
    include_top=False,
    weights='imagenet',
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)
base.trainable = False  # freeze backbone

inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
x = tf.keras.applications.efficientnet.preprocess_input(inputs)
x = base(x, training=False)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation='relu')(x)
x = layers.Dropout(0.3)(x)  # ✅ Corrected typo
outputs = layers.Dense(len(CLASS_NAMES), activation='softmax')(x)  # ✅ 5 classes

model = models.Model(inputs, outputs)

model.compile(
    optimizer=optimizers.Adam(learning_rate=LR),
    loss='categorical_crossentropy',
    metrics=['accuracy', tf.keras.metrics.AUC(name='auc', multi_label=True)]
)

model.summary()

# ----------------------------
# 5️⃣ Callbacks
# ----------------------------
ckpt = callbacks.ModelCheckpoint(
    "best_" + MODEL_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    verbose=1
)
early = callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=6,
    restore_best_weights=True
)

# ----------------------------
# 6️⃣ Train
# ----------------------------
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=EPOCHS,
    class_weight=class_weights,
    callbacks=[ckpt, early]
)

# ----------------------------
# 7️⃣ Save final model
# ----------------------------
model.save(MODEL_PATH)
print("Saved:", MODEL_PATH)
