import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D
from tensorflow.keras.models import Model

# --- 1. SETUP DATA ---
# (We already know this works!)
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)

train_dir = 'data/train'
val_dir = 'data/val'

print("Loading Data...")
train_data = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

val_data = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical'
)

# --- 2. BUILD THE MODEL ---
print("\nBuilding Model...")

# Download MobileNetV2 (The pre-trained "Brain")
# include_top=False means we chop off the "Cat/Dog" classification layer
base_model = MobileNetV2(weights='imagenet', include_top=False, input_shape=(224, 224, 3))

# Freeze the base model so we don't destroy the pre-trained knowledge
base_model.trainable = False

# Add our new "Diabetic Retinopathy" layers on top
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)  # A small "thinking" layer
predictions = Dense(5, activation='softmax')(x)  # The final answer (5 classes)

# Combine them into one model
model = Model(inputs=base_model.input, outputs=predictions)

# Compile the model (Prepare it for training)
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# --- 3. TRAIN! ---
print("\nStarting Training... (This might take a few minutes)")
history = model.fit(
    train_data,
    validation_data=val_data,
    epochs=5  # We'll do 5 rounds of study
)

# --- 4. SAVE ---
print("\nSaving the model...")
model.save('dr_model.h5')
print("Model saved as 'dr_model.h5'! You are ready for the website.")
