# gui_app.py
# Minimal Tkinter GUI to load a trained 5-class EfficientNetB0 model and predict an image.
# Works if your .h5 contains the full model OR only weights.

import os
import numpy as np
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox

import tensorflow as tf
from tensorflow.keras import layers, models

# ---- CONFIG ----
MODEL_PATH = "dr_multiclass.h5"   # change if needed (or best_dr_multiclass.h5)
IMG_SIZE = 224
CLASS_NAMES = ['no_dr', 'mild', 'moderate', 'severe', 'proliferate_dr']

# ---- Model builder (must match your training architecture) ----
def build_model(img_size=IMG_SIZE, n_classes=len(CLASS_NAMES)):
    base = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights='imagenet',
        input_shape=(img_size, img_size, 3)
    )
    base.trainable = False
    inputs = layers.Input(shape=(img_size, img_size, 3))
    x = tf.keras.applications.efficientnet.preprocess_input(inputs)
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(256, activation='relu')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(n_classes, activation='softmax')(x)
    model = models.Model(inputs, outputs)
    return model

# ---- Load model (try full load, fallback to build + load_weights) ----
def safe_load_model(path):
    # try to load full model first
    try:
        model = tf.keras.models.load_model(path, compile=False)
        print("Loaded full model from", path)
        return model
    except Exception as e:
        print("load_model failed (likely weights-only). Rebuilding architecture and loading weights.")
        print("load_model error:", str(e))
        model = build_model()
        # load weights; this will raise if the file isn't a weights HDF5
        try:
            model.load_weights(path)
            print("Weights loaded from", path)
            return model
        except Exception as e2:
            print("Failed to load weights from", path)
            raise RuntimeError(f"Failed to load model or weights from {path}: {e2}")

# ---- Preprocess helper ----
def preprocess_image(img_path, img_size=IMG_SIZE):
    img = Image.open(img_path).convert('RGB')
    img = img.resize((img_size, img_size))
    arr = np.array(img).astype('float32')
    arr = tf.keras.applications.efficientnet.preprocess_input(arr)  # same preprocessing as training
    return arr

# ---- Prediction helper ----
def predict_multiclass_from_array(model, img_array):
    x = np.expand_dims(img_array, 0)
    probs = model.predict(x)[0]
    top_idx = int(np.argmax(probs))
    label = CLASS_NAMES[top_idx]
    return label, probs

# ---- GUI ----
class App:
    def __init__(self, root, model):
        self.root = root
        self.model = model
        root.title("DR Multiclass Predictor")
        root.geometry("600x480")

        self.btn_load = tk.Button(root, text="Open Image", command=self.open_image)
        self.btn_load.pack(pady=8)

        self.canvas = tk.Canvas(root, width=IMG_SIZE, height=IMG_SIZE)
        self.canvas.pack()

        self.result_var = tk.StringVar(value="Prediction: N/A")
        self.conf_var = tk.StringVar(value="Confidences will appear here")

        tk.Label(root, textvariable=self.result_var, font=('Arial', 14)).pack(pady=6)
        tk.Label(root, textvariable=self.conf_var, justify='left').pack()

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")])
        if not path:
            return
        try:
            # display
            pil = Image.open(path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            tkimg = ImageTk.PhotoImage(pil)
            self.canvas.delete("all")
            self.canvas.create_image(0, 0, anchor='nw', image=tkimg)
            # keep reference so it doesn't get garbage-collected
            self.canvas.image = tkimg

            # preprocess and predict
            arr = preprocess_image(path)
            label, probs = predict_multiclass_from_array(self.model, arr)
            self.result_var.set(f"Prediction: {label}")
            prob_text = "\n".join([f"{n}: {p:.3f}" for n, p in zip(CLASS_NAMES, probs)])
            self.conf_var.set(prob_text)
        except Exception as ex:
            messagebox.showerror("Error", f"Failed to predict image:\n{ex}")
            raise

# ---- main ----
if __name__ == "__main__":
    # load model safely
    model = safe_load_model(MODEL_PATH)
    # build GUI
    root = tk.Tk()
    app = App(root, model)
    root.mainloop()
