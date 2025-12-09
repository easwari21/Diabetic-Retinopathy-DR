import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps
import numpy as np

@st.cache_resource
def load_model():
    model = tf.keras.models.load_model('dr_model.h5')
    return model

model = load_model()

# 2. Define the Class Names (Must match your training folder order!)
# Usually flow_from_directory sorts them alphabetically. 
# You might need to adjust this list to match your specific folder names.
class_names = ['Mild', 'Moderate', 'No_DR', 'Proliferate_DR', 'Severe']

# 3. Build the Website UI
st.title("Diabetic Retinopathy Detector")
st.write("Upload a retinal scan to check for signs of retinopathy.")

file = st.file_uploader("Choose a retina image...", type=["jpg", "png", "jpeg"])

if file is not None:
    # Display the image
    image = Image.open(file).convert('RGB')
    st.image(image, caption='Uploaded Scan', use_container_width=True)
    
    # 4. Preprocess the image (Exact same as training!)
    # Resize to 224x224
    size = (224, 224)
    image = ImageOps.fit(image, size, Image.Resampling.LANCZOS)
    
    # Convert to array and normalize (0-1 scale)
    img_array = np.array(image)
    img_array = img_array.astype(np.float32) / 255.0
    
    # Add a batch dimension (the model expects a list of images, even if it's just 1)
    # Shape becomes (1, 224, 224, 3)
    img_array = np.expand_dims(img_array, axis=0)

    # 5. Make Prediction
    prediction = model.predict(img_array)
    
    # Get the class with the highest score
    score = tf.nn.softmax(prediction[0])
    predicted_class = class_names[np.argmax(prediction)]
    confidence = 100 * np.max(score)

    st.write("---")
    st.subheader("Results:")
    st.write(f"Prediction: **{predicted_class}**")
    st.write(f"Confidence: **{confidence:.2f}%**")
