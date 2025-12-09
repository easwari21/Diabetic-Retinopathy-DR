# Use official TensorFlow image (includes Python 3.10 + TF)
FROM tensorflow/tensorflow:2.10.0

# Create a working directory inside the container
WORKDIR /app

# Install required packages
RUN pip install pillow numpy opencv-python matplotlib scikit-learn tk

# Copy your project files into the container
COPY . /app

# Expose port for GUI (optional)
EXPOSE 5000

# Default command (you can modify after testing)
CMD ["bash"]
