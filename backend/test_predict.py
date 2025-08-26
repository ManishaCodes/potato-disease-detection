import tensorflow as tf
from tensorflow import keras
import numpy as np

MODEL_PATH = "C:/Users/HP/OneDrive/Desktop/potato-disease-app/models/1.keras"
model = keras.models.load_model(MODEL_PATH)

# Test image path (use one of your dataset images)
image_path = "C:/Users/HP/OneDrive/Desktop/potato-disease-app/data/PlantVillage/Potato___healthy/0b3e5032-8ae8-49ac-8157-a1cac3df01dd___RS_HL 1817.JPG"

# Load and preprocess image
img = keras.preprocessing.image.load_img(image_path, target_size=(256, 256))
img_array = keras.preprocessing.image.img_to_array(img)
img_array = np.expand_dims(img_array, axis=0) / 255.0  # Normalize

# Predict
predictions = model.predict(img_array)
predicted_class = np.argmax(predictions, axis=1)

print(f"Predicted Class: {predicted_class}")
