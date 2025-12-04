import argparse
import os
import numpy as np
import cv2
import pickle
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import Model

def load_feature_extractor():
    base_model = MobileNetV2(weights="imagenet", include_top=False, pooling='avg')
    return base_model

def extract_features(img_path, model):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    features = model.predict(img_array)
    return features.flatten()

def load_model_and_encoder(model_path, encoder_path):
    with open(model_path, 'rb') as f:
        svm_model = pickle.load(f)
    with open(encoder_path, 'rb') as f:
        label_encoder = pickle.load(f)
    return svm_model, label_encoder

def predict(img_path):
    # Load trained components
    model = load_feature_extractor()
    svm_model, label_encoder = load_model_and_encoder(
        "saved_models/svm_model.pkl",
        "saved_models/label_encoder.pkl"
    )

    # Extract features
    features = extract_features(img_path, model)

    # Predict
    prob = svm_model.predict_proba([features])[0]
    pred_index = np.argmax(prob)
    prediction = label_encoder.inverse_transform([pred_index])[0]
    confidence = prob[pred_index]

    print(f"\n✅ Predicted Class: {prediction}")
    print(f"🔢 Confidence: {confidence * 100:.2f}%")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict class of a custom image using SVM.")
    parser.add_argument("image_path", type=str, help="Path to the image to be classified.")
    args = parser.parse_args()

    if not os.path.exists(args.image_path):
        print("❌ Image file not found!")
    else:
        predict(args.image_path)
