# cnn_features.py

import os
import numpy as np
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
from tqdm import tqdm

class CNNFeatureExtractor:
    def __init__(self, data_dir='data', output_dir='features', image_size=(224, 224)):
        self.data_dir = data_dir
        self.output_dir = output_dir
        self.image_size = image_size
        os.makedirs(output_dir, exist_ok=True)

        # Load pretrained MobileNetV2 without classification head
        self.model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

    def load_and_extract(self):
        features = []
        labels = []
        classes = []

        print(f"[INFO] Scanning folders in '{self.data_dir}'...")
        for category in os.listdir(self.data_dir):
            category_path = os.path.join(self.data_dir, category)
            if not os.path.isdir(category_path):
                continue
            for class_name in os.listdir(category_path):
                class_path = os.path.join(category_path, class_name)
                if not os.path.isdir(class_path):
                    continue
                print(f"[INFO] Loading '{category}/{class_name}' images...")
                for img_name in tqdm(os.listdir(class_path)):
                    img_path = os.path.join(class_path, img_name)
                    try:
                        img = load_img(img_path, target_size=self.image_size)
                        img_array = img_to_array(img)
                        img_array = preprocess_input(img_array)
                        img_array = np.expand_dims(img_array, axis=0)
                        feature = self.model.predict(img_array, verbose=0)
                        features.append(feature.flatten())
                        labels.append(f"{category}/{class_name}")
                    except Exception as e:
                        print(f"[WARNING] Skipping {img_path}: {e}")
        
        return np.array(features), labels

    def encode_labels(self, labels):
        encoder = LabelEncoder()
        encoded_labels = encoder.fit_transform(labels)
        with open(os.path.join(self.output_dir, 'label_encoder.pkl'), 'wb') as f:
            pickle.dump(encoder, f)
        return encoded_labels

    def save_features(self, X_train, X_test, y_train, y_test):
        np.save(os.path.join(self.output_dir, 'X_train.npy'), X_train)
        np.save(os.path.join(self.output_dir, 'X_test.npy'), X_test)
        np.save(os.path.join(self.output_dir, 'y_train.npy'), y_train)
        np.save(os.path.join(self.output_dir, 'y_test.npy'), y_test)
        print("[INFO] Features saved to disk.")

    def process(self, test_size=0.2, random_state=42):
        print("[INFO] Extracting features from dataset...")
        features, labels = self.load_and_extract()
        encoded_labels = self.encode_labels(labels)

        X_train, X_test, y_train, y_test = train_test_split(
        features, encoded_labels, test_size=0.5, random_state=random_state, stratify=encoded_labels
        )

        self.save_features(X_train, X_test, y_train, y_test)
        print("[INFO] Feature extraction complete.")
