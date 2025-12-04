# train.py

import logging
import pickle
import os
from cnn_features import CNNFeatureExtractor
from data_loader import DataLoader
from model import SVMClassifier

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

FEATURES_DIR = "features"
MODEL_PATH = "saved_models/svm_model.pkl"
ENCODER_PATH = "saved_models/label_encoder.pkl"

def main():
    logging.info("Extracting CNN features and saving to disk...")
    extractor = CNNFeatureExtractor(data_dir='data', output_dir=FEATURES_DIR)
    extractor.process()

    logging.info("Loading features and labels...")
    loader = DataLoader(feature_dir=FEATURES_DIR)
    X_train, X_test, y_train, y_test, label_encoder = loader.get_data()

    logging.info("Training SVM classifier...")
    svm = SVMClassifier(model_path=MODEL_PATH)
    svm.train(X_train, y_train)

    # Save the label encoder
    os.makedirs("saved_models", exist_ok=True)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(label_encoder, f)
    logging.info(f"Label encoder saved to {ENCODER_PATH}")

    logging.info("Evaluating model...")
    svm.evaluate(X_test, y_test, label_encoder)

if __name__ == "__main__":
    main()
