# model.py
import os
import pickle
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import classification_report
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class SVMClassifier:
    def __init__(self, model_path="saved_models/svm_model.pkl"):
        self.model = SVC(kernel='rbf', C=1.0, gamma='scale', probability=True)
        self.model_path = model_path
        self.is_trained = False

    def train(self, X_train, y_train):
        """Train the SVM classifier."""
        logging.info("Training SVM model...")
        self.model.fit(X_train, y_train)
        self.is_trained = True
        self.save_model()
        logging.info("Training completed and model saved.")

    def predict(self, X):
        """Make predictions."""
        if not self.is_trained:
            raise ValueError("Model not trained or loaded.")
        return self.model.predict(X)

    def predict_proba(self, X):
        """Get class probabilities."""
        if not self.is_trained:
            raise ValueError("Model not trained or loaded.")
        return self.model.predict_proba(X)

    def evaluate(self, X_test, y_test, label_encoder):
        """Evaluate the model and print metrics."""
        y_pred = self.predict(X_test)
        report = classification_report(y_test, y_pred, target_names=label_encoder.classes_)
        logging.info("\nClassification Report:\n" + report)

    def save_model(self):
        """Save the trained model to disk."""
        os.makedirs(os.path.dirname(self.model_path), exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)

    def load_model(self):
        """Load a trained model from disk."""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Model not found at {self.model_path}")
        with open(self.model_path, 'rb') as f:
            self.model = pickle.load(f)
        self.is_trained = True
        logging.info(f"Model loaded from {self.model_path}")
