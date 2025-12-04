# data_loader.py

import os
import numpy as np
import pickle

class DataLoader:
    def __init__(self, feature_dir="features"):
        self.feature_dir = feature_dir
        self.X_train_path = os.path.join(feature_dir, "X_train.npy")
        self.X_test_path = os.path.join(feature_dir, "X_test.npy")
        self.y_train_path = os.path.join(feature_dir, "y_train.npy")
        self.y_test_path = os.path.join(feature_dir, "y_test.npy")
        self.encoder_path = os.path.join(feature_dir, "label_encoder.pkl")

    def load_features(self):
        """Load features and labels from .npy files"""
        print("Loading feature vectors and labels...")
        X_train = np.load(self.X_train_path)
        X_test = np.load(self.X_test_path)
        y_train = np.load(self.y_train_path)
        y_test = np.load(self.y_test_path)
        return X_train, X_test, y_train, y_test

    def load_label_encoder(self):
        """Load label encoder to decode predictions"""
        with open(self.encoder_path, 'rb') as f:
            label_encoder = pickle.load(f)
        return label_encoder

    def get_data(self):
        """Convenience method to load both features and encoder"""
        X_train, X_test, y_train, y_test = self.load_features()
        label_encoder = self.load_label_encoder()
        return X_train, X_test, y_train, y_test, label_encoder

if __name__ == "__main__":
    loader = DataLoader()
    X_train, X_test, y_train, y_test, encoder = loader.get_data()
    print("Train samples:", X_train.shape[0])
    print("Test samples:", X_test.shape[0])
    print("Classes:", encoder.classes_)
