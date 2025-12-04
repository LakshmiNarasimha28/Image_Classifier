# evaluate.py
import numpy as np
import pickle
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from model import SVMClassifier

FEATURES_DIR = "features"
MODEL_DIR = "saved_models"

def load_data():
    X_test = np.load(f"{FEATURES_DIR}/X_test.npy")
    y_test = np.load(f"{FEATURES_DIR}/y_test.npy")
    with open(f"{FEATURES_DIR}/label_encoder.pkl", "rb") as f:
        label_encoder = pickle.load(f)
    return X_test, y_test, label_encoder

def evaluate_model():
    print("[INFO] Loading data and model...")
    X_test, y_test, label_encoder = load_data()
    
    clf = SVMClassifier(f"{MODEL_DIR}/svm_model.pkl")
    clf.load_model()

    print("[INFO] Predicting on test set...")
    y_pred = clf.predict(X_test)

    print("[INFO] Classification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    print("[INFO] Confusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_model()
