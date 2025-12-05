import os
from dotenv import load_dotenv
import numpy as np  # ← NEW
from sklearn.metrics import f1_score, classification_report  # ← NEW

load_dotenv()

BUCKET_NAME = os.getenv('GCS_BUCKET_NAME')
VERSION_FILE_NAME = os.getenv('VERSION_FILE_NAME')

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score    # changes
from sklearn.model_selection import train_test_split
# ← CHANGED MODEL
from sklearn.ensemble import GradientBoostingClassifier
from google.cloud import storage
import joblib
from datetime import datetime

def download_data():
    from sklearn.datasets import load_iris
    iris = load_iris()
    features = pd.DataFrame(iris.data, columns=iris.feature_names)
    target = pd.Series(iris.target)
    return features, target

def preprocess_data(X, y):
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)  # ← stratify added

# ← YOUR UPGRADED MODEL WITH NOISE
def train_model(X_train, y_train):
    # Add realistic noise (your signature!)
    noise_level = 0.08
    X_train_noisy = X_train + np.random.normal(0, noise_level, X_train.shape)
    
    model = GradientBoostingClassifier(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3,
        random_state=42
    )
    model.fit(X_train_noisy, y_train)
    return model, noise_level

def get_model_version(bucket_name, version_file_name):
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(version_file_name)
    if blob.exists():
        version = int(blob.download_as_text().strip())
    else:
        version = 0
    return version

def update_model_version(bucket_name, version_file_name, version):
    try:
        storage_client = storage.Client()
        bucket = storage_client.bucket(bucket_name)
        blob = bucket.blob(version_file_name)
        blob.upload_from_string(str(version))
        return True
    except Exception as e:
        print(f"Error updating version: {e}")
        return False

def ensure_folder_exists(bucket, folder_name):
    blob = bucket.blob(f"{folder_name}/")
    if not blob.exists():
        blob.upload_from_string('')
        print(f"Created folder: {folder_name}")

# ← NEW: Save rich metrics JSON
def save_metrics_to_gcs(bucket_name, accuracy, f1, noise_level, version, report):
    import json
    metrics = {
        "model_version": int(version),
        "accuracy": float(accuracy),
        "f1_score": float(f1),
        "noise_level": float(noise_level),
        "timestamp": datetime.now().isoformat(),
        "classification_report": report
    }
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(f"metrics/metrics_v{version}.json")
    blob.upload_from_string(json.dumps(metrics, indent=2))
    print(f"Metrics saved: gs://{bucket_name}/metrics/metrics_v{version}.json")

def save_model_to_gcs(model, bucket_name, blob_name):
    joblib.dump(model, "model.joblib")
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    ensure_folder_exists(bucket, "trained_models")
    blob = bucket.blob(blob_name)
    blob.upload_from_filename('model.joblib')

def main():
    current_version = get_model_version(BUCKET_NAME, VERSION_FILE_NAME)
    new_version = current_version + 1

    X, y = download_data()
    X_train, X_test, y_train, y_test = preprocess_data(X, y)

    # ← YOUR MODEL + NOISE
    model, noise_level = train_model(X_train, y_train)
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average='weighted')
    report = classification_report(y_test, y_pred, output_dict=True)

    print(f"Model accuracy: {accuracy:.4f}")
    print(f"F1 Score (weighted): {f1:.4f}")
    print(f"Added noise level: {noise_level}")

    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    blob_name = f"trained_models/gradientboost_v{new_version}_{timestamp}.joblib"
    save_model_to_gcs(model, BUCKET_NAME, blob_name)
    print(f"Model saved to gs://{BUCKET_NAME}/{blob_name}")

    # ← NEW: Save detailed metrics
    save_metrics_to_gcs(BUCKET_NAME, accuracy, f1, noise_level, new_version, report)

    if update_model_version(BUCKET_NAME, VERSION_FILE_NAME, new_version):
        print(f"Model version updated to {new_version}")
        print(f"MODEL_VERSION_OUTPUT: {new_version}")

if __name__ == "__main__":
    main()