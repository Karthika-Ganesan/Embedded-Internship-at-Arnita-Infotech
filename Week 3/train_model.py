import os
import librosa
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# Dataset Folder
DATASET_PATH = r"C:\Users\Karthika\OneDrive\Desktop\Documents\internship-embedded\dataset final (1)"

# Feature Extraction Function
def extract_features(file_path):
    try:
        audio, sr = librosa.load(file_path, duration=5)

        mfccs = librosa.feature.mfcc(
            y=audio,
            sr=sr,
            n_mfcc=13
        )

        feature = np.mean(mfccs.T, axis=0)

        return feature

    except Exception as e:
        print("Error:", file_path)
        return None

# Load Dataset
X = []
y = []

print("Loading dataset...")

for label in os.listdir(DATASET_PATH):

    folder_path = os.path.join(DATASET_PATH, label)

    if os.path.isdir(folder_path):

        for file in os.listdir(folder_path):

            if file.endswith(".wav"):

                file_path = os.path.join(folder_path, file)

                features = extract_features(file_path)

                if features is not None:
                    X.append(features)
                    y.append(label)

print(f"Total Samples Loaded: {len(X)}")

# Convert to Numpy Arrays
X = np.array(X)
y = np.array(y)

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Model...")

# Random Forest Classifier
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

# Train
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:")
print(f"{accuracy*100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Save Model
joblib.dump(model, "babycry_model.pkl")

print("\nModel Saved Successfully!")
print("File Name: babycry_model.pkl")