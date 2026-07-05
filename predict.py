import librosa
import numpy as np
import joblib

# Load trained model
model = joblib.load("babycry_model.pkl")

def extract_features(file_path):
    audio, sr = librosa.load(file_path, duration=5)

    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=13
    )

    return np.mean(mfccs.T, axis=0)

# Test audio file
audio_file = "test.wav"

features = extract_features(audio_file)
features = features.reshape(1, -1)

prediction = model.predict(features)

print("Predicted Cry Type:", prediction[0])