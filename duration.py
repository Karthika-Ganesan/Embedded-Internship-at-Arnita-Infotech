import os
import librosa
import numpy as np

dataset_path = r"C:\Users\Karthika\OneDrive\Desktop\Documents\internship-embedded\dataset final (1)"

audio_files = []

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):
            audio_files.append(os.path.join(root, file))

print("Total audio files found:", len(audio_files))

durations = []

for file in audio_files[:5]:   # check first 5 files

    signal, sr = librosa.load(file, sr=None)

    duration = len(signal) / sr

    durations.append(duration)

    print("\nFile:", os.path.basename(file))
    print("Sampling Rate:", sr)
    print("Duration:", round(duration,2), "seconds")

print("\nAverage Duration:", round(np.mean(durations),2), "seconds")