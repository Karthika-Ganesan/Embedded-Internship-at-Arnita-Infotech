import os
import librosa
import librosa.display
import matplotlib.pyplot as plt

dataset_path = r"C:\Users\Karthika\OneDrive\Desktop\Documents\internship-embedded\dataset final (1)"

audio_files = []

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        if file.endswith(".wav"):
            audio_files.append(os.path.join(root, file))

print("Total audio files:", len(audio_files))

# Load first audio file
signal, sr = librosa.load(audio_files[0], sr=None)

print("Sampling Rate:", sr)

# Draw waveform
plt.figure(figsize=(10,4))
librosa.display.waveshow(signal, sr=sr)

plt.title("Baby Cry Waveform")
plt.xlabel("Time")
plt.ylabel("Amplitude")

plt.show()
import numpy as np

D = librosa.amplitude_to_db(
    np.abs(librosa.stft(signal)),
    ref=np.max
)

plt.figure(figsize=(10,4))

librosa.display.specshow(
    D,
    sr=sr,
    x_axis='time',
    y_axis='hz'
)

plt.colorbar(format='%+2.0f dB')
plt.title("Baby Cry Spectrogram")

plt.show()