import os

dataset_path = r"C:\Users\Karthika\OneDrive\Desktop\Documents\internship-embedded\dataset final (1)"

total_files = 0
class_counts = {}

for class_name in os.listdir(dataset_path):
    class_path = os.path.join(dataset_path, class_name)

    if os.path.isdir(class_path):
        wav_files = [f for f in os.listdir(class_path) if f.endswith(".wav")]

        count = len(wav_files)

        class_counts[class_name] = count

        total_files += count

print("Total Audio Files:", total_files)

print("\nFiles in each class:\n")

for cls, count in class_counts.items():
    print(cls, ":", count)