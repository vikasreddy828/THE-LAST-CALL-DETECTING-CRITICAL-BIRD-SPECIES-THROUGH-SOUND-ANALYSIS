import os, csv, random

DATA_DIR = "data/train"
VAL_RATIO = 0.2   # 20% validation

def is_audio(fn):
    return fn.lower().endswith((".wav", ".mp3", ".flac", ".ogg", ".m4a"))

train_rows = []
val_rows = []

for folder in os.listdir(DATA_DIR):
    class_dir = os.path.join(DATA_DIR, folder)
    if not os.path.isdir(class_dir):
        continue

    # normalize label
    label = folder.replace(" ", "_")

    audio_files = [f for f in os.listdir(class_dir) if is_audio(f)]
    audio_paths = [f"train/{folder}/{f}" for f in audio_files]

    random.shuffle(audio_paths)

    val_count = max(1, int(len(audio_paths) * VAL_RATIO))
    val_files = audio_paths[:val_count]
    train_files = audio_paths[val_count:]

    for f in train_files:
        train_rows.append([f, label])

    for f in val_files:
        val_rows.append([f, label])

# write train.csv
with open("data/train.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["audio_path", "labels"])
    w.writerows(train_rows)

# write val.csv
with open("data/val.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["audio_path", "labels"])
    w.writerows(val_rows)

print("CSV files created successfully.")
print(f"Train rows: {len(train_rows)}")
print(f"Val rows: {len(val_rows)}")
