import os
import cv2
import random
from tqdm import tqdm

# ===== PROJECT ROOT FIX =====
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# ============================

RAW_THERMAL = os.path.join(PROJECT_ROOT, "data/raw/thermal")
RAW_RGB = os.path.join(PROJECT_ROOT, "data/raw/rgb")
OUT_BASE = os.path.join(PROJECT_ROOT, "data/processed")

IMG_SIZE = 256
SPLIT = {"train": 0.7, "val": 0.15, "test": 0.15}

files = sorted(os.listdir(RAW_THERMAL))
random.shuffle(files)

n = len(files)
train_end = int(SPLIT["train"] * n)
val_end = train_end + int(SPLIT["val"] * n)

splits = {
    "train": files[:train_end],
    "val": files[train_end:val_end],
    "test": files[val_end:]
}

for split, split_files in splits.items():
    for sub in ["thermal", "rgb"]:
        os.makedirs(os.path.join(OUT_BASE, split, sub), exist_ok=True)

    for fname in tqdm(split_files, desc=f"Processing {split}"):

        t_path = os.path.join(RAW_THERMAL, fname)
        r_path = os.path.join(RAW_RGB, fname.replace(".jpeg", ".jpg"))

        if not os.path.exists(r_path):
            continue

        thermal = cv2.imread(t_path, cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(r_path)

        if thermal is None or rgb is None:
            continue

        thermal = cv2.resize(thermal, (IMG_SIZE, IMG_SIZE))
        rgb = cv2.resize(rgb, (IMG_SIZE, IMG_SIZE))

        cv2.imwrite(
            os.path.join(OUT_BASE, split, "thermal", fname),
            thermal
        )
        cv2.imwrite(
            os.path.join(OUT_BASE, split, "rgb", fname),
            rgb
        )

print("Dataset preparation completed successfully.")
