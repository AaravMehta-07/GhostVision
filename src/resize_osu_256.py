import os
import cv2
from tqdm import tqdm

BASE_DIR = r"C:\Aarav\Code\GhostVision\data\raw\osu_temp"

THERMAL_IN = os.path.join(BASE_DIR, "thermal_raw")
RGB_IN = os.path.join(BASE_DIR, "rgb_raw")

THERMAL_OUT = os.path.join(BASE_DIR, "thermal_256")
RGB_OUT = os.path.join(BASE_DIR, "rgb_256")

os.makedirs(THERMAL_OUT, exist_ok=True)
os.makedirs(RGB_OUT, exist_ok=True)

IMG_SIZE = 256

def resize_folder(input_dir, output_dir, mode):
    files = sorted(os.listdir(input_dir))
    print(f"\n[INFO] Resizing {len(files)} images → {output_dir}")

    for fname in tqdm(files):
        in_path = os.path.join(input_dir, fname)
        out_path = os.path.join(output_dir, fname)

        img = cv2.imread(in_path, mode)
        if img is None:
            continue

        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(out_path, img)

# Thermal (grayscale)
resize_folder(THERMAL_IN, THERMAL_OUT, cv2.IMREAD_GRAYSCALE)

# RGB (color)
resize_folder(RGB_IN, RGB_OUT, cv2.IMREAD_COLOR)

print("\n✅ OSU dataset resized to 256×256 successfully.")
