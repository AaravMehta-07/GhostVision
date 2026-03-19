import os
import cv2
from tqdm import tqdm
import numpy as np

BASE_DIR = r"C:\Aarav\Code\GhostVision\data\raw\osu_temp"

RGB_IN = os.path.join(BASE_DIR, "rgb_256")
RGB_OUT = os.path.join(BASE_DIR, "rgb_enhanced")

os.makedirs(RGB_OUT, exist_ok=True)

clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

def enhance_rgb(img):
    # Convert to LAB
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # Apply CLAHE on lightness
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # Convert to HSV for gentle saturation boost
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    s *= 1.15  # gentle saturation boost
    s = np.clip(s, 0, 255)

    hsv = cv2.merge([h, s, v])
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return img

files = sorted(os.listdir(RGB_IN))
print(f"[INFO] Enhancing {len(files)} RGB images")

for fname in tqdm(files):
    in_path = os.path.join(RGB_IN, fname)
    out_path = os.path.join(RGB_OUT, fname)

    img = cv2.imread(in_path)
    if img is None:
        continue

    enhanced = enhance_rgb(img)
    cv2.imwrite(out_path, enhanced)

print("\n✅ RGB enhancement completed successfully.")
