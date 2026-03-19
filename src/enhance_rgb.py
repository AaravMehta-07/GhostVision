import cv2
import os
import numpy as np
from tqdm import tqdm

# ================= PATHS =================
SRC_RGB = "data/processed/train/rgb"
DST_RGB = "data/processed/train/rgb_enhanced"
# =========================================

os.makedirs(DST_RGB, exist_ok=True)

# CLAHE parameters (SAFE + STANDARD)
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_GRID = (8, 8)

# Mild saturation boost (NOT aggressive)
SATURATION_SCALE = 1.1

clahe = cv2.createCLAHE(
    clipLimit=CLAHE_CLIP_LIMIT,
    tileGridSize=CLAHE_TILE_GRID
)

for fname in tqdm(os.listdir(SRC_RGB), desc="Enhancing RGB with CLAHE"):
    src_path = os.path.join(SRC_RGB, fname)
    dst_path = os.path.join(DST_RGB, fname)

    img = cv2.imread(src_path)
    if img is None:
        continue

    # -------------------------------
    # 1. Convert to LAB color space
    # -------------------------------
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    # -------------------------------
    # 2. Apply CLAHE on luminance
    # -------------------------------
    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))
    img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    # -------------------------------
    # 3. Mild saturation boost (HSV)
    # -------------------------------
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    h, s, v = cv2.split(hsv)

    s *= SATURATION_SCALE
    s = np.clip(s, 0, 255)

    hsv = cv2.merge((h, s, v))
    img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    # -------------------------------
    # 4. Save enhanced image
    # -------------------------------
    cv2.imwrite(dst_path, img)

print("CLAHE-based RGB enhancement completed.")
