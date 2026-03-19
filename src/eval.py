import torch
import cv2
import os
import sys

# ===== PROJECT ROOT FIX =====
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)
# ============================

from models.generator import UNetGenerator
from utils import get_device, save_image, ensure_dir

# -----------------------------
# Device
# -----------------------------
DEVICE = get_device()
print("Using device:", DEVICE)

# -----------------------------
# Paths
# -----------------------------
CHECKPOINT_PATH = os.path.join(
    PROJECT_ROOT,
    "experiments/checkpoints/generator_epoch_150.pth"
)

THERMAL_TEST_DIR = os.path.join(
    PROJECT_ROOT,
    "data/processed/test/thermal"
)

OUT_DIR = os.path.join(
    PROJECT_ROOT,
    "experiments/results"
)
ensure_dir(OUT_DIR)

# -----------------------------
# Load model
# -----------------------------
G = UNetGenerator().to(DEVICE)
G.load_state_dict(
    torch.load(CHECKPOINT_PATH, map_location=DEVICE)
)
G.eval()

print("Loaded checkpoint:", CHECKPOINT_PATH)

# -----------------------------
# Run inference
# -----------------------------
files = sorted(os.listdir(THERMAL_TEST_DIR))[:10]  # test on 10 images

for fname in files:
    thermal_path = os.path.join(THERMAL_TEST_DIR, fname)

    thermal = cv2.imread(thermal_path, cv2.IMREAD_GRAYSCALE)
    if thermal is None:
        print("Skipping unreadable file:", fname)
        continue

    thermal = cv2.resize(thermal, (256, 256))
    thermal = thermal / 255.0

    thermal = torch.tensor(thermal)\
        .unsqueeze(0)\
        .unsqueeze(0)\
        .float()\
        .to(DEVICE)

    with torch.no_grad():
        fake_rgb = G(thermal)[0]

    out_name = fname.replace(".jpeg", ".png")
    out_path = os.path.join(OUT_DIR, out_name)

    save_image(fake_rgb, out_path)

    print("Saved:", out_path)

print("Evaluation complete. Images saved.")
