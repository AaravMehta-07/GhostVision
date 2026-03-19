import cv2
import matplotlib.pyplot as plt
import os
import numpy as np

t_path = os.path.join(
    "data/processed/train/thermal",
    sorted(os.listdir("data/processed/train/thermal"))[0]
)
r_path = os.path.join(
    "data/processed/train/rgb",
    sorted(os.listdir("data/processed/train/rgb"))[0]
)

thermal = cv2.imread(t_path, cv2.IMREAD_GRAYSCALE)
rgb = cv2.imread(r_path)

# Normalize for display ONLY
thermal_disp = cv2.normalize(thermal, None, 0, 255, cv2.NORM_MINMAX)
rgb_disp = cv2.normalize(rgb, None, 0, 255, cv2.NORM_MINMAX)

plt.figure(figsize=(8,4))
plt.subplot(1,2,1)
plt.title("Thermal")
plt.imshow(thermal_disp, cmap="gray")
plt.axis("off")

plt.subplot(1,2,2)
plt.title("RGB (normalized for display)")
plt.imshow(rgb_disp[:,:,::-1])
plt.axis("off")

plt.tight_layout()
plt.show()
