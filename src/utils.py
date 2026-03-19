import os
import torch
import random
import numpy as np
import cv2

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_device():
    return "cuda" if torch.cuda.is_available() else "cpu"

def save_image(tensor, path):
    """
    tensor: (3, H, W) in range [-1, 1]
    """
    img = tensor.permute(1, 2, 0).cpu().numpy()
    img = ((img + 1) / 2 * 255).astype("uint8")
    cv2.imwrite(path, img)

def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
