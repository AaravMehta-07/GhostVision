import os
import cv2
import torch
from torch.utils.data import Dataset

class ThermalRGBDataset(Dataset):
    def __init__(self, root_dir):
        self.thermal_dir = os.path.join(root_dir, "thermal")
        self.rgb_dir = os.path.join(root_dir, "rgb_enhanced")

        thermal_files = os.listdir(self.thermal_dir)
        rgb_files = os.listdir(self.rgb_dir)

        # Map basename -> filename
        thermal_map = {
            os.path.splitext(f)[0]: f for f in thermal_files
        }
        rgb_map = {
            os.path.splitext(f)[0]: f for f in rgb_files
        }

        # Keep only paired samples
        self.keys = sorted(set(thermal_map.keys()) & set(rgb_map.keys()))
        self.thermal_map = thermal_map
        self.rgb_map = rgb_map

        print(f"[Dataset] Loaded {len(self.keys)} paired samples")
        print(f"[Dataset] RGB source:", self.rgb_dir)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]

        t_path = os.path.join(self.thermal_dir, self.thermal_map[key])
        r_path = os.path.join(self.rgb_dir, self.rgb_map[key])

        thermal = cv2.imread(t_path, cv2.IMREAD_GRAYSCALE)
        rgb = cv2.imread(r_path)

        if thermal is None or rgb is None:
            return self.__getitem__((idx + 1) % len(self.keys))

        thermal = thermal / 255.0
        rgb = rgb / 255.0

        thermal = torch.tensor(thermal).unsqueeze(0).float()
        rgb = torch.tensor(rgb).permute(2, 0, 1).float()

        return thermal, rgb
