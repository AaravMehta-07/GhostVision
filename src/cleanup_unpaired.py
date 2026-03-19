import os

THERMAL_DIR = "data/processed/train/thermal"
RGB_DIR = "data/processed/train/rgb_enhanced"

thermal_files = set(os.listdir(THERMAL_DIR))
rgb_files = set(os.listdir(RGB_DIR))

# Files that have no pair
thermal_only = thermal_files - rgb_files
rgb_only = rgb_files - thermal_files

print(f"Thermal-only files to delete: {len(thermal_only)}")
print(f"RGB-only files to delete: {len(rgb_only)}")

# Delete thermal-only
for f in thermal_only:
    os.remove(os.path.join(THERMAL_DIR, f))

# Delete rgb-only
for f in rgb_only:
    os.remove(os.path.join(RGB_DIR, f))

print("✅ Cleanup complete. Unpaired files removed.")
