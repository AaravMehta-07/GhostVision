import os

THERMAL_DIR = "data/processed/train/thermal"
RGB_DIR = "data/processed/train/rgb_enhanced"

thermal_files = sorted([f for f in os.listdir(THERMAL_DIR) if f.startswith("OSU_")])
rgb_files = sorted([f for f in os.listdir(RGB_DIR) if f.startswith("OSU_")])

def frame_id(fname):
    # OSU_1A_00001.bmp -> 1
    return int(fname.split("_")[2].split(".")[0])

thermal_map = {frame_id(f): f for f in thermal_files}
rgb_map = {frame_id(f): f for f in rgb_files}

pairs = []

# thermal frame = rgb frame + 1
for rgb_frame, rgb_name in rgb_map.items():
    thermal_frame = rgb_frame + 1
    if thermal_frame in thermal_map:
        pairs.append((thermal_map[thermal_frame], rgb_name))

print(f"Matched {len(pairs)} OSU offset pairs")

# Start numbering safely after FLIR
counter = 9000

for t_name, r_name in pairs:
    new_name = f"OSU_{counter}.bmp"
    counter += 1

    os.rename(
        os.path.join(THERMAL_DIR, t_name),
        os.path.join(THERMAL_DIR, new_name)
    )
    os.rename(
        os.path.join(RGB_DIR, r_name),
        os.path.join(RGB_DIR, new_name)
    )

print("✅ Offset pairing fixed and renamed successfully.")
