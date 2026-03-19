import os
import shutil

BASE_DIR = r"C:\Aarav\Code\GhostVision\data\raw\osu_temp"
TEMP_EXTRACT = os.path.join(BASE_DIR, "temp_extract")
THERMAL_OUT = os.path.join(BASE_DIR, "thermal_raw")
RGB_OUT = os.path.join(BASE_DIR, "rgb_raw")

os.makedirs(THERMAL_OUT, exist_ok=True)
os.makedirs(RGB_OUT, exist_ok=True)

def is_image(fname):
    return fname.lower().endswith((".bmp", ".png", ".jpg", ".jpeg"))

for folder in sorted(os.listdir(TEMP_EXTRACT)):
    folder_path = os.path.join(TEMP_EXTRACT, folder)

    if not os.path.isdir(folder_path):
        continue

    seq = folder.upper()  # e.g. "1A", "2B"

    if not (seq.endswith("A") or seq.endswith("B")):
        print(f"[SKIP] Unknown folder: {folder}")
        continue

    is_thermal = seq.endswith("A")
    out_dir = THERMAL_OUT if is_thermal else RGB_OUT

    print(f"[PROCESSING] {seq} → {'thermal' if is_thermal else 'rgb'}")

    for fname in sorted(os.listdir(folder_path)):
        if not is_image(fname):
            continue

        src = os.path.join(folder_path, fname)

        base_num = fname.split("_")[-1].split(".")[0]  # 0001
        new_name = f"OSU_{seq}_{base_num}.bmp"

        dst = os.path.join(out_dir, new_name)

        if os.path.exists(dst):
            print(f"[SKIP] Exists: {new_name}")
            continue

        shutil.copy2(src, dst)

print("\n✅ OSU dataset renaming and sorting completed successfully.")
