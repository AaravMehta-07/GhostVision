import sys
import os

# ===== MAKE CURRENT DIRECTORY IMPORTABLE (HPC / JUPYTER SAFE) =====
sys.path.insert(0, os.getcwd())
# =================================================================

import torch
from torch.utils.data import DataLoader
from torch import optim
from tqdm import tqdm

# ================= HARD PATHS (HPC SAFE) =================
BASE_DIR = "/data/mpstme-aarav/GhostVision"
TRAIN_DATA_DIR = os.path.join(BASE_DIR, "data/processed/train")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "experiments/checkpoints")
# ========================================================

from dataset import ThermalRGBDataset
from generator import UNetGenerator
from discriminator import PatchDiscriminator
from losses import gan_loss, l1_loss, lab_loss, perceptual_loss
from utils import get_device, ensure_dir, set_seed


def main():
    # ================= TRAIN CONFIG =================
    EPOCHS = 120
    BATCH_SIZE = 8          # change to 16 only if stable
    NUM_WORKERS = 1         # IMPORTANT for cluster
    LR_G = 2e-4
    LR_D = 1e-4             # weaker discriminator
    LAMBDA_L1 = 80
    LAMBDA_LAB = 20
    LAMBDA_VGG = 5
    # ================================================

    torch.backends.cudnn.benchmark = True

    set_seed(42)
    ensure_dir(CHECKPOINT_DIR)

    DEVICE = get_device()
    print("Using device:", DEVICE)

    dataset = ThermalRGBDataset(TRAIN_DATA_DIR)

    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )

    G = UNetGenerator().to(DEVICE)
    D = PatchDiscriminator().to(DEVICE)

    opt_G = optim.Adam(G.parameters(), lr=LR_G, betas=(0.5, 0.999))
    opt_D = optim.Adam(D.parameters(), lr=LR_D, betas=(0.5, 0.999))

    step = 0

    for epoch in range(EPOCHS):
        G.train()
        D.train()

        pbar = tqdm(loader, desc=f"Epoch {epoch+1}/{EPOCHS}")

        for thermal, real_rgb in pbar:
            step += 1

            thermal = thermal.to(DEVICE, non_blocking=True)
            real_rgb = real_rgb.to(DEVICE, non_blocking=True)

            # --------------------
            # Train Discriminator (every 2 steps)
            # --------------------
            fake_rgb = G(thermal).detach()

            D_real = D(thermal, real_rgb)
            D_fake = D(thermal, fake_rgb)

            real_label = torch.ones_like(D_real) * 0.9   # label smoothing
            fake_label = torch.zeros_like(D_fake)

            loss_D = (
                gan_loss(D_real, real_label) +
                gan_loss(D_fake, fake_label)
            ) * 0.5

            if step % 2 == 0:
                opt_D.zero_grad(set_to_none=True)
                loss_D.backward()
                opt_D.step()

            # ----------------
            # Train Generator
            # ----------------
            fake_rgb = G(thermal)
            D_fake = D(thermal, fake_rgb)

            loss_G = (
                gan_loss(D_fake, torch.ones_like(D_fake)) +
                LAMBDA_L1 * l1_loss(fake_rgb, real_rgb) +
                LAMBDA_LAB * lab_loss(fake_rgb, real_rgb) +
                LAMBDA_VGG * perceptual_loss(fake_rgb, real_rgb)
            )

            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_G.step()

            pbar.set_postfix(
                G=f"{loss_G.item():.3f}",
                D=f"{loss_D.item():.3f}"
            )

        torch.save(
            G.state_dict(),
            os.path.join(CHECKPOINT_DIR, f"generator_epoch_{epoch+1}.pth")
        )

    print("Training complete.")


if __name__ == "__main__":
    main()
