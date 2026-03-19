import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# ---------------- BASIC LOSSES (UNCHANGED) ----------------
gan_loss = nn.MSELoss()
l1_loss = nn.L1Loss()


# ---------------- LAB COLOR LOSS ----------------
def rgb_to_lab(rgb):
    """
    Convert RGB tensor to LAB color space
    Input:  (B, 3, H, W) in [0,1]
    Output: (B, 3, H, W) normalized LAB
    """
    rgb = rgb.clamp(0, 1)

    r, g, b = rgb[:, 0], rgb[:, 1], rgb[:, 2]

    r = torch.where(r > 0.04045, ((r + 0.055) / 1.055) ** 2.4, r / 12.92)
    g = torch.where(g > 0.04045, ((g + 0.055) / 1.055) ** 2.4, g / 12.92)
    b = torch.where(b > 0.04045, ((b + 0.055) / 1.055) ** 2.4, b / 12.92)

    x = r * 0.4124 + g * 0.3576 + b * 0.1805
    y = r * 0.2126 + g * 0.7152 + b * 0.0722
    z = r * 0.0193 + g * 0.1192 + b * 0.9505

    x = x / 0.95047
    z = z / 1.08883

    def f(t):
        return torch.where(t > 0.008856, t ** (1 / 3), 7.787 * t + 16 / 116)

    fx, fy, fz = f(x), f(y), f(z)

    L = 116 * fy - 16
    a = 500 * (fx - fy)
    b = 200 * (fy - fz)

    # Normalize LAB
    L = L / 100.0
    a = a / 128.0
    b = b / 128.0

    return torch.stack([L, a, b], dim=1)


def lab_loss(fake_rgb, real_rgb):
    """
    L1 loss in LAB color space
    """
    return F.l1_loss(rgb_to_lab(fake_rgb), rgb_to_lab(real_rgb))


# ---------------- VGG PERCEPTUAL LOSS ----------------
_vgg = models.vgg16(pretrained=True).features[:16].eval()

for p in _vgg.parameters():
    p.requires_grad = False


def perceptual_loss(fake_rgb, real_rgb):
    """
    Perceptual loss using VGG16 feature space
    """
    fake_features = _vgg(fake_rgb)
    real_features = _vgg(real_rgb)
    return F.l1_loss(fake_features, real_features)
