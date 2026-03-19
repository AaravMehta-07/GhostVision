import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr

def compute_ssim(img1, img2):
    """
    img1, img2: numpy arrays in range [0, 1], shape (H, W, 3)
    """
    return ssim(img1, img2, channel_axis=-1, data_range=1.0)

def compute_psnr(img1, img2):
    return psnr(img1, img2, data_range=1.0)
