"""
Feature A: Classical Digital Image Enhancement Module
Provides classical DIP techniques for improving visual clarity under adverse lighting conditions:
  1. Contrast Limited Adaptive Histogram Equalization (CLAHE in LAB color space)
  2. Gamma Correction (LUT-based non-linear tone mapping)
  3. Gaussian Noise Filtering (Spatial linear convolution)
  4. Median Noise Filtering (Non-linear rank-order filter for salt-and-pepper noise)
"""

import cv2
import numpy as np
from .metrics import BenchmarkTimer, compute_image_quality_report


def apply_clahe(image, clip_limit=2.5, tile_grid_size=(8, 8)):
    """
    Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
    
    For 3-channel color images:
      - Converts BGR to CIELAB color space.
      - Applies CLAHE strictly to the Lightness (L*) channel to prevent chromatic artifacts.
      - Recombines with unchanged a* and b* channels and converts back to BGR.
      
    For single-channel grayscale images:
      - Applies CLAHE directly to the luminance matrix.
      
    Args:
        image (np.ndarray): Input BGR or Grayscale image (uint8).
        clip_limit (float): Threshold for contrast limiting (typical: 2.0 - 4.0).
        tile_grid_size (tuple): Grid size for local histogram equalization (M, N).
        
    Returns:
        np.ndarray: Enhanced image with identical shape and uint8 dtype.
    """
    if image is None or image.size == 0:
        return image

    # Validate parameters
    clip_limit = max(0.1, float(clip_limit))
    tile_w = max(1, int(tile_grid_size[0]))
    tile_h = max(1, int(tile_grid_size[1]))
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_w, tile_h))

    if len(image.shape) == 3 and image.shape[2] == 3:
        # Working on a separate copy to prevent in-place mutation
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)
        enhanced_l = clahe.apply(l_channel)
        enhanced_lab = cv2.merge((enhanced_l, a_channel, b_channel))
        return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
    elif len(image.shape) == 2:
        return clahe.apply(image)
    else:
        return image.copy()


def apply_gamma_correction(image, gamma=0.6):
    """
    Apply non-linear power-law gamma correction using a 256-element Look-Up Table (LUT).
    
    Formula:
        I_out = 255 * (I_in / 255) ** gamma
        
    - gamma < 1.0 (e.g. 0.5 - 0.7): Brightens dark and underexposed regions.
    - gamma = 1.0: Identity mapping (unchanged).
    - gamma > 1.0 (e.g. 1.5 - 2.0): Darkens overexposed regions, enhancing contrast in highlights.
    
    Args:
        image (np.ndarray): Input image (uint8).
        gamma (float): Power-law exponent. Must be > 0.
        
    Returns:
        np.ndarray: Tone-mapped image with identical dtype without mutating input.
    """
    if image is None or image.size == 0:
        return image

    gamma = max(0.01, float(gamma))
    inv_gamma = gamma

    # Build 256-entry lookup table for O(1) pixel transformation
    table = np.array([
        np.clip(pow(i / 255.0, inv_gamma) * 255.0, 0, 255)
        for i in range(256)
    ], dtype=np.uint8)

    return cv2.LUT(image, table)


def apply_gaussian_filter(image, kernel_size=(5, 5), sigma_x=0.0):
    """
    Apply 2D Gaussian spatial smoothing filter for reducing high-frequency Gaussian noise.
    
    Args:
        image (np.ndarray): Input image.
        kernel_size (tuple): Odd integers (width, height), e.g. (3, 3), (5, 5), (7, 7).
        sigma_x (float): Standard deviation in X. 0.0 calculates automatically from kernel size.
        
    Returns:
        np.ndarray: Filtered image.
    """
    if image is None or image.size == 0:
        return image

    # Ensure kernel dimensions are odd and positive
    kw = max(1, int(kernel_size[0]))
    kh = max(1, int(kernel_size[1]))
    if kw % 2 == 0:
        kw += 1
    if kh % 2 == 0:
        kh += 1

    return cv2.GaussianBlur(image, (kw, kh), sigma_x)


def apply_median_filter(image, kernel_size=5):
    """
    Apply Median rank-order filter for suppressing salt-and-pepper (impulse) noise
    while preserving edge boundaries better than linear Gaussian filtering.
    
    Args:
        image (np.ndarray): Input image.
        kernel_size (int): Odd integer >= 3 (e.g. 3, 5, 7).
        
    Returns:
        np.ndarray: Denoised image.
    """
    if image is None or image.size == 0:
        return image

    k = max(1, int(kernel_size))
    if k % 2 == 0:
        k += 1
    if k < 3:
        return image.copy()

    return cv2.medianBlur(image, k)


def enhance_image(image, method="clahe", **kwargs):
    """
    Unified entry point for classical image enhancement.
    
    Supported methods:
      - 'none' / 'original': Returns copy of input unchanged.
      - 'clahe': Applies CLAHE on L* channel. kwargs: clip_limit, tile_grid_size.
      - 'gamma': Applies Gamma correction. kwargs: gamma.
      - 'gaussian': Applies Gaussian blur. kwargs: kernel_size, sigma_x.
      - 'median': Applies Median filter. kwargs: kernel_size.
      - 'combined': Applies sequential pipeline (e.g. gamma -> clahe -> gaussian).
      
    Returns:
        tuple: (enhanced_image, execution_time_ms)
    """
    if image is None or image.size == 0:
        return image, 0.0

    method = str(method).lower().strip()

    with BenchmarkTimer(f"Enhancement-{method}") as timer:
        if method in ("none", "original", ""):
            output = image.copy()
        elif method == "clahe":
            clip = kwargs.get("clip_limit", 2.5)
            grid = kwargs.get("tile_grid_size", (8, 8))
            output = apply_clahe(image, clip_limit=clip, tile_grid_size=grid)
        elif method == "gamma":
            gamma = kwargs.get("gamma", 0.6)
            output = apply_gamma_correction(image, gamma=gamma)
        elif method == "gaussian":
            k_size = kwargs.get("kernel_size", (5, 5))
            sigma = kwargs.get("sigma_x", 0.0)
            output = apply_gaussian_filter(image, kernel_size=k_size, sigma_x=sigma)
        elif method == "median":
            k_size = kwargs.get("kernel_size", 5)
            output = apply_median_filter(image, kernel_size=k_size)
        elif method == "combined":
            # Default combined order: Gamma brightening -> CLAHE contrast boost -> light Gaussian denoise
            gamma = kwargs.get("gamma", 0.7)
            clip = kwargs.get("clip_limit", 2.0)
            k_size = kwargs.get("kernel_size", (3, 3))
            
            step1 = apply_gamma_correction(image, gamma=gamma)
            step2 = apply_clahe(step1, clip_limit=clip, tile_grid_size=(8, 8))
            output = apply_gaussian_filter(step2, kernel_size=k_size, sigma_x=0.0)
        else:
            output = image.copy()

    return output, timer.elapsed_ms


def compare_enhancements(image, gamma=0.6, clahe_clip=2.5, gaussian_k=(5, 5), median_k=5):
    """
    Compute and compare all 4 enhancement methods alongside the original image.
    
    Returns:
        dict: {
            method_name: {
                'image': np.ndarray,
                'time_ms': float,
                'metrics': dict (brightness, contrast, entropy)
            }
        }
    """
    if image is None or image.size == 0:
        return {}

    results = {}
    
    # 1. Original
    results["original"] = {
        "image": image.copy(),
        "time_ms": 0.0,
        "metrics": compute_image_quality_report(image)
    }

    # 2. CLAHE
    img_clahe, t_clahe = enhance_image(image, method="clahe", clip_limit=clahe_clip)
    results["clahe"] = {
        "image": img_clahe,
        "time_ms": round(t_clahe, 2),
        "metrics": compute_image_quality_report(img_clahe)
    }

    # 3. Gamma
    img_gamma, t_gamma = enhance_image(image, method="gamma", gamma=gamma)
    results["gamma"] = {
        "image": img_gamma,
        "time_ms": round(t_gamma, 2),
        "metrics": compute_image_quality_report(img_gamma)
    }

    # 4. Gaussian
    img_gauss, t_gauss = enhance_image(image, method="gaussian", kernel_size=gaussian_k)
    results["gaussian"] = {
        "image": img_gauss,
        "time_ms": round(t_gauss, 2),
        "metrics": compute_image_quality_report(img_gauss)
    }

    # 5. Median
    img_med, t_med = enhance_image(image, method="median", kernel_size=median_k)
    results["median"] = {
        "image": img_med,
        "time_ms": round(t_med, 2),
        "metrics": compute_image_quality_report(img_med)
    }

    # 6. Combined
    img_comb, t_comb = enhance_image(image, method="combined", gamma=gamma, clip_limit=clahe_clip, kernel_size=(3, 3))
    results["combined"] = {
        "image": img_comb,
        "time_ms": round(t_comb, 2),
        "metrics": compute_image_quality_report(img_comb)
    }

    return results
