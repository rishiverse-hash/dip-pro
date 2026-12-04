"""
Digital Image Processing Quantitative Metrics Module
Provides objective measurements for image quality, spatial overlap, and execution time.
"""

import time
import cv2
import numpy as np


class BenchmarkTimer:
    """Context manager to measure execution time in milliseconds."""
    def __init__(self, name="Operation"):
        self.name = name
        self.elapsed_ms = 0.0
        self._start_time = None

    def __enter__(self):
        self._start_time = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.elapsed_ms = (time.perf_counter() - self._start_time) * 1000.0


def calculate_brightness(image):
    """
    Compute mean and standard deviation of image luminance.
    
    For BGR images, luminance is extracted from the L* channel of CIELAB color space.
    For grayscale images, pixel intensities are used directly.
    
    Returns:
        dict: {'mean': float, 'std': float} or defaults on empty input.
    """
    if image is None or image.size == 0:
        return {'mean': 0.0, 'std': 0.0}

    if len(image.shape) == 3 and image.shape[2] == 3:
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel = lab[:, :, 0]
    elif len(image.shape) == 2:
        l_channel = image
    else:
        l_channel = image[:, :, 0]

    mean_val = float(np.mean(l_channel))
    std_val = float(np.std(l_channel))
    return {'mean': round(mean_val, 2), 'std': round(std_val, 2)}


def calculate_contrast(image):
    """
    Compute Root-Mean-Square (RMS) contrast of the image.
    
    RMS contrast is defined as the standard deviation of pixel intensities:
        C_rms = sqrt( 1/N * sum((I_i - I_mean)^2) )
    
    Returns:
        float: RMS contrast value (0 to ~127).
    """
    if image is None or image.size == 0:
        return 0.0

    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    return round(float(np.std(gray)), 2)


def calculate_entropy(image):
    """
    Compute Shannon entropy of the image intensity distribution:
        H = - sum( p(i) * log2(p(i) + eps) )
    where p(i) is the normalized histogram probability for intensity level i in [0, 255].
    
    Measures the average information content / texture complexity in bits per pixel.
    Note: Higher entropy does not necessarily mean higher visual quality (e.g. noise increases entropy).
    
    Returns:
        float: Entropy in bits (0.0 to 8.0).
    """
    if image is None or image.size == 0:
        return 0.0

    if len(image.shape) == 3 and image.shape[2] == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    hist = hist.astype(np.float64)
    total_pixels = hist.sum()

    if total_pixels == 0:
        return 0.0

    prob = hist / total_pixels
    # Filter out zero probabilities to avoid log2(0)
    non_zero = prob[prob > 0]
    entropy = -np.sum(non_zero * np.log2(non_zero))
    return round(float(entropy), 3)


def compute_image_quality_report(image):
    """
    Generate a consolidated quantitative DIP quality report for an image.
    
    Returns:
        dict: Brightness stats, RMS contrast, and Shannon entropy.
    """
    if image is None or image.size == 0:
        return {"brightness_mean": 0.0, "brightness_std": 0.0, "contrast_rms": 0.0, "entropy": 0.0}

    b_stats = calculate_brightness(image)
    return {
        "brightness_mean": b_stats["mean"],
        "brightness_std": b_stats["std"],
        "contrast_rms": calculate_contrast(image),
        "entropy": calculate_entropy(image)
    }


def compute_iou(box_a, box_b):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    Boxes format: (x1, y1, x2, y2)
    
    IoU = Area(Intersection) / Area(Union)
    
    Returns:
        float: IoU value in [0.0, 1.0].
    """
    if not box_a or not box_b or len(box_a) != 4 or len(box_b) != 4:
        return 0.0

    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    # Ensure valid coordinates
    if ax2 <= ax1 or ay2 <= ay1 or bx2 <= bx1 or by2 <= by1:
        return 0.0

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0

    return round(float(inter_area / union_area), 4)


def compute_mask_metrics(pred_mask, gt_mask):
    """
    Compute pixel-level segmentation evaluation metrics against ground truth:
      - Intersection over Union (IoU) / Jaccard Index
      - Dice Coefficient / F1-Score
      - Pixel Precision & Recall
      
    Args:
        pred_mask (np.ndarray): Binary prediction mask (0 or >0).
        gt_mask (np.ndarray): Binary ground truth mask (0 or >0).
        
    Returns:
        dict: {'iou': float, 'dice': float, 'precision': float, 'recall': float, 'f1': float}
    """
    if pred_mask is None or gt_mask is None or pred_mask.size == 0 or gt_mask.size == 0:
        return {'iou': 0.0, 'dice': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

    p = (pred_mask > 0).astype(np.uint8)
    g = (gt_mask > 0).astype(np.uint8)

    intersection = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    pred_sum = p.sum()
    gt_sum = g.sum()

    iou = float(intersection / union) if union > 0 else 1.0 if pred_sum == 0 and gt_sum == 0 else 0.0
    dice = float(2 * intersection / (pred_sum + gt_sum)) if (pred_sum + gt_sum) > 0 else 1.0 if pred_sum == 0 and gt_sum == 0 else 0.0
    precision = float(intersection / pred_sum) if pred_sum > 0 else 0.0
    recall = float(intersection / gt_sum) if gt_sum > 0 else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    return {
        'iou': round(iou, 4),
        'dice': round(dice, 4),
        'precision': round(precision, 4),
        'recall': round(recall, 4),
        'f1': round(f1, 4)
    }
