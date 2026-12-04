"""
DIP Multi-Panel Visualization Helper Module
Creates synchronized side-by-side and multi-stage comparative grids for DIP demonstrations.
"""

import cv2
import numpy as np


def ensure_bgr(img):
    """Ensure an image is in 3-channel BGR format for stacking."""
    if img is None:
        return None
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif len(img.shape) == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2BGR)
    return img.copy()


def add_banner(img, title, subtitle=None, bg_color=(25, 25, 25), text_color=(255, 255, 255)):
    """Add a clean, styled header banner to an image panel."""
    h, w = img.shape[:2]
    banner_h = 42 if subtitle else 32
    banner = np.full((banner_h, w, 3), bg_color, dtype=np.uint8)
    
    cv2.putText(banner, title, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 2)
    if subtitle:
        cv2.putText(banner, subtitle, (10, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    return np.vstack([banner, img])


def create_dip_comparison_grid(original, enhanced=None, segmented=None, edges=None, target_size=(640, 480)):
    """
    Assemble a synchronized 2x2 or 1x3 multi-stage DIP demonstration grid.
    
    Panels:
      - Panel 1: Original Image / Baseline YOLO
      - Panel 2: Classical Image Enhancement (CLAHE / Gamma)
      - Panel 3: Classical Color Segmentation (HSV + Morphology)
      - Panel 4: Classical Edge & Contour Analysis (Canny / Sobel)
      
    Returns:
        np.ndarray: Combined visualization image.
    """
    panels = []
    w, h = target_size

    # 1. Original
    p1 = cv2.resize(ensure_bgr(original), (w, h))
    panels.append(add_banner(p1, "1. Input / Baseline Frame", "Original capture"))

    # 2. Enhanced
    if enhanced is not None:
        p2 = cv2.resize(ensure_bgr(enhanced), (w, h))
        panels.append(add_banner(p2, "2. DIP Feature A: Enhancement", "CLAHE (LAB) + Gamma LUT"))
    else:
        dummy = np.full((h, w, 3), 30, dtype=np.uint8)
        panels.append(add_banner(dummy, "2. Enhancement Disabled"))

    # 3. Segmented
    if segmented is not None:
        p3 = cv2.resize(ensure_bgr(segmented), (w, h))
        panels.append(add_banner(p3, "3. DIP Feature B: Vest Segmentation", "HSV Mask + Morphology"))
    else:
        dummy = np.full((h, w, 3), 30, dtype=np.uint8)
        panels.append(add_banner(dummy, "3. Segmentation Disabled"))

    # 4. Edges
    if edges is not None:
        p4 = cv2.resize(ensure_bgr(edges), (w, h))
        panels.append(add_banner(p4, "4. DIP Feature C: Edge & Contour", "Canny / Sobel Gradients"))
    else:
        dummy = np.full((h, w, 3), 30, dtype=np.uint8)
        panels.append(add_banner(dummy, "4. Edge Analysis Disabled"))

    # Stack into 2x2 grid
    top_row = np.hstack([panels[0], panels[1]])
    bottom_row = np.hstack([panels[2], panels[3]])
    return np.vstack([top_row, bottom_row])
