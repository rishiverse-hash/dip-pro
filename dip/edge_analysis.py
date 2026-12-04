"""
Feature C: Classical Edge Detection and Contour-Based Geometric Analysis Module
Provides traditional boundary and shape inspection:
  1. Multi-operator Edge Detection (Canny, Sobel Gradients, Laplacian)
  2. Contour Extraction and Geometric Descriptors (Circularity, Solidity, Aspect Ratio, Area, Perimeter)
  3. Crop-Level Shape Inspection of YOLO Detection Bounding Boxes
"""

import cv2
import numpy as np
from .metrics import BenchmarkTimer


def to_grayscale(image):
    """Safely convert image to 8-bit single-channel grayscale."""
    if image is None or image.size == 0:
        return image
    if len(image.shape) == 3 and image.shape[2] == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    elif len(image.shape) == 3 and image.shape[2] == 1:
        return image[:, :, 0]
    return image.copy()


def detect_edges_canny(image, low_threshold=50, high_threshold=150, apply_gaussian=True, gaussian_k=(5, 5)):
    """
    Perform Canny Edge Detection with hysteresis thresholding.
    
    Steps:
      1. Grayscale conversion.
      2. 5x5 Gaussian smoothing to suppress noise.
      3. Sobel gradient magnitude and orientation.
      4. Non-maximum suppression along gradient normals.
      5. Double-threshold hysteresis (low_threshold, high_threshold).
      
    Returns:
        np.ndarray: Binary edge map (uint8, 0 or 255).
    """
    if image is None or image.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    gray = to_grayscale(image)
    if apply_gaussian:
        kw = max(1, int(gaussian_k[0]))
        kh = max(1, int(gaussian_k[1]))
        if kw % 2 == 0: kw += 1
        if kh % 2 == 0: kh += 1
        gray = cv2.GaussianBlur(gray, (kw, kh), 0)

    low_t = max(0, int(low_threshold))
    high_t = max(low_t + 1, int(high_threshold))
    return cv2.Canny(gray, low_t, high_t)


def detect_edges_sobel(image, ksize=3):
    """
    Compute Sobel Spatial Derivative Gradients.
    
    Returns:
        dict: {
            'grad_x': np.ndarray,      # Horizontal gradient
            'grad_y': np.ndarray,      # Vertical gradient
            'magnitude': np.ndarray,   # Normalized gradient magnitude [0, 255]
            'direction': np.ndarray    # Gradient angle in radians
        }
    """
    if image is None or image.size == 0:
        empty = np.zeros((1, 1), dtype=np.uint8)
        return {'grad_x': empty, 'grad_y': empty, 'magnitude': empty, 'direction': empty}

    gray = to_grayscale(image)
    k = max(1, int(ksize))
    if k % 2 == 0:
        k += 1

    # Compute 1st order derivatives using float64 to prevent overflow
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=k)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=k)

    # Gradient magnitude: M = sqrt(Gx^2 + Gy^2)
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    # Normalize to [0, 255] uint8
    max_val = magnitude.max()
    if max_val > 0:
        norm_magnitude = (magnitude / max_val * 255.0).astype(np.uint8)
    else:
        norm_magnitude = magnitude.astype(np.uint8)

    direction = np.arctan2(grad_y, grad_x)

    return {
        "grad_x": cv2.convertScaleAbs(grad_x),
        "grad_y": cv2.convertScaleAbs(grad_y),
        "magnitude": norm_magnitude,
        "direction": direction
    }


def detect_edges_laplacian(image, ksize=3):
    """
    Compute second-order derivative Laplacian operator:
        Laplacian = d2f/dx2 + d2f/dy2
        
    Useful for detecting rapid intensity changes and edge zero-crossings.
    """
    if image is None or image.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    gray = to_grayscale(image)
    # Apply light Gaussian blur prior to second derivative
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    lap = cv2.Laplacian(blurred, cv2.CV_64F, ksize=ksize)
    return cv2.convertScaleAbs(lap)


def analyze_contours(edge_map_or_mask, min_area=30, max_area=None, fill_holes=True):
    """
    Extract contours and compute classical geometric descriptors:
      - Contour Area
      - Arc Length / Perimeter
      - Bounding Rectangle (x, y, w, h)
      - Aspect Ratio (w / h)
      - Circularity / Compactness: 4 * pi * Area / Perimeter^2 (1.0 for perfect circle)
      - Solidity: Area / ConvexHullArea
      - Extent: Area / BoundingRectArea
      - Polygon approximation vertex count
      
    Args:
        edge_map_or_mask (np.ndarray): Binary edge map or segmentation mask.
        min_area (float): Minimum area threshold to filter noise.
        max_area (float): Maximum area threshold.
        fill_holes (bool): If True, fills closed edge boundaries to analyze enclosed
                           geometric regions rather than 1-pixel thin outlines.
                           
    Returns:
        list of dict: Detailed geometric records for each validated contour.
    """
    if edge_map_or_mask is None or edge_map_or_mask.size == 0:
        return []

    target_map = edge_map_or_mask.copy()

    # When analyzing thin edge maps, fill closed contour loops to measure the true enclosed shape
    if fill_holes and np.count_nonzero(target_map) > 0:
        initial_cnts, _ = cv2.findContours(target_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if initial_cnts:
            filled_canvas = np.zeros_like(target_map)
            cv2.drawContours(filled_canvas, initial_cnts, -1, 255, -1)
            target_map = filled_canvas

    contours, _ = cv2.findContours(target_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    records = []

    total_pixels = target_map.shape[0] * target_map.shape[1]
    max_a = max_area if max_area is not None else 0.95 * total_pixels

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area or area > max_a:
            continue

        perimeter = float(cv2.arcLength(cnt, closed=True))
        if perimeter <= 0.0:
            continue

        x, y, w, h = cv2.boundingRect(cnt)
        aspect_ratio = round(float(w) / float(h), 3) if h > 0 else 0.0

        # Circularity (Isoperimetric Quotient): 4 * pi * A / P^2
        circularity = round((4.0 * np.pi * area) / (perimeter ** 2), 3)

        # Convex Hull and Solidity
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = round(area / hull_area, 3) if hull_area > 0 else 0.0

        # Bounding box extent
        extent = round(area / (w * h), 3) if (w * h) > 0 else 0.0

        # Polygon approximation (Douglas-Peucker)
        epsilon = 0.02 * perimeter
        approx = cv2.approxPolyDP(cnt, epsilon, closed=True)

        records.append({
            "contour": cnt,
            "area": round(area, 1),
            "perimeter": round(perimeter, 1),
            "box": (int(x), int(y), int(x + w), int(y + h)),
            "rect": (int(x), int(y), int(w), int(h)),
            "aspect_ratio": aspect_ratio,
            "circularity": min(1.0, circularity),
            "solidity": min(1.0, solidity),
            "extent": min(1.0, extent),
            "vertices": len(approx)
        })

    # Sort largest first
    records.sort(key=lambda r: r["area"], reverse=True)
    return records


def inspect_detection_crop(frame, box, label="equipment"):
    """
    Apply edge detection and contour shape analysis to a specific YOLO detection crop.
    
    Validates crop coordinates and guards against out-of-bounds or degenerate boxes.
    Calculates:
      - Edge density (% of edge pixels inside crop)
      - Dominant contour circularity (valuable for inspecting helmet roundedness)
      - Boundary complexity
      
    Args:
        frame (np.ndarray): Full input frame.
        box (tuple): (x1, y1, x2, y2) in frame coordinates.
        label (str): Label identifier (e.g. 'helmet', 'vest').
        
    Returns:
        dict: Inspection descriptors and cropped edge visual map.
    """
    if frame is None or frame.size == 0 or not box or len(box) != 4:
        return None

    h, w = frame.shape[:2]
    x1 = max(0, min(w - 1, int(box[0])))
    y1 = max(0, min(h - 1, int(box[1])))
    x2 = max(0, min(w, int(box[2])))
    y2 = max(0, min(h, int(box[3])))

    if (x2 - x1) < 15 or (y2 - y1) < 15:
        return None  # Skip crops too small for classical geometry

    crop = frame[y1:y2, x1:x2]
    crop_area = crop.shape[0] * crop.shape[1]

    # Canny on crop
    edges = detect_edges_canny(crop, low_threshold=40, high_threshold=120)
    edge_pixels = int(np.count_nonzero(edges))
    edge_density = round((edge_pixels / crop_area) * 100.0, 2)

    # Analyze internal contours
    contours_meta = analyze_contours(edges, min_area=15)
    
    # Primary contour analysis
    primary_circularity = 0.0
    primary_solidity = 0.0
    if contours_meta:
        primary_circularity = contours_meta[0]["circularity"]
        primary_solidity = contours_meta[0]["solidity"]

    return {
        "label": label,
        "box": (x1, y1, x2, y2),
        "crop_shape": crop.shape[:2],
        "edge_density_pct": edge_density,
        "contour_count": len(contours_meta),
        "primary_circularity": primary_circularity,
        "primary_solidity": primary_solidity,
        "edges_crop": edges,
        "crop_bgr": crop
    }


def inspect_all_detections(frame, detections):
    """
    Batch inspect all helmet and vest bounding boxes from YOLO.
    
    Args:
        frame (np.ndarray): Full frame.
        detections (list): List of detected person dicts containing helmet_box / vest_box.
        
    Returns:
        dict: Summary metrics and list of individual region inspections.
    """
    inspections = []
    with BenchmarkTimer("EdgeInspection") as timer:
        for idx, person in enumerate(detections):
            # Inspect helmet if present
            if person.get("has_helmet") and person.get("helmet_box"):
                res = inspect_detection_crop(frame, person["helmet_box"], label=f"Person#{idx+1}-Helmet")
                if res:
                    inspections.append(res)
            # Inspect vest if present
            if person.get("has_vest") and person.get("vest_box"):
                res = inspect_detection_crop(frame, person["vest_box"], label=f"Person#{idx+1}-Vest")
                if res:
                    inspections.append(res)

    return {
        "inspections": inspections,
        "total_regions_inspected": len(inspections),
        "time_ms": round(timer.elapsed_ms, 2)
    }


def draw_edge_contour_overlay(frame, edge_map, contours_meta=None):
    """
    Create a clean visualization overlaying detected edge contours on the frame.
    """
    if frame is None or frame.size == 0:
        return frame

    vis = frame.copy()
    if contours_meta:
        for c in contours_meta:
            cnt = c["contour"]
            # Draw contour boundary in neon cyan
            cv2.drawContours(vis, [cnt], -1, (255, 255, 0), 1)
            # Draw tight bounding box
            x1, y1, x2, y2 = c["box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 1)

    return vis
