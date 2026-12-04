"""
Feature B: Classical Color-Based Safety Vest Segmentation Module
Uses traditional DIP techniques (Color Space Transformation, Multi-interval Thresholding,
Morphological Filtering, Connected Components, and Spatial Overlap Matching) to identify
and evaluate candidate safety-vest regions alongside YOLO detections.
"""

import cv2
import numpy as np
from .metrics import BenchmarkTimer, compute_iou


class VestColorSegmenter:
    """
    Classical Color-Based Safety Vest Segmenter.
    
    Why HSV Color Space?
      Unlike RGB where color tone and intensity are entangled across R, G, and B,
      the HSV representation separates:
        - Hue (H, [0, 179] in OpenCV): Pure spectral color independent of brightness.
        - Saturation (S, [0, 255]): Color purity/vibrancy.
        - Value (V, [0, 255]): Luminance/brightness.
      This allows isolating safety vests (which are specifically manufactured to possess
      vibrant, high-saturation fluorescence) across varying lighting conditions.
    """

    # Default calibrated HSV ranges for standard industrial safety vests
    COLOR_PRESETS = {
        # Fluorescent High-Visibility Yellow / Yellow-Green (EN ISO 20471 Class)
        "yellow": [
            {"lower": np.array([20, 75, 75], dtype=np.uint8), "upper": np.array([42, 255, 255], dtype=np.uint8)}
        ],
        # High-Visibility Fluorescent Orange (Dayglow Orange)
        # Note: In HSV, orange hues sit between 5 and 20; red/orange boundary wraps around 0-5 and 170-179
        "orange": [
            {"lower": np.array([5, 110, 80], dtype=np.uint8), "upper": np.array([18, 255, 255], dtype=np.uint8)},
            {"lower": np.array([170, 110, 80], dtype=np.uint8), "upper": np.array([179, 255, 255], dtype=np.uint8)}
        ],
        # Combined safety color gamut (detects both fluorescent yellow/green and orange vests)
        "all": [
            {"lower": np.array([20, 75, 75], dtype=np.uint8), "upper": np.array([42, 255, 255], dtype=np.uint8)},
            {"lower": np.array([5, 110, 80], dtype=np.uint8), "upper": np.array([18, 255, 255], dtype=np.uint8)},
            {"lower": np.array([170, 110, 80], dtype=np.uint8), "upper": np.array([179, 255, 255], dtype=np.uint8)}
        ]
    }

    def __init__(self, color_preset="all", morph_kernel_size=5, min_area=350, max_area=None):
        self.color_preset = color_preset
        self.morph_kernel_size = morph_kernel_size
        self.min_area = min_area
        self.max_area = max_area

    def create_color_mask(self, hsv_image, color_preset=None, custom_ranges=None):
        """
        Threshold the HSV image using configured color intervals.
        Supports union of multiple intervals (e.g. orange wrapping hue boundaries).
        """
        if hsv_image is None or hsv_image.size == 0:
            return np.zeros((1, 1), dtype=np.uint8)

        ranges = custom_ranges
        if ranges is None:
            preset_key = (color_preset or self.color_preset).lower()
            ranges = self.COLOR_PRESETS.get(preset_key, self.COLOR_PRESETS["all"])

        mask = np.zeros(hsv_image.shape[:2], dtype=np.uint8)
        for interval in ranges:
            interval_mask = cv2.inRange(hsv_image, interval["lower"], interval["upper"])
            mask = cv2.bitwise_or(mask, interval_mask)

        return mask

    def apply_morphology(self, mask, kernel_size=None, kernel_shape=cv2.MORPH_ELLIPSE):
        """
        Apply mathematical morphological operators to clean raw threshold masks:
          1. Opening (Erosion followed by Dilation):
             Eliminates isolated speckle noise, thin filaments, and small background artifacts.
          2. Closing (Dilation followed by Erosion):
             Bridges narrow gaps, joins broken vest segments (e.g. separated by reflective strips),
             and fills internal holes.
        """
        if mask is None or mask.size == 0:
            return mask

        k_size = kernel_size or self.morph_kernel_size
        k_size = max(1, int(k_size))
        if k_size % 2 == 0:
            k_size += 1

        kernel = cv2.getStructuringElement(kernel_shape, (k_size, k_size))
        
        # Opening: removes salt/speckle noise
        opened = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        # Closing: bridges gaps across reflective silver stripes and fills holes
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel, iterations=2)
        return closed

    def extract_candidate_regions(self, morph_mask, min_area=None, max_area=None):
        """
        Extract connected components and contour candidates from the cleaned mask.
        
        Returns:
            list of dict: Candidate vest regions with bounding boxes, area, and shape features.
        """
        if morph_mask is None or morph_mask.size == 0 or np.count_nonzero(morph_mask) == 0:
            return []

        min_a = min_area if min_area is not None else self.min_area
        max_a = max_area if max_area is not None else self.max_area

        # Find external contours
        contours, _ = cv2.findContours(morph_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []

        total_frame_area = morph_mask.shape[0] * morph_mask.shape[1]
        default_max_area = 0.85 * total_frame_area if max_a is None else max_a

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_a or area > default_max_area:
                continue

            x, y, w, h = cv2.boundingRect(cnt)
            aspect_ratio = round(float(w) / float(h), 3) if h > 0 else 0.0

            # Compute solidity (area / convex hull area)
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = round(area / hull_area, 3) if hull_area > 0 else 0.0

            candidates.append({
                "box": (int(x), int(y), int(x + w), int(y + h)),
                "rect": (int(x), int(y), int(w), int(h)),
                "area": round(area, 1),
                "aspect_ratio": aspect_ratio,
                "solidity": solidity,
                "contour": cnt
            })

        # Sort candidates by area descending
        candidates.sort(key=lambda c: c["area"], reverse=True)
        return candidates

    def segment(self, image, color_preset=None, custom_ranges=None, min_area=None):
        """
        Full Classical Segmentation Pipeline.
        
        Returns:
            dict: {
                'raw_mask': np.ndarray,
                'morph_mask': np.ndarray,
                'candidates': list,
                'time_ms': float
            }
        """
        if image is None or image.size == 0:
            return {"raw_mask": np.zeros((1, 1), dtype=np.uint8), "morph_mask": np.zeros((1, 1), dtype=np.uint8), "candidates": [], "time_ms": 0.0}

        with BenchmarkTimer("VestSegmentation") as timer:
            # 1. Color space conversion to HSV
            hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
            
            # 2. Configurable multi-interval color thresholding
            raw_mask = self.create_color_mask(hsv, color_preset=color_preset, custom_ranges=custom_ranges)
            
            # 3. Morphological opening and closing
            morph_mask = self.apply_morphology(raw_mask)
            
            # 4. Connected components and contour candidate extraction
            candidates = self.extract_candidate_regions(morph_mask, min_area=min_area)

        return {
            "raw_mask": raw_mask,
            "morph_mask": morph_mask,
            "candidates": candidates,
            "time_ms": round(timer.elapsed_ms, 2)
        }


def segment_vest_colors(image, color_preset="all", min_area=350, morph_kernel=5):
    """Convenience helper function for color segmentation."""
    segmenter = VestColorSegmenter(color_preset=color_preset, morph_kernel_size=morph_kernel, min_area=min_area)
    return segmenter.segment(image)


def match_segmentation_with_yolo(segmented_candidates, yolo_detections, iou_threshold=0.25):
    """
    Spatially correlate classical color-segmented candidates with deep learning YOLO vest detections.
    
    YOLO detections format: list of dicts with 'box' key: (x1, y1, x2, y2) and optional 'cls' / 'has_vest'.
    
    Returns:
        dict: {
            'matched_pairs': list of tuples (cand_idx, yolo_idx, iou),
            'matched_candidates': list of candidates with match metadata,
            'unmatched_candidates': list of candidates without YOLO overlap,
            'unmatched_yolo_vests': list of YOLO vests without segmentation match,
            'match_rate': float
        }
    """
    yolo_vest_boxes = []
    for d in yolo_detections:
        # Check if detection represents a vest
        if d.get("has_vest") and d.get("vest_box"):
            yolo_vest_boxes.append(d["vest_box"])
        elif d.get("has_vest") and d.get("box"):
            yolo_vest_boxes.append(d["box"])
        elif d.get("cls") == 2 and d.get("box"):
            yolo_vest_boxes.append(d["box"])

    matched_pairs = []
    matched_cand_indices = set()
    matched_yolo_indices = set()

    for c_idx, cand in enumerate(segmented_candidates):
        best_iou = 0.0
        best_y_idx = -1
        c_box = cand["box"]

        for y_idx, y_box in enumerate(yolo_vest_boxes):
            if y_idx in matched_yolo_indices:
                continue
            iou = compute_iou(c_box, y_box)
            if iou > best_iou:
                best_iou = iou
                best_y_idx = y_idx

        if best_iou >= iou_threshold and best_y_idx >= 0:
            matched_pairs.append((c_idx, best_y_idx, round(best_iou, 3)))
            matched_cand_indices.add(c_idx)
            matched_yolo_indices.add(best_y_idx)

    unmatched_candidates = [
        c for idx, c in enumerate(segmented_candidates) if idx not in matched_cand_indices
    ]
    unmatched_yolo_vests = [
        box for idx, box in enumerate(yolo_vest_boxes) if idx not in matched_yolo_indices
    ]

    total_yolo = len(yolo_vest_boxes)
    match_rate = round(len(matched_pairs) / total_yolo * 100.0, 1) if total_yolo > 0 else 0.0

    return {
        "matched_pairs": matched_pairs,
        "matched_count": len(matched_pairs),
        "unmatched_candidates_count": len(unmatched_candidates),
        "unmatched_yolo_count": len(unmatched_yolo_vests),
        "total_yolo_vests": total_yolo,
        "match_rate": match_rate,
        "unmatched_candidates": unmatched_candidates,
        "unmatched_yolo_vests": unmatched_yolo_vests
    }


def draw_segmentation_overlay(image, segmentation_result, match_result=None):
    """
    Generate distinct visual overlay comparing classical color segmentation candidates
    with YOLO detections.
    """
    if image is None or image.size == 0:
        return image

    vis = image.copy()
    candidates = segmentation_result.get("candidates", [])

    # Color definitions:
    # Purple/Magenta for classical DIP color segmentation candidates (distinct from YOLO green/red)
    COLOR_CANDIDATE = (255, 0, 255)
    COLOR_MATCHED = (0, 255, 128)

    matched_cand_set = set()
    if match_result:
        matched_cand_set = {p[0] for p in match_result.get("matched_pairs", [])}

    for idx, cand in enumerate(candidates):
        x1, y1, x2, y2 = cand["box"]
        is_matched = idx in matched_cand_set
        box_color = COLOR_MATCHED if is_matched else COLOR_CANDIDATE

        # Draw dashed-style or thinner outline for DIP candidate
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        
        label = f"DIP-Vest #{idx+1} ({int(cand['area'])}px)"
        if is_matched:
            label += " [IoU Matched]"

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 6)), (x1 + tw + 6, max(th + 6, y1)), box_color, -1)
        cv2.putText(vis, label, (x1 + 3, max(th + 2, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)

    return vis
