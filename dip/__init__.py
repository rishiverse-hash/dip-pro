"""
Digital Image Processing (DIP) Package
Complementary Classical Computer Vision Modules for Safety Equipment Detection

Modules:
    - image_enhancement: CLAHE, Gamma Correction, Gaussian/Median filtering
    - vest_segmentation: Classical HSV/LAB color thresholding, morphology, connected components
    - edge_analysis: Canny, Sobel, Laplacian, contour extraction and geometric descriptors
    - metrics: Quantitative DIP quality metrics (Entropy, Contrast, Brightness, IoU, Dice)
    - visualization: Comparative multi-panel visualizers
"""

from .metrics import (
    calculate_brightness,
    calculate_contrast,
    calculate_entropy,
    compute_iou,
    compute_mask_metrics,
    BenchmarkTimer
)

from .image_enhancement import (
    apply_clahe,
    apply_gamma_correction,
    apply_gaussian_filter,
    apply_median_filter,
    enhance_image,
    compare_enhancements
)

from .vest_segmentation import (
    VestColorSegmenter,
    segment_vest_colors,
    match_segmentation_with_yolo
)

from .edge_analysis import (
    detect_edges_canny,
    detect_edges_sobel,
    detect_edges_laplacian,
    analyze_contours,
    inspect_detection_crop,
    inspect_all_detections
)

__version__ = "1.0.0"
__all__ = [
    "calculate_brightness",
    "calculate_contrast",
    "calculate_entropy",
    "compute_iou",
    "compute_mask_metrics",
    "BenchmarkTimer",
    "apply_clahe",
    "apply_gamma_correction",
    "apply_gaussian_filter",
    "apply_median_filter",
    "enhance_image",
    "compare_enhancements",
    "VestColorSegmenter",
    "segment_vest_colors",
    "match_segmentation_with_yolo",
    "detect_edges_canny",
    "detect_edges_sobel",
    "detect_edges_laplacian",
    "analyze_contours",
    "inspect_detection_crop",
    "inspect_all_detections"
]
