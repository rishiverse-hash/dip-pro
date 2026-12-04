"""
Unit Tests for Feature B: Classical Safety Vest Color Segmentation
Tests HSV Thresholding, Morphological Filters, Connected Components, and YOLO Overlap Matching.
"""

import unittest
import numpy as np
import cv2

from dip.vest_segmentation import (
    VestColorSegmenter,
    segment_vest_colors,
    match_segmentation_with_yolo
)
from dip.metrics import compute_mask_metrics, compute_iou


class TestVestSegmentation(unittest.TestCase):

    def setUp(self):
        # Create 120x120 synthetic test canvas (dark blue background)
        self.img = np.full((120, 120, 3), (80, 20, 20), dtype=np.uint8)
        
        # Synthetic Fluorescent Yellow-Green Vest Patch (approx BGR for HSV ~[30, 200, 200])
        # In BGR: Green-dominant with high red (yellowish lime)
        yellow_patch = np.full((30, 30, 3), (0, 230, 210), dtype=np.uint8)
        self.img[20:50, 20:50] = yellow_patch

        # Synthetic Fluorescent Orange Vest Patch (approx BGR for HSV ~[12, 220, 220])
        # In BGR: High Red, mid Green, low Blue
        orange_patch = np.full((30, 30, 3), (0, 100, 240), dtype=np.uint8)
        self.img[70:100, 70:100] = orange_patch

        self.segmenter = VestColorSegmenter(min_area=100)

    def test_yellow_preset_segmentation(self):
        seg = segment_vest_colors(self.img, color_preset="yellow", min_area=50)
        candidates = seg["candidates"]
        
        self.assertGreaterEqual(len(candidates), 1)
        c0 = candidates[0]
        # Should be located around the yellow patch [20:50, 20:50]
        x1, y1, x2, y2 = c0["box"]
        self.assertTrue(15 <= x1 <= 25)
        self.assertTrue(15 <= y1 <= 25)
        self.assertTrue(45 <= x2 <= 55)
        self.assertTrue(45 <= y2 <= 55)

    def test_orange_preset_segmentation(self):
        seg = segment_vest_colors(self.img, color_preset="orange", min_area=50)
        candidates = seg["candidates"]
        
        self.assertGreaterEqual(len(candidates), 1)
        c0 = candidates[0]
        # Should be located around orange patch [70:100, 70:100]
        x1, y1, x2, y2 = c0["box"]
        self.assertTrue(65 <= x1 <= 75)
        self.assertTrue(65 <= y1 <= 75)

    def test_combined_all_preset_segmentation(self):
        seg = segment_vest_colors(self.img, color_preset="all", min_area=50)
        candidates = seg["candidates"]
        # Both yellow and orange regions should be detected
        self.assertGreaterEqual(len(candidates), 2)

    def test_background_without_target_colors(self):
        # Pure dark blue image with zero fluorescent yellow or orange
        dark_blue = np.full((80, 80, 3), (150, 40, 20), dtype=np.uint8)
        seg = segment_vest_colors(dark_blue, color_preset="all", min_area=50)
        self.assertEqual(len(seg["candidates"]), 0)
        self.assertEqual(np.count_nonzero(seg["morph_mask"]), 0)

    def test_morphological_noise_removal(self):
        # Create an image with tiny isolated noise specks (1-2 pixels)
        noisy_mask = np.zeros((100, 100), dtype=np.uint8)
        # Add tiny single-pixel noise
        noisy_mask[10, 10] = 255
        noisy_mask[12, 11] = 255
        noisy_mask[80, 80] = 255
        # Add a legitimate large patch
        noisy_mask[30:60, 30:60] = 255

        cleaned = self.segmenter.apply_morphology(noisy_mask, kernel_size=5)
        # Tiny noise specks should be eroded out
        self.assertEqual(cleaned[10, 10], 0)
        self.assertEqual(cleaned[80, 80], 0)
        # Large patch should be preserved
        self.assertEqual(cleaned[45, 45], 255)

    def test_empty_and_invalid_inputs(self):
        res = self.segmenter.segment(None)
        self.assertEqual(len(res["candidates"]), 0)
        empty_img = np.array([], dtype=np.uint8)
        res_empty = self.segmenter.segment(empty_img)
        self.assertEqual(len(res_empty["candidates"]), 0)

    def test_match_with_yolo(self):
        # Candidates from segmentation
        candidates = [
            {"box": (20, 20, 50, 50), "area": 900.0},
            {"box": (70, 70, 100, 100), "area": 900.0}
        ]
        # Synthetic YOLO detections
        yolo_dets = [
            {"has_vest": True, "vest_box": (18, 18, 52, 52)}, # High overlap with candidate 0
            {"has_vest": True, "vest_box": (0, 0, 10, 10)}     # No overlap with candidate 1
        ]
        
        match = match_segmentation_with_yolo(candidates, yolo_dets, iou_threshold=0.3)
        self.assertEqual(match["matched_count"], 1)
        self.assertEqual(len(match["unmatched_candidates"]), 1)
        self.assertEqual(len(match["unmatched_yolo_vests"]), 1)
        self.assertEqual(match["match_rate"], 50.0)

    def test_compute_mask_metrics(self):
        # Perfect match
        m1 = np.ones((10, 10), dtype=np.uint8)
        metrics = compute_mask_metrics(m1, m1)
        self.assertEqual(metrics["iou"], 1.0)
        self.assertEqual(metrics["dice"], 1.0)
        self.assertEqual(metrics["precision"], 1.0)
        self.assertEqual(metrics["recall"], 1.0)

        # Zero overlap
        m2 = np.zeros((10, 10), dtype=np.uint8)
        m2[0:5, 0:5] = 1
        m3 = np.zeros((10, 10), dtype=np.uint8)
        m3[5:10, 5:10] = 1
        metrics_zero = compute_mask_metrics(m2, m3)
        self.assertEqual(metrics_zero["iou"], 0.0)


if __name__ == "__main__":
    unittest.main()
