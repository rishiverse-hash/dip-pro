"""
Unit Tests for Feature C: Edge Detection and Contour-Based Geometric Analysis
Tests Canny, Sobel, Laplacian, Contour Shape Descriptors, and Crop Inspection.
"""

import unittest
import numpy as np
import cv2

from dip.edge_analysis import (
    to_grayscale,
    detect_edges_canny,
    detect_edges_sobel,
    detect_edges_laplacian,
    analyze_contours,
    inspect_detection_crop,
    inspect_all_detections
)


class TestEdgeAnalysis(unittest.TestCase):

    def setUp(self):
        # 1. Blank background (150x150)
        self.canvas = np.zeros((150, 150), dtype=np.uint8)

        # 2. Draw a white synthetic rectangle: 40x20 at (20, 20)
        self.rect_canvas = np.zeros((150, 150), dtype=np.uint8)
        cv2.rectangle(self.rect_canvas, (20, 20), (60, 40), 255, -1)

        # 3. Draw a white synthetic filled circle: radius 25 at (75, 75)
        self.circle_canvas = np.zeros((150, 150), dtype=np.uint8)
        cv2.circle(self.circle_canvas, (75, 75), 25, 255, -1)

    def test_to_grayscale(self):
        bgr = np.full((10, 10, 3), 100, dtype=np.uint8)
        gray = to_grayscale(bgr)
        self.assertEqual(len(gray.shape), 2)
        self.assertEqual(gray.shape, (10, 10))
        # Idempotent on already grayscale
        self.assertEqual(to_grayscale(gray).shape, (10, 10))
        # Empty input
        self.assertEqual(to_grayscale(None), None)

    def test_canny_edge_detection(self):
        edges = detect_edges_canny(self.rect_canvas, low_threshold=50, high_threshold=150)
        self.assertEqual(edges.shape, self.rect_canvas.shape)
        self.assertEqual(edges.dtype, np.uint8)
        # Should detect edges along the boundary
        edge_count = np.count_nonzero(edges)
        self.assertGreater(edge_count, 50)
        # Check blank image
        edges_blank = detect_edges_canny(self.canvas)
        self.assertEqual(np.count_nonzero(edges_blank), 0)

    def test_sobel_gradient_detection(self):
        sobel_res = detect_edges_sobel(self.rect_canvas)
        self.assertIn("grad_x", sobel_res)
        self.assertIn("grad_y", sobel_res)
        self.assertIn("magnitude", sobel_res)
        self.assertIn("direction", sobel_res)

        self.assertEqual(sobel_res["magnitude"].shape, self.rect_canvas.shape)
        self.assertEqual(sobel_res["magnitude"].dtype, np.uint8)
        # Edges should show non-zero magnitude
        self.assertGreater(np.count_nonzero(sobel_res["magnitude"]), 0)

    def test_laplacian_edge_detection(self):
        lap = detect_edges_laplacian(self.rect_canvas)
        self.assertEqual(lap.shape, self.rect_canvas.shape)
        self.assertEqual(lap.dtype, np.uint8)

    def test_circle_geometric_descriptors(self):
        # Extract contour on the filled circle
        contours = analyze_contours(self.circle_canvas, min_area=100)
        self.assertEqual(len(contours), 1)
        c = contours[0]
        # Circularity of a circle should be very close to 1.0 (typically > 0.85 on discrete pixel grids)
        self.assertGreaterEqual(c["circularity"], 0.80)
        # Solidity should be ~1.0 for convex shapes
        self.assertGreaterEqual(c["solidity"], 0.90)
        # Aspect ratio should be ~1.0
        self.assertAlmostEqual(c["aspect_ratio"], 1.0, delta=0.2)

    def test_rectangle_geometric_descriptors(self):
        contours = analyze_contours(self.rect_canvas, min_area=50)
        self.assertEqual(len(contours), 1)
        c = contours[0]
        # Width = 40, Height = 20 -> Aspect ratio approx 2.0
        self.assertAlmostEqual(c["aspect_ratio"], 2.0, delta=0.3)
        # Solidity of filled rectangle should be ~1.0
        self.assertGreaterEqual(c["solidity"], 0.90)

    def test_degenerate_and_empty_contours(self):
        # Completely black image
        empty_contours = analyze_contours(self.canvas)
        self.assertEqual(len(empty_contours), 0)
        # None input
        self.assertEqual(analyze_contours(None), [])

    def test_inspect_detection_crop_valid(self):
        frame_bgr = cv2.cvtColor(self.circle_canvas, cv2.COLOR_GRAY2BGR)
        # Crop encompassing the circle with margin: (40, 40, 110, 110)
        res = inspect_detection_crop(frame_bgr, (40, 40, 110, 110), label="helmet")
        self.assertIsNotNone(res)
        self.assertEqual(res["label"], "helmet")
        self.assertIn("edge_density_pct", res)
        self.assertIn("primary_circularity", res)
        self.assertGreater(res["primary_circularity"], 0.5)

    def test_inspect_detection_crop_invalid_and_out_of_bounds(self):
        frame_bgr = cv2.cvtColor(self.circle_canvas, cv2.COLOR_GRAY2BGR)
        # Crop outside boundaries
        res_oob = inspect_detection_crop(frame_bgr, (-20, -20, 5, 5))
        self.assertIsNone(res_oob)  # Too small / clipped < 15px
        # Degenerate zero-size box
        res_zero = inspect_detection_crop(frame_bgr, (50, 50, 50, 50))
        self.assertIsNone(res_zero)

    def test_inspect_all_detections(self):
        frame_bgr = cv2.cvtColor(self.rect_canvas, cv2.COLOR_GRAY2BGR)
        sample_yolo_dets = [
            {"has_helmet": True, "helmet_box": (20, 20, 60, 40), "has_vest": False},
            {"has_helmet": False, "has_vest": True, "vest_box": (20, 20, 60, 40)}
        ]
        batch_res = inspect_all_detections(frame_bgr, sample_yolo_dets)
        self.assertEqual(batch_res["total_regions_inspected"], 2)
        self.assertGreater(batch_res["time_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
