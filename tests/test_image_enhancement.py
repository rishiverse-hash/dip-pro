"""
Unit Tests for Feature A: Classical Image Enhancement Module
Tests CLAHE, Gamma Correction, Gaussian Filter, Median Filter, and Combined Pipelines.
"""

import unittest
import numpy as np
import cv2

from dip.image_enhancement import (
    apply_clahe,
    apply_gamma_correction,
    apply_gaussian_filter,
    apply_median_filter,
    enhance_image,
    compare_enhancements
)
from dip.metrics import calculate_brightness, calculate_contrast, calculate_entropy


class TestImageEnhancement(unittest.TestCase):

    def setUp(self):
        # Create standard synthetic test images
        np.random.seed(42)
        # 100x100 BGR low-light test image
        self.color_dark = np.random.randint(10, 60, (100, 100, 3), dtype=np.uint8)
        # 100x100 Grayscale test image
        self.gray_img = np.random.randint(20, 180, (100, 100), dtype=np.uint8)
        # Empty image
        self.empty_img = np.array([], dtype=np.uint8)

    def test_clahe_color_shape_and_dtype(self):
        original_copy = self.color_dark.copy()
        result = apply_clahe(self.color_dark, clip_limit=2.5, tile_grid_size=(8, 8))
        
        self.assertEqual(result.shape, self.color_dark.shape)
        self.assertEqual(result.dtype, np.uint8)
        # Verify original array was not mutated in-place
        np.testing.assert_array_equal(self.color_dark, original_copy)
        # Contrast should be modified (typically increased)
        c_orig = calculate_contrast(self.color_dark)
        c_enh = calculate_contrast(result)
        self.assertGreaterEqual(c_enh, c_orig)

    def test_clahe_grayscale(self):
        result = apply_clahe(self.gray_img, clip_limit=3.0, tile_grid_size=(4, 4))
        self.assertEqual(result.shape, self.gray_img.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_clahe_empty_and_invalid(self):
        self.assertEqual(apply_clahe(None), None)
        res_empty = apply_clahe(self.empty_img)
        self.assertEqual(res_empty.size, 0)

    def test_gamma_correction_brightening(self):
        original_copy = self.color_dark.copy()
        # Gamma < 1 should brighten the image
        brightened = apply_gamma_correction(self.color_dark, gamma=0.5)
        
        self.assertEqual(brightened.shape, self.color_dark.shape)
        self.assertEqual(brightened.dtype, np.uint8)
        # Verify no in-place modification
        np.testing.assert_array_equal(self.color_dark, original_copy)
        
        b_orig = calculate_brightness(self.color_dark)["mean"]
        b_bright = calculate_brightness(brightened)["mean"]
        self.assertGreater(b_bright, b_orig)

    def test_gamma_correction_darkening(self):
        bright_img = np.full((50, 50, 3), 200, dtype=np.uint8)
        # Gamma > 1 should darken the image
        darkened = apply_gamma_correction(bright_img, gamma=2.0)
        
        b_orig = calculate_brightness(bright_img)["mean"]
        b_dark = calculate_brightness(darkened)["mean"]
        self.assertLess(b_dark, b_orig)

    def test_gamma_edge_cases(self):
        # Gamma = 1.0 (identity mapping)
        res_identity = apply_gamma_correction(self.color_dark, gamma=1.0)
        np.testing.assert_array_equal(res_identity, self.color_dark)
        # Empty input
        self.assertEqual(apply_gamma_correction(None), None)

    def test_gaussian_filtering(self):
        # Image with synthetic salt noise
        noisy = self.color_dark.copy()
        noisy[50, 50] = [255, 255, 255]
        
        filtered = apply_gaussian_filter(noisy, kernel_size=(5, 5))
        self.assertEqual(filtered.shape, noisy.shape)
        self.assertEqual(filtered.dtype, np.uint8)
        # Smooths the impulse
        self.assertLess(filtered[50, 50, 0], 255)

    def test_gaussian_even_kernel_handling(self):
        # Even kernel size should be auto-adjusted to odd internally
        filtered = apply_gaussian_filter(self.color_dark, kernel_size=(4, 4))
        self.assertEqual(filtered.shape, self.color_dark.shape)

    def test_median_filtering(self):
        # Synthetic impulse noise
        impulse = np.full((20, 20), 100, dtype=np.uint8)
        impulse[10, 10] = 255
        
        filtered = apply_median_filter(impulse, kernel_size=3)
        self.assertEqual(filtered.shape, impulse.shape)
        # Median filter should completely eliminate isolated impulse
        self.assertEqual(filtered[10, 10], 100)

    def test_enhance_image_unified(self):
        # Test method routing
        for m in ["none", "clahe", "gamma", "gaussian", "median", "combined"]:
            out, t_ms = enhance_image(self.color_dark, method=m)
            self.assertEqual(out.shape, self.color_dark.shape)
            self.assertGreaterEqual(t_ms, 0.0)

    def test_compare_enhancements_dict(self):
        comp = compare_enhancements(self.color_dark)
        expected_keys = {"original", "clahe", "gamma", "gaussian", "median", "combined"}
        self.assertTrue(expected_keys.issubset(set(comp.keys())))
        for k in expected_keys:
            self.assertIn("image", comp[k])
            self.assertIn("time_ms", comp[k])
            self.assertIn("metrics", comp[k])
            self.assertIn("entropy", comp[k]["metrics"])


if __name__ == "__main__":
    unittest.main()
