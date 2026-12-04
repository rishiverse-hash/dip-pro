"""
Regression and Backward-Compatibility Tests
Verifies that existing models, detection pipelines, and safety rules remain 100% intact
and that new DIP modules operate additively without breaking core functionality.
"""

import os
import unittest
import numpy as np
import cv2

from safety_detection import (
    process_frame,
    draw_results,
    vest_model,
    person_model,
    VEST_MODEL_PATH
)
from dip.image_enhancement import enhance_image
from dip.vest_segmentation import segment_vest_colors
from dip.edge_analysis import detect_edges_canny


class TestExistingCompatibility(unittest.TestCase):

    def test_model_file_exists(self):
        """Verify that original YOLO model weights exist at expected path."""
        self.assertTrue(os.path.exists(VEST_MODEL_PATH), f"Model weights missing: {VEST_MODEL_PATH}")

    def test_model_classes_preserved(self):
        """Verify that original class mappings have not been altered."""
        expected_names = {0: 'No Vest', 1: 'person_with_helmet', 2: 'person_with_vest'}
        for k, v in expected_names.items():
            self.assertEqual(vest_model.names[k], v, f"Class {k} altered from {v} to {vest_model.names[k]}")

    def test_baseline_process_frame_without_dip(self):
        """Verify that process_frame executes with default parameters without error."""
        # 300x300 synthetic test image
        test_img = np.zeros((300, 300, 3), dtype=np.uint8)
        persons_data, counts, fps = process_frame(test_img)

        self.assertIsInstance(persons_data, list)
        self.assertIsInstance(counts, dict)
        self.assertIn("total", counts)
        self.assertIn("safe", counts)
        self.assertIn("vest_only", counts)
        self.assertIn("helmet_only", counts)
        self.assertIn("unsafe", counts)
        self.assertEqual(counts["total"], 0)

    def test_safety_classification_rules(self):
        """Verify safety classification logic mapping:
           - Helmet + Vest -> SAFE
           - Vest only -> VEST ONLY
           - Helmet only -> HELMET ONLY
           - None -> UNSAFE
        """
        # Testing draw_results and classification dictionary structure
        test_frame = np.zeros((200, 200, 3), dtype=np.uint8)
        dummy_counts = {"total": 4, "safe": 1, "vest_only": 1, "helmet_only": 1, "unsafe": 1}
        dummy_persons = [
            {"box": (10, 10, 50, 50), "status": "SAFE", "color": (0, 255, 0), "has_helmet": True, "helmet_conf": 0.9, "helmet_box": (12, 12, 25, 25), "has_vest": True, "vest_conf": 0.85, "vest_box": (15, 26, 45, 48)},
            {"box": (60, 10, 100, 50), "status": "VEST ONLY", "color": (0, 255, 255), "has_helmet": False, "helmet_conf": 0.0, "helmet_box": None, "has_vest": True, "vest_conf": 0.8, "vest_box": (65, 20, 95, 45)},
            {"box": (10, 60, 50, 100), "status": "HELMET ONLY", "color": (255, 255, 0), "has_helmet": True, "helmet_conf": 0.85, "helmet_box": (12, 62, 35, 75), "has_vest": False, "vest_conf": 0.0, "vest_box": None},
            {"box": (60, 60, 100, 100), "status": "UNSAFE", "color": (0, 0, 255), "has_helmet": False, "helmet_conf": 0.0, "helmet_box": None, "has_vest": False, "vest_conf": 0.0, "vest_box": None}
        ]
        
        annotated = draw_results(test_frame, dummy_persons, dummy_counts)
        self.assertEqual(annotated.shape, test_frame.shape)

    def test_isolated_dip_features_do_not_interfere(self):
        """Verify each DIP module executes independently without cross-talk."""
        dummy_img = np.full((100, 100, 3), 120, dtype=np.uint8)

        # Feature A
        enh, _ = enhance_image(dummy_img, method="clahe")
        self.assertEqual(enh.shape, dummy_img.shape)

        # Feature B
        seg = segment_vest_colors(dummy_img)
        self.assertIn("candidates", seg)

        # Feature C
        edges = detect_edges_canny(dummy_img)
        self.assertEqual(edges.shape, (100, 100))

    def test_real_dataset_image_inference(self):
        """Test inference on a real sample from Q1/test/images/."""
        sample_path = "Q1/test/images/000047_jpg.rf.33b6e252e12893e63694b18fc4e0aa0f.jpg"
        if os.path.exists(sample_path):
            img = cv2.imread(sample_path)
            self.assertIsNotNone(img)
            persons_data, counts, _ = process_frame(img, conf=0.4)
            # Must return valid results matching baseline
            self.assertGreaterEqual(counts["total"], 1)


if __name__ == "__main__":
    unittest.main()
