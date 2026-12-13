import unittest

import numpy as np

from demo.pipeline import mask_iou, union_mask
from demo.synth_grains import CLASS_NAMES, generate_scene


class SyntheticGrainsTests(unittest.TestCase):
    def test_seed_reproduces_image_masks_and_ground_truth(self):
        first = generate_scene(seed=71, width=320, height=256)
        second = generate_scene(seed=71, width=320, height=256)

        np.testing.assert_array_equal(first.image_rgb, second.image_rgb)
        np.testing.assert_array_equal(first.instance_masks, second.instance_masks)
        np.testing.assert_array_equal(first.instance_class_ids, second.instance_class_ids)
        self.assertEqual(first.ground_truth_table, second.ground_truth_table)

    def test_ground_truth_table_matches_visible_instance_masks(self):
        scene = generate_scene(seed=72, width=320, height=256)
        self.assertEqual(set(row["class"] for row in scene.ground_truth_table), set(CLASS_NAMES))
        self.assertEqual(sum(row["count"] for row in scene.ground_truth_table), len(scene.instance_masks))
        self.assertTrue(scene.instance_masks.dtype == np.bool_)

        union = union_mask(scene.instance_masks, scene.image_rgb.shape[:2])
        self.assertEqual(
            sum(row["area_pixels"] for row in scene.ground_truth_table),
            int(union.sum()),
        )
        self.assertTrue(scene.overlap_pairs > 0)
        self.assertEqual(mask_iou(union, union), 1.0)

    def test_generator_requires_valid_dimensions_and_counts(self):
        with self.assertRaisesRegex(ValueError, "at least 256"):
            generate_scene(seed=1, width=200, height=200)
        with self.assertRaisesRegex(ValueError, "1 <= min <= max"):
            generate_scene(seed=1, min_grains_per_class=4, max_grains_per_class=2)


if __name__ == "__main__":
    unittest.main()
