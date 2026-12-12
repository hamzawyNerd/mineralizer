import unittest

from mineral_classifier import MINERAL_CLASS_CODES, classify_mineral_image, map_class_ids


class MineralClassifierTests(unittest.TestCase):
    def test_class_ids_map_to_original_names_in_order(self):
        self.assertEqual(MINERAL_CLASS_CODES, ("g", "gs", "il", "r", "z"))
        self.assertEqual(
            map_class_ids([0, 1, 2, 3, 4]),
            ["garnet", "green silica", "ilmenite", "rutile", "zircon"],
        )

    def test_unknown_class_id_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown mineral class ID"):
            map_class_ids([5])

    def test_classifier_returns_only_class_labels_and_confidence(self):
        class FakeTensor:
            def __init__(self, values):
                self.values = values

            def detach(self):
                return self

            def cpu(self):
                return self

            def tolist(self):
                return self.values

        class FakeModel:
            def predict(self, _image_path, verbose):
                self.verbose = verbose
                boxes = type(
                    "Boxes",
                    (),
                    {"cls": FakeTensor([2]), "conf": FakeTensor([0.91])},
                )()
                return [type("Result", (), {"boxes": boxes})()]

        model = FakeModel()
        self.assertEqual(
            classify_mineral_image(model, "sample.jpg"),
            [{"class_id": 2, "class_name": "ilmenite", "confidence": 0.91}],
        )
        self.assertFalse(model.verbose)


if __name__ == "__main__":
    unittest.main()
