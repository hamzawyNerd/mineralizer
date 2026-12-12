import unittest

import app


class AppTests(unittest.TestCase):
    def test_polygon_coordinates_are_clamped(self):
        cleaned = app._clean_polygons(
            [{"id": "test", "points": [[-1, 4], [12, 4], [5, 15]], "confidence": 0.7}],
            width=10,
            height=10,
        )
        self.assertEqual(cleaned[0]["points"], [[0.0, 4.0], [10.0, 4.0], [5.0, 10.0]])

    def test_invalid_polygon_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "between 3 and 1000"):
            app._clean_polygons([{"points": [[1, 1], [2, 2]]}], width=10, height=10)

    def test_home_page_loads(self):
        response = app.app.test_client().get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"public-data demo", response.data)


if __name__ == "__main__":
    unittest.main()
