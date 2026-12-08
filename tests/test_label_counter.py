import unittest

import cv2
import numpy as np

from label_counter import recognize_shipping_labels


def draw_label(image, x, y):
    image[y:y + 145, x:x + 115] = (235, 235, 235)
    for offset in range(9, 103, 5):
        cv2.rectangle(image, (x + offset, y + 19), (x + offset + 1, y + 48), (25, 25, 25), -1)
    cv2.line(image, (x + 16, y + 62), (x + 103, y + 62), (55, 55, 55), 2)


def count_labels(image):
    _, encoded = cv2.imencode(".png", image)
    return recognize_shipping_labels(encoded.tobytes())


class ShippingLabelTest(unittest.TestCase):
    def test_filters_isolated_edge_pattern_but_keeps_target_labels(self):
        image = np.full((600, 800, 3), (62, 88, 118), dtype=np.uint8)
        for x in (145, 305, 465):
            draw_label(image, x, 390)
        draw_label(image, 660, 0)

        result = count_labels(image)

        self.assertEqual(3, result["count"])
        self.assertEqual([1, 2, 3], [box["number"] for box in result["boxes"]])
        self.assertTrue(all(box["y"] > 350 for box in result["boxes"]))

    def test_keeps_a_supported_label_touching_the_image_edge(self):
        image = np.full((600, 800, 3), (62, 88, 118), dtype=np.uint8)
        draw_label(image, 0, 264)
        draw_label(image, 145, 285)

        result = count_labels(image)

        self.assertEqual(2, result["count"])
        self.assertEqual(0, result["boxes"][0]["x"])
        second = result["boxes"][1]
        self.assertLessEqual(second["x"], 200)
        self.assertGreater(second["x"] + second["width"], 200)


if __name__ == "__main__":
    unittest.main()
