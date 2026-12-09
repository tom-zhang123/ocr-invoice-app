import unittest

import cv2
import numpy as np

from label_counter import _filter_grid_outliers, _recover_grid_labels, recognize_shipping_labels


def draw_label(image, x, y):
    image[y:y + 145, x:x + 115] = (235, 235, 235)
    for offset in range(9, 103, 5):
        cv2.rectangle(image, (x + offset, y + 19), (x + offset + 1, y + 48), (25, 25, 25), -1)
    cv2.line(image, (x + 16, y + 62), (x + 103, y + 62), (55, 55, 55), 2)


def count_labels(image):
    _, encoded = cv2.imencode(".png", image)
    return recognize_shipping_labels(encoded.tobytes())


class ShippingLabelTest(unittest.TestCase):
    def test_recovers_labels_under_warm_lighting(self):
        image = np.full((650, 850, 3), (62, 88, 118), dtype=np.uint8)
        for x in (150, 330, 510):
            draw_label(image, x, 370)
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        lab[:, :, 2] = cv2.add(lab[:, :, 2], 23)
        tinted = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

        result = count_labels(tinted)

        self.assertEqual(3, result["count"])
        for box, x in zip(result["boxes"], (200, 380, 560)):
            self.assertLessEqual(box["x"], x)
            self.assertGreater(box["x"] + box["width"], x)

    def test_splits_stacked_labels_joined_by_glare(self):
        image = np.full((850, 1100, 3), (62, 88, 118), dtype=np.uint8)
        for x, y in ((150, 450), (320, 530), (480, 410), (700, 390), (700, 481)):
            image[y:y + 84, x:x + 135] = (230, 230, 230)
            for offset in range(12, 115, 4):
                cv2.rectangle(image, (x + offset, y + 14), (x + offset + 1, y + 44), (30, 30, 30), -1)
        image[455:490, 704:716] = (232, 232, 232)

        result = count_labels(image)

        self.assertEqual(5, result["count"])
        stacked = [box for box in result["boxes"] if box["x"] > 650]
        self.assertEqual(2, len(stacked))
        self.assertLess(stacked[0]["y"] + stacked[0]["height"], stacked[1]["y"])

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

    def test_grid_recovers_a_printed_label_and_skips_unprinted_paper(self):
        image = np.full((720, 620, 3), (62, 88, 118), dtype=np.uint8)
        missing = (235, 390)
        unprinted = (390, 390)
        anchors = []
        for x in (80, 235, 390):
            for y in (60, 225, 390, 555):
                if (x, y) == unprinted:
                    image[y:y + 145, x:x + 115] = (235, 235, 235)
                    continue
                draw_label(image, x, y)
                if (x, y) != missing:
                    anchors.append((x, y, 115, 145))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lightness, _, yellow = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2LAB))
        count = len(anchors)

        _recover_grid_labels(anchors, gray, lightness, yellow)

        self.assertEqual(count + 1, len(anchors))
        for actual, expected in zip(anchors[-1], (*missing, 115, 145)):
            self.assertAlmostEqual(expected, actual, delta=3)

    def test_grid_rejects_a_small_distant_outlier(self):
        grid = [(x, y, 115, 145) for y in (520, 685, 850, 1015) for x in (80, 235, 390)]
        glare = (675, 50, 55, 65)
        full_size_label = (680, 400, 115, 145)

        result = _filter_grid_outliers([glare, *grid, full_size_label])

        self.assertEqual([*grid, full_size_label], result)


if __name__ == "__main__":
    unittest.main()
