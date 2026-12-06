"""Regression checks: all detected requirements are reviewable and preserved."""
import unittest
from copy import deepcopy
import advisor as A
import review_requirements as R


class TestComprehensiveReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = A.load_engine()
        cls.data = cls.engine.d

    def test_all_parsed_fields_have_review_rows(self):
        query = ("Gaming PC RM6000, RTX 4060, 32GB DDR5-6000 RAM, 1TB NVMe SSD, "
                 "750W gold PSU, white case, 27-inch 144Hz monitor, "
                 "black wireless mouse, RGB keyboard")
        req, *_ = A.analyse_requirements(query, self.data)
        rows = R.rows_for_review(req["component_preferences"], self.data)
        actual = {(r["Component"].lower(), r["Column"]) for r in rows}
        expected = {(name, col) for name, fields in req["component_preferences"].items()
                    for col in fields if (name, col) not in R.CORE_LINKS}
        self.assertEqual(actual, expected)
        self.assertGreaterEqual(len(rows), 10)
        self.assertTrue(all(r["Dataset status"] in ("Available", "Not available") for r in rows))
        self.assertEqual(req["ram_gb"], 32)
        self.assertEqual(req["storage_gb"], 1000)

    def test_edit_remove_add_and_original_unchanged(self):
        req, *_ = A.analyse_requirements(
            "Gaming RM7000, 16GB DDR5 RAM, 1TB NVMe, gold 750W PSU, black case", self.data)
        original = deepcopy(req["component_preferences"])
        rows = R.rows_for_review(original, self.data)
        self.assertTrue(rows)
        for row in rows:
            if row["Component"] == "PSU" and row["Column"] == "wattage":
                row["Value"] = "650"
            if row["Component"] == "CASE" and row["Column"] == "color":
                row["Use"] = False
        new = R.merge_review(original, rows, self.data,
                             {("cpu", "cores"): ("min", "6")})
        self.assertEqual(new["psu"]["wattage"], {"min": 650})
        self.assertNotIn("color", new.get("case", {}))
        self.assertEqual(new["cpu"]["cores"], {"min": 6})
        self.assertEqual(original["psu"]["wattage"], {"min": 750.0})

    def test_invalid_filter_rejected(self):
        with self.assertRaises(ValueError):
            R.validate_row("cpu", "cores", "min", "banana", self.data)
        with self.assertRaises(ValueError):
            R.validate_row("gpu", "chipset", "min", "35", self.data)
        with self.assertRaises(ValueError):
            R.validate_row("cpu", "brand", "contains", "amd", self.data)

    def test_optional_accessory_context_without_false_compatibility(self):
        example = "27 inch 144Hz monitor and 1080p webcam plus wireless headset"
        req, *_ = A.analyse_requirements(example, self.data)
        monitor = req["component_preferences"].get("monitor", {})
        self.assertNotIn("resolution", monitor)
        self.assertNotIn("connection_type", req["component_preferences"].get("keyboard", {}))
        context = R.addon_context(example, ["webcam", "headphones"])
        self.assertEqual(len(context), 2)
        self.assertIn("webcam", context[0]["Wording near accessory"].lower())
        self.assertTrue(all("Confirm" in row["Note"] for row in context))


if __name__ == "__main__":
    unittest.main()
