"""Focused reproducible real-world English / Malay / Manglish user requests.

Run from project root: python -m unittest discover -s tests -v
No internet, GPU or model download is needed. This tests deterministic
normalization and core requirement extraction, NOT pretrained model accuracy.
"""
import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import advisor as A
import evaluation_summary as V
import language_normalization as L


EXAMPLES = [
    ("Need a gaming PC below RM4500, 16GB RAM and 1TB SSD", {"budget":4500,"ram_gb":16,"storage_gb":1000,"use_case":"gaming"}),
    ("gamming pc rm4.5k, 16gb raam n 1tb ssdd", {"budget":4500,"ram_gb":16,"storage_gb":1000,"use_case":"gaming"}),
    ("Nak PC utk gamming bajet bwh RM4500, 32 GB memmory, 1 tera nvmee", {"budget":4500,"ram_gb":32,"storage_gb":1000,"use_case":"gaming"}),
    ("i need a pc around 4k for gaming with a keybroad and moniter", {"budget":4000,"extras":["keyboard","monitor"]}),
    ("want to do coding n some light gaming; bduget rm3500; 16 gb ram, ssd 512gb", {"budget":3500,"ram_gb":16,"storage_gb":512}),
    ("my son need pc play fortnite, 16gig memory, 1 tb ssd, budget rm4000", {"budget":4000,"ram_gb":16,"storage_gb":1000,"use_case":"gaming"}),
    ("tak nak monitor, hanya keyboard dan mouse, pc office bawah rm2000", {"budget":2000,"use_case":"office","extras":["keyboard","mouse"]}),
    ("already have keyboard and mouse. need gaming pc rm4500 16gb ram 512gb ssd", {"extras":[],"ram_gb":16,"storage_gb":512}),
    ("need PC 32 RAM and 1 TB NVME, 5k budget", {"budget":5000,"ram_gb":32,"storage_gb":1000}),
    ("16GBRAM, 1TBSSD, pc for school with max RM2500", {"budget":2500,"ram_gb":16,"storage_gb":1000,"use_case":"office"}),
    ("nak komputer untuk belajar bajett RM2400, 8GB RAM dan 256GB SSD", {"budget":2400,"ram_gb":8,"storage_gb":256,"use_case":"office"}),
    ("budget 4k, 4k monitor and 16 gb memory", {"budget":4000,"ram_gb":16,"extras":["monitor"]}),
    ("32GB DDR5 6000 and SSD 2TB RM7000", {"budget":7000,"ram_gb":32,"storage_gb":2000}),
    ("pc under 3k for study and youtube with wired keyboard", {"budget":3000,"use_case":"office","extras":["keyboard"]}),
    ("need a white case, blakc keyboad, wirless moues, RM5000 for gaming", {"budget":5000,"extras":["keyboard","mouse"]}),
    ("RM4500, Ryzen 5, Nvidia RTX 4060, 32gb ram, 1tb nvme ssd", {"budget":4500,"cpu_brand":"amd","gpu_brand":"nvidia","ram_gb":32,"storage_gb":1000}),
    ("pc for zoom classes with no mouse and without keyboard rm2200", {"extras":[],"use_case":"office","budget":2200}),
    ("budget 3500 for computer; don't need monitor", {"budget":3500,"extras":[]}),
    ("need computer 2 x 16 gb ram, storage 2tb, coding, rm5000", {"budget":5000,"ram_gb":32,"storage_gb":2000,"use_case":"programming"}),
    ("i am student and want a cheap PC, RM 1.8k please", {"budget":1800,"use_case":"office"}),
    ("bgt 4.5k gamming PC with 24 gig rams and 1 TB SSD", {"budget":4500,"ram_gb":24,"storage_gb":1000}),
    ("R M 4500 gaming pc 16gb RAM ssd 1tb", {"budget":4500,"ram_gb":16,"storage_gb":1000}),
    ("PC 32gb RAM and 512gb ssd, RM4000", {"budget":4000,"ram_gb":32,"storage_gb":512}),
    ("PC under RM5k, got 16 ram 500gb ssd", {"budget":5000,"ram_gb":16,"storage_gb":500}),
    ("RTX 4070 Super, Ryzen 7, 32 GB RAM, 2TB NVMe, RM8000", {"budget":8000,"cpu_brand":"amd","gpu_brand":"nvidia","ram_gb":32,"storage_gb":2000}),
    ("need pc for 3d rendering with ram 64gb and storage 2tb under RM6500", {"budget":6500,"ram_gb":64,"storage_gb":2000,"use_case":"video_editing"}),
    ("8GB RAM / 256 GB SSD, need a pc, budget rm1800", {"budget":1800,"ram_gb":8,"storage_gb":256}),
    ("for my son wanna play roblox, RM2500 16g ram 512g storage", {"budget":2500,"ram_gb":16,"storage_gb":512,"use_case":"gaming"}),
    ("dont need mouse or monitor, gaming pc rm3500", {"budget":3500,"extras":[]}),
    ("I need SSD: 1TB RAM: 32GB for gaming below RM4500", {"budget":4500,"ram_gb":32,"storage_gb":1000}),
    ("have no idea about specs, just netflix and excel for RM2200", {"budget":2200,"use_case":"office"}),
    ("make me a pc for java and python projects under 3.5k", {"budget":3500,"use_case":"programming"}),
    ("need desktop to stream on twitch budget rm5000", {"budget":5000,"use_case":"streaming"}),
    ("want a setup for after effects and blender RM9000", {"budget":9000,"use_case":"video_editing"}),
    ("PC for local llama and machine learning 64GB RAM, around RM12000", {"budget":12000,"ram_gb":64,"use_case":"ai_ml"}),
    ("Gaming build, RGB keybaord and blueooth moues, RM5000", {"budget":5000,"extras":["keyboard","mouse"]}),
    ("PC 2TBSSD 32GBRAM, RM7200", {"budget":7200,"ram_gb":32,"storage_gb":2000}),
    ("Gaming pc USD 1.5k, ram:16GB, SSD:1TB", {"budget":1500,"currency":"USD","ram_gb":16,"storage_gb":1000}),
    ("need a monitor and keyboard for pc, USD 700", {"budget":700,"currency":"USD","extras":["monitor","keyboard"]}),
    ("game pc for school assignment, 1TB SSD, RAM 16GB RM3000", {"budget":3000,"ram_gb":16,"storage_gb":1000,"use_case":"gaming"}),
    ("gaming pc with 2x16gb ram 1tb ssd, RM6000", {"budget":6000,"ram_gb":32,"storage_gb":1000}),
]


class TestRealWorldLanguage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = A.load_engine().d

    def test_examples(self):
        for text, expected in EXAMPLES:
            with self.subTest(text=text):
                actual = A.rule_requirements(text, self.data)
                for key, value in expected.items():
                    if key == "extras":
                        self.assertEqual(sorted(actual[key]), sorted(value), actual)
                    else:
                        self.assertEqual(actual[key], value, actual)

    def test_preserve_model_identifiers_and_measurements(self):
        text = "Ryzen 7 7800X3D RTX 5070 Ti 32GB DDR5 6000, 2TB SSD, RM7200"
        normal, changes = L.normalize(text)
        self.assertIn("7800X3D", normal)
        self.assertIn("RTX 5070 Ti", normal)
        self.assertIn("RM7200", normal)

    def test_colloquial_negative_peripherals(self):
        for query in (
            "don't need keyboard and mouse, office pc rm3000",
            "already have a monitor or keyboard, need pc rm4000",
            "without keyboard or mouse, gaming RM4500",
            "tak nak keyboard dan mouse, pc gaming RM5000",
        ):
            with self.subTest(query=query):
                self.assertEqual(A.rule_requirements(query, self.data)["extras"], [])

    def test_colour_assignments_in_context(self):
        req = A.rule_requirements(
            "Want RTX5070 Ti, black keyboard and white case, RM8000", self.data
        )
        prefs = req["component_preferences"]
        self.assertIn("White", str(prefs["case"]["color"]))
        self.assertIn("Black", str(prefs["keyboard"]["color"]))
        self.assertNotIn("backlit", prefs.get("keyboard", {}))
        self.assertIn("GeForce RTX 5070 Ti", str(prefs["gpu"]["chipset"]))

    def test_4k_monitor_is_not_a_budget(self):
        req = A.rule_requirements("I only need a 4k monitor, 16GB RAM", self.data)
        self.assertTrue(req["budget_is_default"])
        self.assertEqual(req["ram_gb"], 16)
        self.assertEqual(req["extras"], ["monitor"])

    def test_accuracy_provenance(self):
        result = V.read_accuracy_table(Path(__file__).resolve().parents[1])
        self.assertEqual(len(result), 3)
        self.assertEqual(set(result["Test queries"]), {37})
        self.assertTrue((result["Field accuracy (%)"] >= 0).all())
        self.assertTrue((result["Field accuracy (%)"] <= 100).all())


if __name__ == "__main__":
    unittest.main()
