"""Offline checks for PC request normalization and structured extraction.

Run: python -m unittest discover -s tests -p 'test_*.py' -v
No GPU/model downloads are needed. These curated checks do NOT replace
independent, labelled model accuracy evaluation.
"""
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import advisor as A
import nlu_data as N
from language_normalization import normalize

# Each entry checks only the explicitly constrained fields. Unmentioned
# constraints remain auto/default rather than being invented by the parser.
REAL_WORLD_CASES = [
    ("gamming pc bjet3k 16g ram 1tb ssdd, no moniter", dict(use_case='gaming', budget=3000, ram_gb=16, storage_gb=1000, extras=[])),
    ("i wan gaming pc bjet 3.5k 16g ram 1tb ssd", dict(use_case='gaming', budget=3500, ram_gb=16, storage_gb=1000)),
    ("need pc under 4k for valo & genshin, 32 gig ram 512 nvme", dict(use_case='gaming', budget=4000, ram_gb=32, storage_gb=512)),
    ("budget 3k rm can ah? ram16 ssd512", dict(budget=3000, ram_gb=16, storage_gb=512)),
    ("pc around rm 4.5 k, 2x8 ram, 1 tera storage", dict(budget=4500, ram_gb=16, storage_gb=1000)),
    ("nak pc utk keje office bajt 2ribu, xnak mause", dict(use_case='office', budget=2000, extras=[])),
    ("ryzon cpu nvidea gphcs, 16g raem, 500g ssd, budjet 5k", dict(cpu_brand='amd', gpu_brand='nvidia', ram_gb=16, storage_gb=500, budget=5000)),
    ("gamming pc bajet 3k, no monitor pls", dict(use_case='gaming', budget=3000, extras=[])),
    ("gaming PC RM4500 16gb ram 1tb ssd", dict(budget=4500, ram_gb=16, storage_gb=1000)),
    ("need a pc rm4500 and ram 16gb ssd 1tb", dict(budget=4500, ram_gb=16, storage_gb=1000)),
    ("PC rm4k or rm5k if needed", dict(budget=4000)),
    ("PC untuk buat assignment dan game sikit, 2.5k", dict(budget=2500, use_case='gaming')),
    ("budget rm 3.5k and display 4k", dict(budget=3500, extras=['monitor'])),
    ("4k monitor budget 5k", dict(budget=5000, extras=['monitor'])),
    ("PC for gaming 2.5k", dict(budget=2500, use_case='gaming')),
    ("pc 3000 need 16 RAM 500GB SSD", dict(budget=3000, ram_gb=16, storage_gb=500)),
    ("can build pc 5k rtx 4060, 32gb ram and 1TB ssd", dict(budget=5000, ram_gb=32, storage_gb=1000, gpu_brand='nvidia')),
    ("around 4 grand, 16 gigs ram, 1tb ssd", dict(budget=4000, ram_gb=16, storage_gb=1000)),
    ("budget MYR 2,800, prefer intel, 1 tb SSD", dict(budget=2800, cpu_brand='intel', storage_gb=1000)),
    ("ram at least 16gb ssd minimum 512gb, budget below 4k", dict(budget=4000, ram_gb=16, storage_gb=512)),
    ("RAM: 32GB SSD: 512GB, gaming RM4500", dict(ram_gb=32, storage_gb=512)),
    ("SSD 512GB RAM:32GB gaming RM4500", dict(ram_gb=32, storage_gb=512)),
    ("Office PC RM1500 8GB RAM 256GB SSD", dict(ram_gb=8, storage_gb=256)),
    ("16gb DDR5 RAM with SSD 1 TB under RM4300", dict(ram_gb=16, storage_gb=1000, budget=4300)),
    ("2x16 GB RAM and 2TB NVMe SSD gaming RM5000", dict(ram_gb=32, storage_gb=2000)),
    ("RAM 2x8gb and 512gb SSD", dict(ram_gb=16, storage_gb=512)),
    ("need RAM 2x16 1TB NVMe SSD", dict(ram_gb=32, storage_gb=1000)),
    ("32g ram and 1tb nvme", dict(ram_gb=32, storage_gb=1000)),
    ("ssd512 and ram16", dict(storage_gb=512, ram_gb=16)),
    ("need 512 nvme and 32gig ram", dict(storage_gb=512, ram_gb=32)),
    ("gpu 8gb vram and 16gb ram, 1tb ssd", dict(storage_gb=1000, ram_gb=16)),
    ("pc for web dev and coding RM4k", dict(use_case='programming', budget=4000)),
    ("PC nak buat AI model training bajet rm8k", dict(use_case='ai_ml', budget=8000)),
    ("streamng pc under rm5k", dict(use_case='streaming', budget=5000)),
    ("need pc for gensin 3.8k", dict(use_case='gaming', budget=3800)),
    ("want pc for genshin and valorant RM4k", dict(use_case='gaming', budget=4000)),
    ("pc for wfh and excel 2.5k", dict(use_case='office', budget=2500)),
    ("need PC for coding i5-12400 and RTX4060", dict(cpu_brand='intel', gpu_brand='nvidia')),
    ("wanna gpu rtx 4060, cpu ryzen 5 5600g, ram 2x8gb", dict(cpu_brand='amd', gpu_brand='nvidia', ram_gb=16)),
    ("no nvidia, want AMD cpu", dict(cpu_brand='amd', gpu_brand='any')),
    ("no intel CPU, RTX4060", dict(cpu_brand='any', gpu_brand='nvidia')),
    ("moniter 144 hz but no mouse or keybaord under 5k", dict(extras=['monitor'], budget=5000)),
    ("under 5k keyboard and no mouse", dict(extras=['keyboard'], budget=5000)),
    ("without black keyboard and white mouse want monitor", dict(extras=['monitor'])),
    ("dont need RGB keyboard", dict(extras=[])),
    ("do not include keyboard & mouse please", dict(extras=[])),
    ("already got mouse, but add monitor", dict(extras=['monitor'])),
    ("have my own k/b and mouse but need monitor", dict(extras=['monitor'])),
    ("no mouse and monitor but keyboard yes", dict(extras=['keyboard'])),
    ("need mouse but not monitor", dict(extras=['mouse'])),
    ("please include monitor but don't need keyboard or mouse", dict(extras=['monitor'])),
    ("dont need mouse and monitor but need keyboard", dict(extras=['keyboard'])),
    ("PC without mouse but with keyboard", dict(extras=['keyboard'])),
    ("no monitor but need wireless mouse", dict(extras=['mouse'])),
    ("just tower, no peripheral, 16gb RAM and 1tb ssd", dict(extras=[], ram_gb=16, storage_gb=1000)),
    ("PC without monitor but need a mechanical keyboard and gaming mouse", dict(extras=['keyboard','mouse'])),
]

class TestRealWorldLanguage(unittest.TestCase):
    def test_curated_requests(self):
        for message, expected in REAL_WORLD_CASES:
            with self.subTest(message=message):
                req = A.rule_requirements(message)
                for field, value in expected.items():
                    actual = req.get(field)
                    if field == 'extras':
                        actual = sorted(actual)
                        value = sorted(value)
                    self.assertEqual(actual, value, (field, req['corrected_text']))

    def test_no_false_budget_from_screen_resolution(self):
        for query in ['PC for 4k monitor', 'need gaming PC for 4k display',
                      'need pc for 144hz monitor', '4K display and no budget specified']:
            with self.subTest(query=query):
                self.assertTrue(A.rule_requirements(query)['budget_is_default'])

    def test_unlabelled_or_ambiguous_storage_not_guessed(self):
        for q in ['32gb ram, 1k ssd', 'want pc and 1 tera', '16GB RAM and 8GB VRAM']:
            with self.subTest(query=q):
                self.assertIsNone(A.rule_requirements(q)['storage_gb'])

    def test_models_not_rewritten(self):
        q = 'RTX5070 Ryzen7 7800X3D DDR5-6000 i5-12400K'
        normalized, _ = normalize(q)
        self.assertIn('7800X3D', normalized)
        self.assertIn('DDR5-6000', normalized)
        self.assertIn('5070', normalized)
        self.assertIn('12400K', normalized)

    def test_excluded_components_do_not_add_catalogue_constraints(self):
        req = A.rule_requirements('no black keyboard and no white monitor, need mouse', A.load_engine().d)
        self.assertNotIn('keyboard', req['component_preferences'])
        self.assertNotIn('monitor', req['component_preferences'])
        self.assertEqual(req['extras'], ['mouse'])

if __name__ == '__main__':
    unittest.main()
