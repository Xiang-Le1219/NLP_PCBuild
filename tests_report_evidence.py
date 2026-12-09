"""Lightweight static/offline checks for report evidence; no OPT downloads."""
import csv
import json
import unittest
import threading
from types import SimpleNamespace
from pathlib import Path

import advisor as A
import pc_engine as E
import report_evidence as R
import nlu_data as N
import full_catalog as FC

ROOT = Path(__file__).resolve().parent


class ReportEvidenceTests(unittest.TestCase):
    def test_example_extraction_and_build(self):
        engine = A.load_engine()
        query = R.CASES[0][1]
        req, source, raw, report = A.analyse_requirements(query, engine.d, mode=A.BASELINE)
        self.assertEqual(req['use_case'], 'gaming')
        self.assertEqual(req['budget'], 4500)
        self.assertEqual(req['ram_gb'], 16)
        self.assertEqual(req['storage_gb'], 1000)
        self.assertEqual(req['cpu_brand'], 'amd')
        self.assertIn('monitor', req['extras'])
        built, violations = A.recommend(engine, {**req, 'budget_strategy': 'best_value'})
        self.assertTrue(built['ok'])
        self.assertLessEqual(built['total_myr'], 4500.01)
        self.assertEqual(violations, [])

    def test_notebook_has_upload_three_methods_and_figures(self):
        nb = json.loads((ROOT/'notebooks/PC_Build_Advisor_Three_Methods_Colab.ipynb').read_text(encoding='utf-8'))
        s = '\n'.join(''.join(c['source']) for c in nb['cells'])
        self.assertNotIn('SOURCE_BUNDLE_B64', s)
        self.assertIn('REQUIRED_MODULE_FILES', s)
        self.assertIn('rule_baseline', s)
        self.assertIn('OPT125M_few_shot', s)
        self.assertIn('figure_6_1_field_accuracy_current_run.png', s)
        self.assertIn("'OPT125M_LoRA'", s)
        for c in nb['cells']:
            if c['cell_type']=='code':
                compile(''.join(c['source']),'notebook','exec')

    def test_build_explanation_accuracy(self):
        engine = A.load_engine()
        for case_id, query in R.CASES:
            with self.subTest(case=case_id):
                req, *_ = A.analyse_requirements(query, engine.d)
                result, violations = A.recommend(engine, {**req, "budget_strategy": "best_value"})
                self.assertTrue(result["ok"])
                self.assertEqual(violations, [])
                explanation, checks = R.check_explanation(result)
                self.assertTrue(all(checks.values()), checks)

    def test_explanation_with_accessory_and_failed_build(self):
        engine = A.load_engine()
        req, *_ = A.analyse_requirements(R.CASES[0][1], engine.d)
        # Controlled accessory fixture tests the real add-on budgeting path.
        addon = {"category": "headphones", "name": "Test accessory", "spec": "Test fixture",
                 "price_usd": 10.0, "price_myr": 10.0 * E.USD_TO_MYR}
        result, violations = FC.recommend_with_addons(engine, req, [addon])
        self.assertTrue(result["ok"])
        self.assertEqual(violations, [])
        _, checks = R.check_explanation(result)
        self.assertTrue(all(checks.values()), checks)
        self.assertEqual(E.template_explanation({"ok": False, "message": "No feasible build"}),
                         "No feasible build")

    def test_opt_field_comparison_and_fallback(self):
        # Stub only model inference: exercise actual hybrid orchestration offline.
        query = R.CASES[0][1]
        model = N.normalise(N.rule_extract(query))
        model["budget"] = 3000
        session = A.ModelSession.__new__(A.ModelSession)
        session.mode = A.FINETUNED
        session.lock = threading.RLock()
        session.model = session.tok = session.shots = None
        session.O = SimpleNamespace(run_extraction=lambda *a, **kw: ([model], None, ["mock JSON"]))
        req, source, _ = session.extract(query)
        self.assertEqual(source, A.FINETUNED)
        self.assertEqual(set(req["field_comparison"]), set(N.KEYS))
        self.assertEqual(req["field_comparison"]["budget"],
                         {"model": 3000, "rule": 4500, "final": 4500})
        session.O = SimpleNamespace(run_extraction=lambda *a, **kw: ([None], None, ["invalid JSON"]))
        req, source, _ = session.extract(query)
        self.assertIn("rule fallback", source)
        self.assertIsNone(req["model_prediction"])
        self.assertEqual(req["field_comparison"], {})
        self.assertEqual(req["budget"], 4500)

    def test_diagram_and_code_snippets_present(self):
        for f in ['workflow_application.png','workflow_experiment.png']:
            self.assertGreater((ROOT/'docs'/'figures'/f).stat().st_size, 10000)
        self.assertGreaterEqual(len(list((ROOT/'docs'/'code_evidence').glob('*.py'))),10)

    def test_historical_scores_not_fabricated(self):
        with (ROOT/'results/opt125m_evaluation.csv').open() as f:
            original = {r['model']:r for r in csv.DictReader(f) if r['test_set']=='manual_ood'}
        with (ROOT/'report_evidence/saved_model_results_HISTORICAL.csv').open(encoding='utf-8-sig') as f:
            sample = {r['model']:r for r in csv.DictReader(f)}
        self.assertEqual(original.keys(), sample.keys())
        for method in original:
            self.assertEqual(original[method]['mean_field_acc_%'],sample[method]['mean_field_acc_%'])
            self.assertEqual(sample[method]['evidence_status'],'HISTORICAL_SAVED_RESULT_NOT_RERUN')


if __name__=='__main__':
    unittest.main()
