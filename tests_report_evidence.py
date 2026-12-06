"""Lightweight static/offline checks for report evidence; no OPT downloads."""
import csv
import json
import unittest
from pathlib import Path

import advisor as A
import pc_engine as E
import report_evidence as R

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

    def test_notebook_has_upload_and_zero_shot_and_figures(self):
        nb = json.loads((ROOT/'notebooks/01_Train_and_Compare_3_Methods.ipynb').read_text())
        s = '\n'.join(''.join(c['source']) for c in nb['cells'])
        self.assertNotIn('SOURCE_BUNDLE_B64', s)
        self.assertIn('REQUIRED_MODULE_FILES', s)
        self.assertIn('OPT125M_zero_shot', s)
        self.assertIn('figure_6_1_field_accuracy_current_run.png', s)
        self.assertIn("'OPT125M_LoRA'", s)
        for c in nb['cells']:
            if c['cell_type']=='code':
                compile(''.join(c['source']),'notebook','exec')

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
