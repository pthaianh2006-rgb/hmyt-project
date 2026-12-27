"""Synthetic corruption tests: never load patient-level data."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class OptimizedVerificationTests(unittest.TestCase):
    def run_fixture(self, optimized, corrupt):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            files = [
                'src/verify_kt3_aggregate.py',
                'results/kt3/preparation_receipt.json',
                'results/completed_20261211/chexpert_multitask/public/research_decision.json',
                'results/completed_20261211/retrain90/public/split_summary.json',
                'report/bai_kiem_tra/kiem_tra_lan_1.pdf',
                'report/bai_kiem_tra/kiem_tra_lan_2.md',
            ]
            for name in files:
                target = root/name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT/name, target)
            if corrupt == 'identity':
                (root/files[-2]).write_bytes(b'synthetic-corruption')
            elif corrupt == 'metric':
                path = root/files[2]
                data = json.loads(path.read_text(encoding='utf8'))
                data['original']['fnr'] = -1
                path.write_text(json.dumps(data), encoding='utf8')
            command = [sys.executable] + (['-O'] if optimized else []) + [str(root/files[0])]
            return subprocess.run(command, capture_output=True, text=True)

    def test_valid_snapshot_passes_with_and_without_optimization(self):
        for optimized in (False, True):
            with self.subTest(optimized=optimized):
                result = self.run_fixture(optimized, None)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(json.loads(result.stdout)['status'], 'PASSED')

    def test_corruption_fails_with_and_without_optimization(self):
        for optimized in (False, True):
            for corrupt in ('identity', 'metric'):
                with self.subTest(optimized=optimized, corrupt=corrupt):
                    result = self.run_fixture(optimized, corrupt)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertNotIn('"status": "PASSED"', result.stdout)


if __name__ == '__main__':
    unittest.main()
