import unittest

from experiment import analyze, holm, risk_difference, wilson


class ExperimentTest(unittest.TestCase):
    def test_effect_uncertainty_and_holm(self):
        result = risk_difference(30, 100, 50, 100, alpha=0.05)
        self.assertAlmostEqual(result["difference"], 0.2)
        self.assertLess(result["ci_low"], 0.2)
        self.assertGreater(result["ci_high"], 0.2)
        self.assertGreater(result["ci_low"], 0)
        self.assertEqual(holm([0.03, 0.01, 0.04]), [0.06, 0.03, 0.06])
        self.assertEqual(wilson(0, 10, 0.05)[0], 0)
        self.assertEqual(risk_difference(0, 10, 0, 10, alpha=0.05)["p_value"], 1)

    def test_input_cannot_be_overwritten(self):
        import subprocess
        import sys
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "assignments.csv"
            fixture = "unit_id,arm,aware\n1,control,1\n2,treatment,0\n"
            source.write_text(fixture)
            script = Path(__file__).resolve().parents[1] / "experiment.py"
            result = subprocess.run(
                [sys.executable, script, source, "--metric", "aware", "--output", source],
                check=False, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 2)
            self.assertIn("different files", result.stderr)
            self.assertEqual(source.read_text(), fixture)

    def test_sample(self):
        import csv
        from pathlib import Path

        with (Path(__file__).resolve().parents[1] / "sample/assignments.csv").open() as stream:
            metrics = analyze(csv.DictReader(stream), ["aware", "click"], 0.05, 0.5)["metrics"]
        self.assertAlmostEqual(metrics["aware"]["holm_p_value"], 0.00778483)
        self.assertAlmostEqual(metrics["aware"]["ci_low"], 0.06422328)
        self.assertTrue(metrics["aware"]["statistically_detected"])
        self.assertFalse(metrics["click"]["statistically_detected"])

    def test_sparse(self):
        result = risk_difference(0, 20, 2, 20, alpha=0.05)
        self.assertIsNone(result["p_value"])
        self.assertFalse(result["large_sample_test_supported"])

    def test_duplicate_assignment_rejected(self):
        records = [{"unit_id": "one", "arm": "control", "aware": "1"},
                   {"unit_id": "one", "arm": "treatment", "aware": "0"}]
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            analyze(records, ["aware"], 0.05, 0.5)

    def test_srm_filters_conclusion_and_reports_missing(self):
        records = [{"unit_id": str(i), "arm": "control" if i < 90 else "treatment",
                    "aware": "" if i == 0 else str(i % 2)} for i in range(100)]
        report = analyze(records, ["aware"], 0.05, 0.5)
        self.assertTrue(report["allocation"]["mismatch"])
        self.assertEqual(report["metrics"]["aware"]["missing"]["control"], 1)
        self.assertFalse(report["metrics"]["aware"]["statistically_detected"])
        self.assertFalse(report["diagnostics"]["can_interpret"])

    def test_missing_outcomes_block_interpretation_even_without_srm(self):
        records = [{"unit_id": str(i), "arm": "control" if i < 10 else "treatment",
                    "aware": "" if i == 0 else str(i % 2)} for i in range(20)]
        report = analyze(records, ["aware"], 0.05, 0.5)
        self.assertFalse(report["allocation"]["mismatch"])
        self.assertFalse(report["diagnostics"]["can_interpret"])
        self.assertEqual(report["metrics"]["aware"]["observed"]["control"], 9)


if __name__ == "__main__":
    unittest.main()
