from __future__ import annotations

import ast
import json
import subprocess
import sys
import unittest
from pathlib import Path


REPOSITORY = Path(__file__).resolve().parents[1]
CODE = REPOSITORY / "code"


class PublicReleaseTests(unittest.TestCase):
    def test_all_python_files_parse(self) -> None:
        python_files = sorted(CODE.glob("*.py"))
        self.assertGreaterEqual(len(python_files), 12)
        for path in python_files:
            with self.subTest(path=path.name):
                ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    def test_required_analysis_scripts_are_present(self) -> None:
        required = {
            "calculate_plot_metrics.py",
            "extract_wsci_to_plots.py",
            "analyze_wsci_plot_relationships.py",
            "paper_final_wsci_analysis.py",
            "paper_final_nested_model_comparison.py",
            "paper_final_quality_estimator_sensitivity.py",
            "paper_final_repeated_spatial_partition_sensitivity.py",
            "paper_final_shapley_1000_bootstrap.py",
            "paper_final_aspect_codebook_analysis.py",
            "wsci_scale_matching_sensitivity.py",
        }
        self.assertTrue(required.issubset({path.name for path in CODE.glob("*.py")}))

    def test_expected_results_are_aggregate_only(self) -> None:
        path = REPOSITORY / "reference" / "expected_results.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(payload["primary_sample_n"], 1129)
        serialized = json.dumps(payload).lower()
        self.assertNotIn("longitude", serialized)
        self.assertNotIn("latitude", serialized)
        self.assertNotIn("plot_no", serialized)

    def test_privacy_audit_passes(self) -> None:
        completed = subprocess.run(
            [sys.executable, str(CODE / "audit_public_release.py")],
            cwd=REPOSITORY,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)


if __name__ == "__main__":
    unittest.main()
