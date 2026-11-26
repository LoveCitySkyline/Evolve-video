import unittest
from evovideo_skill.paper.frozen_admission import decide, validate_assessment


def assessment(**changes):
    row = {"preference": "candidate", "magnitude": "material",
           "severe_new_failure": "not_observed", "unknown_could_reverse_preference": "no",
           "paired_evidence_basis": "Synthetic engineering observation only",
           "why_gain_dominates": "Fixture target supported without observed loss",
           "tradeoff_coverage": "explicit"}
    row.update(changes);return row


class FrozenAdmissionTests(unittest.TestCase):
    def test_material_gain_is_admitted_but_not_called_task_success(self):
        got = decide(assessment(), 1, 8)
        self.assertTrue(got["select_candidate"])
        self.assertFalse(got["task_success_claimed"])

    def test_slight_gain_unknown_severe_and_uncertainty_retain_fallback(self):
        for change in [{"magnitude": "slight"}, {"severe_new_failure": "undetermined"},
                       {"unknown_could_reverse_preference": "yes"}, {"tradeoff_coverage": "unknown"}]:
            self.assertFalse(decide(assessment(**change), 1, 8)["select_candidate"])

    def test_budget_rejection_does_not_rewrite_quality_or_cost(self):
        got = decide(assessment(), 5, 25)
        self.assertTrue(got["quality_admitted"])
        self.assertFalse(got["select_candidate"])
        self.assertEqual(got["selection_reason"], "budget_limit")

    def test_terminal_or_missing_is_not_synthetic_success(self):
        self.assertFalse(decide(None, 0, 0, provider_terminal=True)["select_candidate"])
        self.assertIsNone(decide(None, 0, 0)["quality_admitted"])

    def test_inconsistent_material_direction_requires_reviewer_resolution(self):
        with self.assertRaises(ValueError):
            validate_assessment(assessment(unknown_could_reverse_preference="yes"))
