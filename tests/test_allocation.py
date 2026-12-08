# coding=utf-8
"""Unit tests for kivi_sink.allocation and kivi_sink.config (M2/M4.5)."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from kivi_sink.allocation import (
    build_plan,
    component_scores,
    largest_remainder,
    normalize_component,
)
from kivi_sink.config import (
    BudgetPlan,
    fp_byte_budget,
    load_plan,
    save_plan,
)


class LargestRemainderTest(unittest.TestCase):
    def test_proportional_allocation(self):
        self.assertEqual(largest_remainder([1, 2, 3], 12), [2, 4, 6])

    def test_remainder_goes_to_largest_fraction(self):
        self.assertEqual(largest_remainder([1, 2, 3], 10), [2, 3, 5])

    def test_p_max_caps_and_redistributes(self):
        self.assertEqual(largest_remainder([1, 2, 3], 10, p_max=4), [2, 4, 4])

    def test_zero_scores_are_uniform(self):
        self.assertEqual(largest_remainder([0, 0, 0], 6), [2, 2, 2])

    def test_zero_budget(self):
        self.assertEqual(largest_remainder([1, 2], 0, p_min=0), [0, 0])

    def test_invalid_budgets(self):
        with self.assertRaises(ValueError):
            largest_remainder([1, 1], 1)  # below num_layers * p_min
        with self.assertRaises(ValueError):
            largest_remainder([1, 1], 5, p_max=2)  # above num_layers * p_max
        with self.assertRaises(ValueError):
            largest_remainder([-1, 2], 2)
        with self.assertRaises(ValueError):
            largest_remainder([1, float("nan")], 2)


class ComponentScoreTest(unittest.TestCase):
    def setUp(self):
        self.a_l = torch.tensor([0.1, 0.2, 0.3, 0.4])
        self.e_l = torch.tensor([0.4, 0.3, 0.2, 0.1])

    def test_attention_and_error_passthrough(self):
        self.assertTrue(
            torch.equal(component_scores("attention", a_l=self.a_l), self.a_l)
        )
        self.assertTrue(
            torch.equal(component_scores("quant_error", e_l=self.e_l), self.e_l)
        )

    def test_combined_zero_lambda_is_normalised_attention(self):
        combined = component_scores(
            "combined", a_l=self.a_l, e_l=self.e_l, lambda_=0.0
        )
        self.assertTrue(
            torch.allclose(combined, normalize_component(self.a_l, "a_l"))
        )

    def test_combined_prefers_high_attention_and_error(self):
        combined = component_scores(
            "combined", a_l=self.a_l, e_l=self.e_l, lambda_=1.0
        )
        self.assertGreater(float(combined[3]), float(combined[0]))

    def test_reverse_orders_low_attention_first(self):
        reverse = component_scores("reverse", a_l=self.a_l)
        self.assertGreater(float(reverse[0]), float(reverse[3]))

    def test_random_is_seeded(self):
        first = component_scores("random", num_layers=4, seed=7)
        second = component_scores("random", num_layers=4, seed=7)
        third = component_scores("random", num_layers=4, seed=8)
        self.assertTrue(torch.equal(first, second))
        self.assertFalse(torch.equal(first, third))

    def test_uniform_with_num_layers(self):
        self.assertEqual(
            component_scores("uniform", num_layers=4).tolist(), [1.0] * 4
        )

    def test_missing_inputs(self):
        with self.assertRaises(ValueError):
            component_scores("attention")
        with self.assertRaises(ValueError):
            component_scores("combined", a_l=self.a_l)
        with self.assertRaises(ValueError):
            component_scores("uniform")  # no size hint


class BuildPlanTest(unittest.TestCase):
    def _plan(self, metric, total=16, lambda_=0.5):
        a_l = [0.1, 0.2, 0.3, 0.4]
        e_l = [0.4, 0.3, 0.2, 0.1]
        return build_plan(
            model="test/model",
            calibration_set="narrativeqa",
            metric=metric,
            total_budget=total,
            num_layers=4,
            a_l=a_l,
            e_l=e_l,
            lambda_=lambda_,
            force_prefix=2,
            R=8,
            score_mode="residual",
        )

    def test_all_strategies_share_the_same_budget(self):
        plans = [self._plan(metric) for metric in (
            "uniform", "random", "reverse", "attention", "quant_error",
            "combined",
        )]
        byte_budgets = {
            fp_byte_budget(plan, k_token_bytes=16, v_token_bytes=16)
            for plan in plans
        }
        self.assertEqual(len(byte_budgets), 1)
        for plan in plans:
            self.assertEqual(sum(plan.P), 16)
            self.assertEqual(
                plan.B, [2 + p + 8 for p in plan.P]
            )
            self.assertEqual(plan.B_total, sum(plan.B))

    def test_zero_budget(self):
        plan = build_plan(
            model="m",
            calibration_set="c",
            metric="uniform",
            total_budget=0,
            num_layers=4,
            force_prefix=2,
            R=8,
        )
        self.assertEqual(plan.P, [0, 0, 0, 0])
        plan.validate(num_layers=4)

    def test_requires_error_scores(self):
        with self.assertRaises(ValueError):
            build_plan(
                model="m",
                calibration_set="c",
                metric="quant_error",
                total_budget=4,
                num_layers=4,
                a_l=[1, 1, 1, 1],
            )

    def test_rejects_too_small_budget(self):
        with self.assertRaises(ValueError):
            build_plan(
                model="m",
                calibration_set="c",
                metric="uniform",
                total_budget=3,
                num_layers=4,
            )


class BudgetPlanSerialisationTest(unittest.TestCase):
    def _plan(self):
        return build_plan(
            model="test/model",
            calibration_set="narrativeqa",
            metric="combined",
            total_budget=8,
            num_layers=4,
            a_l=[0.1, 0.2, 0.3, 0.4],
            e_l=[0.4, 0.3, 0.2, 0.1],
            lambda_=0.5,
            force_prefix=2,
            R=8,
        )

    def test_json_roundtrip(self):
        plan = self._plan()
        payload = plan.to_dict()
        self.assertEqual(payload["lambda"], 0.5)
        self.assertEqual(payload["schema_version"], 2)
        self.assertEqual(payload["B"], plan.B)
        self.assertEqual(payload["B_total"], plan.B_total)
        restored = BudgetPlan.from_dict(payload)
        self.assertEqual(restored.to_dict(), payload)

    def test_save_and_load(self):
        plan = self._plan()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "plan.json"
            save_plan(plan, path)
            self.assertEqual(load_plan(path).to_dict(), plan.to_dict())
            self.assertEqual(
                json.loads(path.read_text())["total_budget"], 8
            )

    def test_validation_errors(self):
        plan = self._plan()
        broken = BudgetPlan.from_dict(plan.to_dict())
        broken.P[0] += 1
        with self.assertRaises(ValueError):
            broken.validate(num_layers=4)

    def test_reads_v1_plans_with_sd_split(self):
        payload = self._plan().to_dict()
        payload["schema_version"] = 1
        payload.pop("B")
        payload.pop("B_total")
        payload["S"] = [max(0, p - 1) for p in payload["P"]]
        payload["D"] = [min(1, p) for p in payload["P"]]
        payload["eta"] = 0.1
        migrated = BudgetPlan.from_dict(payload)
        self.assertEqual(migrated.P, payload["P"])
        self.assertEqual(
            migrated.notes.get("migrated_from_schema_version"), 1
        )
        self.assertFalse(hasattr(migrated, "D"))

    def test_unknown_fields_are_rejected(self):
        payload = self._plan().to_dict()
        payload["typo"] = 1
        with self.assertRaises(ValueError):
            BudgetPlan.from_dict(payload)


if __name__ == "__main__":
    unittest.main()
