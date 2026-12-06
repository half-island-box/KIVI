# coding=utf-8
"""CPU tests for the M4 mode registry, budget split and options builder."""

import unittest

from kivi_sink.allocation import build_plan
from kivi_sink.bench.m4 import (
    M4_MODES,
    M4Mode,
    build_layer_options,
    get_mode,
    mode_metadata,
    no_plan_options,
)


def _plan(num_layers=4, total_budget=32, eta=0.25, force_prefix=2, residual=8):
    return build_plan(
        model="stub",
        calibration_set="unit-test",
        metric="attention",
        total_budget=total_budget,
        num_layers=num_layers,
        a_l=[1.0, 2.0, 3.0, 4.0][:num_layers],
        eta=eta,
        force_prefix=force_prefix,
        R=residual,
    )


class RegistryTest(unittest.TestCase):
    def test_keys_are_unique(self):
        keys = [mode.key for mode in M4_MODES]
        self.assertEqual(len(keys), len(set(keys)))

    def test_get_mode(self):
        self.assertTrue(get_mode("dynamic_score_rank").dynamic)
        self.assertEqual(get_mode("combined_static").prefill, "P")
        with self.assertRaises(KeyError):
            get_mode("nope")

    def test_dynamic_modes_require_policy(self):
        with self.assertRaises(ValueError):
            M4Mode(key="bad", label="bad", prefill="S")
        with self.assertRaises(ValueError):
            M4Mode(key="bad", label="bad", prefill="P", policy="threshold")

    def test_immediate_mode_has_zero_window(self):
        self.assertEqual(get_mode("dynamic_immediate").obs_window, 0)
        self.assertIsNone(get_mode("dynamic_score_rank").obs_window)


class OptionsTest(unittest.TestCase):
    def test_combined_static_matches_m3_method_budget(self):
        plan = _plan()
        options = build_layer_options(plan, "combined_static")
        self.assertEqual(len(options), len(plan.P))
        for option, total in zip(options, plan.P):
            self.assertEqual(option.budget, plan.force_prefix + total)
            self.assertIsNone(option.decode_policy)
            self.assertEqual(option.decode_slots, 0)

    def test_dynamic_row_moves_d_slots_from_prefill(self):
        plan = _plan()
        options = build_layer_options(plan, "dynamic_score_rank")
        for option, total, static, dynamic in zip(
            options, plan.P, plan.S, plan.D
        ):
            self.assertEqual(option.budget, plan.force_prefix + static)
            self.assertEqual(option.decode_slots, dynamic)
            self.assertEqual(option.decode_policy, "score_rank")
            self.assertEqual(option.budget + option.decode_slots,
                             plan.force_prefix + total)
            self.assertIsNone(option.decode_obs_window)

    def test_dynamic_rows_share_total_slots(self):
        plan = _plan()
        combined = build_layer_options(plan, "combined_static")
        dynamic = build_layer_options(plan, "dynamic_score_rank")
        self.assertEqual(
            sum(option.budget for option in combined),
            sum(option.budget + option.decode_slots for option in dynamic),
        )

    def test_threshold_and_key_norm_options(self):
        plan = _plan()
        threshold = build_layer_options(plan, "dynamic_threshold")
        self.assertTrue(all(option.decode_policy == "threshold"
                            for option in threshold))
        proxy = build_layer_options(plan, "dynamic_key_norm")
        self.assertTrue(all(option.decode_score_mode == "key_norm"
                            for option in proxy))

    def test_immediate_row(self):
        plan = _plan()
        options = build_layer_options(plan, "dynamic_immediate")
        self.assertTrue(all(option.decode_obs_window == 0 for option in options))

    def test_obs_window_override(self):
        plan = _plan()
        options = build_layer_options(
            plan, "dynamic_score_rank", decode_obs_window=32
        )
        self.assertTrue(
            all(option.decode_obs_window == 32 for option in options)
        )
        # The explicit immediate ablation keeps obs_window=0.
        immediate = build_layer_options(
            plan, "dynamic_immediate", decode_obs_window=32
        )
        self.assertTrue(
            all(option.decode_obs_window == 0 for option in immediate)
        )
        with self.assertRaises(ValueError):
            build_layer_options(
                plan, "dynamic_score_rank", decode_obs_window=-1
            )
        # Static rows have no decode policy and must not inherit the override.
        combined = build_layer_options(
            plan, "combined_static", decode_obs_window=32
        )
        self.assertTrue(
            all(option.decode_obs_window is None for option in combined)
        )

    def test_no_plan_options(self):
        options = no_plan_options("kivi_default", 4)
        self.assertEqual(len(options), 4)
        self.assertTrue(all(option.budget == 0 for option in options))
        with self.assertRaises(ValueError):
            no_plan_options("combined_static", 4)

    def test_static_selection_requires_positions(self):
        plan = _plan()
        with self.assertRaises(ValueError):
            build_layer_options(plan, "combined_static", selection="static")
        positions = [[0, 1, 2]] * len(plan.P)
        options = build_layer_options(
            plan, "combined_static", selection="static", static_positions=positions
        )
        self.assertEqual(options[0].static_positions, [0, 1, 2])


class MetadataTest(unittest.TestCase):
    def test_fair_budget_across_modes(self):
        plan = _plan()
        combined = mode_metadata(
            plan,
            "combined_static",
            residual_length=8,
            num_kv_heads=2,
            head_dim=4,
        )
        dynamic = mode_metadata(
            plan,
            "dynamic_score_rank",
            residual_length=8,
            num_kv_heads=2,
            head_dim=4,
        )
        self.assertEqual(combined["total_slots"], dynamic["total_slots"])
        self.assertEqual(combined["total_slots"], dynamic["fair_budget_slots"])
        self.assertGreater(dynamic["dynamic_slots"], 0)
        self.assertGreater(dynamic["decode_overhead_bytes_total"], 0)
        self.assertNotIn("decode_overhead_bytes_total", combined)

    def test_obs_window_override_metadata(self):
        plan = _plan()
        payload = mode_metadata(
            plan,
            "dynamic_score_rank",
            residual_length=8,
            num_kv_heads=2,
            head_dim=4,
            decode_obs_window=16,
        )
        self.assertEqual(payload["obs_window"], 16)
        default = mode_metadata(
            plan,
            "dynamic_score_rank",
            residual_length=8,
            num_kv_heads=2,
            head_dim=4,
        )
        self.assertIsNone(default["obs_window"])

    def test_kivi_default_has_no_slots(self):
        plan = _plan()
        payload = mode_metadata(
            plan,
            "kivi_default",
            residual_length=8,
            num_kv_heads=2,
            head_dim=4,
        )
        self.assertEqual(payload["total_slots"], 0)
        self.assertEqual(payload["protected_bytes_total"], 0)


if __name__ == "__main__":
    unittest.main()
