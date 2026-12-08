# coding=utf-8
"""CPU tests for the static-only M4 registry and options builder (M4.5)."""

import unittest

from kivi_sink.allocation import build_plan
from types import SimpleNamespace

from kivi_sink.bench.m4 import (
    M4_MODES,
    M4Mode,
    build_layer_options,
    ensure_decode_retired,
    get_mode,
    mode_metadata,
    no_plan_options,
)


def _plan(num_layers=4, total_budget=32, force_prefix=2, residual=8):
    return build_plan(
        model="stub",
        calibration_set="unit-test",
        metric="attention",
        total_budget=total_budget,
        num_layers=num_layers,
        a_l=[1.0, 2.0, 3.0, 4.0][:num_layers],
        force_prefix=force_prefix,
        R=residual,
    )


class RegistryTest(unittest.TestCase):
    def test_keys_are_unique_and_static(self):
        keys = [mode.key for mode in M4_MODES]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertEqual(set(keys), {"kivi_default", "combined_static"})
        self.assertFalse(any(mode.dynamic for mode in M4_MODES))

    def test_get_mode(self):
        self.assertEqual(get_mode("combined_static").prefill, "P")
        self.assertEqual(get_mode("kivi_default").prefill, "none")
        with self.assertRaises(KeyError):
            get_mode("nope")

    def test_retired_dynamic_modes_are_gone(self):
        for key in (
            "dynamic_immediate",
            "dynamic_score_rank",
            "dynamic_threshold",
            "dynamic_key_norm",
        ):
            with self.assertRaises(KeyError):
                get_mode(key)

    def test_mode_rejects_dynamic_prefill(self):
        with self.assertRaises(ValueError):
            M4Mode(key="bad", label="bad", prefill="S")

    def test_retired_decode_flags_fail_loudly(self):
        defaults = SimpleNamespace(
            decode_threshold=0.0,
            decode_obs_window=None,
            decode_score_decay=1.0,
            decode_reorder_every=0,
        )
        ensure_decode_retired(defaults)  # no-op
        for overrides in (
            {"decode_threshold": 0.5},
            {"decode_obs_window": 32},
            {"decode_score_decay": 0.9},
            {"decode_reorder_every": 1},
        ):
            args = SimpleNamespace(**{**vars(defaults), **overrides})
            with self.assertRaises(SystemExit):
                ensure_decode_retired(args)


class OptionsTest(unittest.TestCase):
    def test_combined_static_matches_m3_method_budget(self):
        plan = _plan()
        options = build_layer_options(plan, "combined_static")
        self.assertEqual(len(options), len(plan.P))
        for option, total in zip(options, plan.P):
            self.assertEqual(option.budget, plan.force_prefix + total)
            self.assertEqual(option.residual_side, "v")

    def test_budget_uses_fp_inside_b_l(self):
        plan = _plan()
        options = build_layer_options(plan, "combined_static")
        for option, budget in zip(options, plan.B):
            # ``budget`` only covers prefill slots (R is KIVI's own window).
            self.assertEqual(option.budget, budget - plan.R)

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

    def test_force_prefix_override(self):
        plan = _plan()
        options = build_layer_options(plan, "combined_static", force_prefix=1)
        for option, total in zip(options, plan.P):
            self.assertEqual(option.budget, 1 + total)
            self.assertEqual(option.force_prefix, 1)


class MetadataTest(unittest.TestCase):
    def test_static_metadata_and_b_total(self):
        plan = _plan()
        payload = mode_metadata(
            plan,
            "combined_static",
            residual_length=8,
            num_kv_heads=2,
            head_dim=4,
        )
        self.assertEqual(payload["prefill"], "P")
        self.assertEqual(payload["dynamic_slots"], 0)
        self.assertEqual(
            payload["prefill_slots"],
            len(plan.P) * plan.force_prefix + sum(plan.P),
        )
        self.assertEqual(payload["total_slots"], payload["prefill_slots"])
        self.assertEqual(payload["B_total"], plan.B_total)
        self.assertEqual(payload["P_total"], sum(plan.P))
        self.assertEqual(payload["force_prefix"], plan.force_prefix)
        self.assertEqual(payload["residual_length"], 8)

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
