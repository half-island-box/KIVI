# coding=utf-8
"""CPU tests for the M2 oracle runner wiring (no model, no GPU)."""

import importlib.util
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from kivi_sink.prototype import LayerOptions, enable_fake_quant
from tests.test_prototype import _StubLayer

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "m2_oracle.py"
_spec = importlib.util.spec_from_file_location("m2_oracle", SCRIPT)
m2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m2)


def _args(**overrides):
    values = dict(
        model_name_or_path="test/model",
        calibration_jsonl=None,
        longbench_task="narrativeqa",
        skip_calibration=False,
        total_budget=8,
        lambda_=0.5,
        eta=0.25,
        force_prefix=2,
        residual_length=128,
        score_mode="residual",
        seed=0,
        p_max=None,
        no_normalize_components=False,
        selection="attention",
        selection_offset=2,
        query_fraction=0.25,
        prefill_length=512,
    )
    values.update(overrides)
    return Namespace(**values)


class RunnerWiringTest(unittest.TestCase):
    def test_parse_configs(self):
        self.assertEqual(m2._parse_configs("baseline, uniform"), ["baseline", "uniform"])
        with self.assertRaises(SystemExit):
            m2._parse_configs("nope")
        # Token-selection modes must not be passed through --configs.
        with self.assertRaises(SystemExit):
            m2._parse_configs("oracle")

    def test_load_vector_simple_and_m1(self):
        with tempfile.TemporaryDirectory() as tmp:
            simple = Path(tmp) / "scores.json"
            simple.write_text(json.dumps({"a_l": [0.1, 0.2]}))
            self.assertEqual(
                m2._load_vector(str(simple), "a_l", force_prefix=2, score_mode="residual"),
                [0.1, 0.2],
            )

            m1 = Path(tmp) / "m1.json"
            m1.write_text(
                json.dumps(
                    {
                        "layers": [
                            {"exact_A_mean": 0.5, "exact_A_resid_mean": 0.1},
                            {"exact_A_mean": 0.6, "exact_A_resid_mean": 0.2},
                        ]
                    }
                )
            )
            self.assertEqual(
                m2._load_vector(str(m1), "a_l", force_prefix=2, score_mode="residual"),
                [0.1, 0.2],
            )
            self.assertEqual(
                m2._load_vector(str(m1), "a_l", force_prefix=0, score_mode="full"),
                [0.5, 0.6],
            )

    def test_load_vector_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.json"
            path.write_text(json.dumps({"layers": [{"x": 1}]}))
            with self.assertRaises(SystemExit):
                m2._load_vector(str(path), "a_l", force_prefix=0, score_mode="full")

    def test_build_plans(self):
        plans = m2._build_plans(
            _args(), 4, [0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1],
            ["baseline", "uniform", "attention", "combined"],
        )
        self.assertNotIn("baseline", plans)
        self.assertEqual(set(plans), {"uniform", "attention", "combined"})
        for plan in plans.values():
            self.assertEqual(sum(plan.P), 8)
            self.assertEqual(plan.force_prefix, 2)
            self.assertEqual(plan.B, [2 + p + 128 for p in plan.P])

    def test_build_plan_missing_scores(self):
        with self.assertRaises(SystemExit):
            m2._build_plans(_args(), 4, None, None, ["attention"])

    def test_options_include_force_prefix(self):
        plans = m2._build_plans(
            _args(), 4, [1, 1, 1, 1], [1, 1, 1, 1], ["uniform"]
        )
        options = m2._options_for(plans["uniform"], _args(), 4)
        self.assertEqual(len(options), 4)
        for option, dynamic in zip(options, plans["uniform"].P):
            self.assertIsInstance(option, LayerOptions)
            self.assertEqual(option.budget, 2 + dynamic)
            self.assertEqual(option.force_prefix, 2)

    def test_all_prefill_options(self):
        options = m2._all_prefill_options(_args(prefill_length=64), 3)
        self.assertEqual(len(options), 3)
        for option in options:
            self.assertEqual(option.budget, 64)
            self.assertEqual(option.mode, "first")

    def test_fixed_window_options(self):
        plans = m2._build_plans(
            _args(force_prefix=0, total_budget=8, selection="fixed_window"),
            4,
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            ["uniform"],
        )
        options = m2._options_for(
            plans["uniform"],
            _args(force_prefix=0, total_budget=8, selection="fixed_window"),
            4,
        )
        for option in options:
            self.assertEqual(option.mode, "fixed_window")
            self.assertEqual(option.offset, 2)
            self.assertEqual(option.budget, 2)
            self.assertEqual(option.force_prefix, 0)


class _TinyCausalModel(nn.Module):
    """Minimal decoder used to exercise the runner's PPL loop on CPU."""

    def __init__(self, num_layers=2, hidden_size=32, vocab_size=64):
        super().__init__()
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_StubLayer() for _ in range(num_layers)])
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        input_ids,
        past_key_values=None,
        use_cache=True,
        attention_mask=None,
        **kwargs,
    ):
        hidden = self.embed(input_ids)
        batch, seq_len = input_ids.shape
        past_len = past_key_values[0][-1] if past_key_values is not None else 0
        position_ids = torch.arange(past_len, past_len + seq_len).unsqueeze(0)
        next_cache = []
        for index, layer in enumerate(self.model.layers):
            past = past_key_values[index] if past_key_values is not None else None
            hidden, _, cache = layer.self_attn(
                hidden,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past,
                use_cache=use_cache,
            )
            next_cache.append(cache)
        return SimpleNamespace(
            logits=self.head(hidden),
            past_key_values=tuple(next_cache) if use_cache else None,
        )


class PplLoopTest(unittest.TestCase):
    def test_ppl_loop_runs_with_protection(self):
        torch.manual_seed(0)
        model = _TinyCausalModel(num_layers=2)
        enable_fake_quant(
            model,
            [LayerOptions(budget=4, force_prefix=2) for _ in range(2)],
        )
        segments = [
            [(index * 7 + offset) % 64 for offset in range(16)]
            for index in range(2)
        ]
        args = Namespace(
            prefill_length=8,
            decode_length=8,
            batch_size=2,
        )
        record = m2._run_ppl(model, segments, args, torch.device("cpu"))
        self.assertGreater(record["ppl"], 0.0)
        self.assertEqual(record["tokens"], 16)
        self.assertLess(record["seconds"], 60)

    def _run_with_prefix(self, segments):
        from kivi_sink.prefix_registry import PrefixEntry

        model = _TinyCausalModel(num_layers=2)
        enable_fake_quant(
            model,
            [LayerOptions(budget=4, force_prefix=2) for _ in range(2)],
        )
        args = Namespace(
            prefill_length=8,
            decode_length=8,
            batch_size=2,
            prefix_entry=PrefixEntry(
                model_id="m",
                template_hash="t",
                calibration_hash="c",
                fp=2,
                prefix_token_ids=[3, 4],
            ),
        )
        return m2._run_ppl(model, segments, args, torch.device("cpu"))

    def test_ppl_loop_applies_matching_prefix(self):
        segments = [
            [3, 4] + [(index * 7 + offset) % 60 for offset in range(14)]
            for index in range(2)
        ]
        record = self._run_with_prefix(segments)
        self.assertEqual(record["prefix"]["entry_fp"], 2)
        self.assertEqual(record["prefix"]["matched_sequences"], 2)
        self.assertEqual(record["prefix"]["used_fp"], {"2": 2})

    def test_ppl_loop_degrades_on_prefix_mismatch(self):
        segments = [
            [5, 6] + [(index * 7 + offset) % 60 for offset in range(14)]
            for index in range(2)
        ]
        record = self._run_with_prefix(segments)
        self.assertEqual(record["prefix"]["degraded_sequences"], 2)
        self.assertEqual(record["prefix"]["used_fp"], {"0": 2})


if __name__ == "__main__":
    unittest.main()
