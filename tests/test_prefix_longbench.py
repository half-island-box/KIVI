# coding=utf-8
"""LongBench pre-forward hook test (M4.5 stage 3).

Skipped when ``transformers`` is unavailable (the module is loaded on the GPU
host); the hook contract is exercised with a stub tokenizer/model.
"""

import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
HAS_TRANSFORMERS = importlib.util.find_spec("transformers") is not None


class _Batch(dict):
    def to(self, device):
        return self

    @property
    def input_ids(self):
        return self["input_ids"]


class _StubTokenizer:
    def __call__(self, text, truncation=False, return_tensors="pt"):
        ids = torch.tensor([[1, 2, 3]])
        return _Batch(
            input_ids=ids, attention_mask=torch.ones_like(ids)
        )

    def decode(self, ids, skip_special_tokens=True):
        return "answer"


class _StubModel:
    def generate(self, **kwargs):
        return torch.tensor([[1, 2, 3, 4, 5]])


@unittest.skipUnless(
    HAS_TRANSFORMERS, "pred_long_bench needs transformers"
)
class PreForwardHookTest(unittest.TestCase):
    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "pred_long_bench_for_tests", REPO_ROOT / "pred_long_bench.py"
        )
        self.module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = self.module
        spec.loader.exec_module(self.module)

    def test_pre_forward_receives_input_ids(self):
        calls = []
        out = io.StringIO()
        data = [
            {
                "input": "question",
                "answers": ["a"],
                "all_classes": None,
                "length": 10,
            }
        ]

        def hook(model, input_ids):
            calls.append(input_ids.tolist())

        self.module.get_pred(
            _StubModel(),
            _StubTokenizer(),
            data,
            max_length=8,
            max_gen=2,
            prompt_format="{input}",
            dataset="trec",
            device=torch.device("cpu"),
            model_name="stub",
            out_file=out,
            pre_forward=hook,
        )
        self.assertEqual(calls, [[[1, 2, 3]]])
        record = json.loads(out.getvalue().strip())
        self.assertEqual(record["pred"], "answer")

    def test_without_hook_still_works(self):
        out = io.StringIO()
        self.module.get_pred(
            _StubModel(),
            _StubTokenizer(),
            [{"input": "q", "answers": ["a"], "all_classes": None, "length": 1}],
            max_length=8,
            max_gen=2,
            prompt_format="{input}",
            dataset="trec",
            device=torch.device("cpu"),
            model_name="stub",
            out_file=out,
        )
        self.assertTrue(out.getvalue().strip())


if __name__ == "__main__":
    unittest.main()
