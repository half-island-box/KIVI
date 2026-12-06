# coding=utf-8
"""CPU test for kivi_sink.bench.measure with a tiny stub KIVI model."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn

from kivi_sink.bench.measure import measure_layer_statistics
from tests.test_prototype import _StubLayer


class _FakeTokenizer:
    def __init__(self, vocab_size=64):
        self.vocab_size = vocab_size

    def __call__(
        self,
        text,
        truncation=True,
        max_length=128,
        return_tensors="pt",
        add_special_tokens=True,
    ):
        ids = [(ord(character) % 31) + 3 for character in text][:max_length]
        if add_special_tokens:
            ids = [1] + ids
        return SimpleNamespace(input_ids=torch.tensor([ids]))


class _TinyModel(nn.Module):
    def __init__(self, num_layers=2, hidden_size=32, vocab_size=64):
        super().__init__()
        self.model = SimpleNamespace(
            layers=nn.ModuleList([_StubLayer() for _ in range(num_layers)])
        )
        self.embed = nn.Embedding(vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, input_ids, use_cache=False, **kwargs):
        hidden = self.embed(input_ids)
        position_ids = torch.arange(input_ids.shape[1]).unsqueeze(0)
        for layer in self.model.layers:
            hidden, _, _ = layer.self_attn(
                hidden, position_ids=position_ids, use_cache=False
            )
        return SimpleNamespace(logits=self.head(hidden))


class MeasureTest(unittest.TestCase):
    def test_measures_a_l_and_e_l(self):
        torch.manual_seed(0)
        model = _TinyModel(num_layers=2)
        tokenizer = _FakeTokenizer()
        result = measure_layer_statistics(
            model,
            tokenizer,
            ["abcdefghijklmnop", "bcdefghijklm"],
            max_length=32,
            top_m=2,
            force_prefix=1,
            score_mode="residual",
        )
        self.assertEqual(result["num_layers"], 2)
        self.assertEqual(result["samples"], 2)
        self.assertEqual(len(result["a_l"]), 2)
        self.assertEqual(len(result["e_l"]), 2)
        for value in result["a_l"]:
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        for value in result["e_l"]:
            self.assertGreater(value, 0.0)

    def test_full_score_mode(self):
        model = _TinyModel(num_layers=1)
        result = measure_layer_statistics(
            model,
            _FakeTokenizer(),
            ["abcdefghijklmnop"],
            max_length=32,
            top_m=2,
            force_prefix=0,
            score_mode="full",
        )
        self.assertIsNotNone(result["e_l"])

    def test_scores_without_errors(self):
        model = _TinyModel(num_layers=1)
        result = measure_layer_statistics(
            model,
            _FakeTokenizer(),
            ["abcdefghijklmnop"],
            max_length=32,
            top_m=2,
            collect_errors=False,
        )
        self.assertEqual(len(result["a_l"]), 1)
        self.assertIsNone(result["e_l"])

    def test_skips_short_text(self):
        model = _TinyModel(num_layers=1)
        result = measure_layer_statistics(
            model,
            _FakeTokenizer(),
            ["ab", "x" * 16],
            max_length=32,
            top_m=4,
            force_prefix=2,
        )
        self.assertEqual(result["samples"], 1)

    def test_all_short_raises(self):
        model = _TinyModel(num_layers=1)
        with self.assertRaises(RuntimeError):
            measure_layer_statistics(
                model,
                _FakeTokenizer(),
                ["ab"],
                max_length=32,
                top_m=8,
                force_prefix=4,
            )

    def test_invalid_score_mode(self):
        model = _TinyModel(num_layers=1)
        with self.assertRaises(ValueError):
            measure_layer_statistics(
                model, _FakeTokenizer(), ["x" * 8], score_mode="nope"
            )


if __name__ == "__main__":
    unittest.main()
