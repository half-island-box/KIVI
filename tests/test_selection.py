# coding=utf-8
"""Unit tests for kivi_sink.selection (M2)."""

import unittest

import torch

from kivi_sink.selection import (
    attention_token_scores,
    key_norm_token_scores,
    oracle_token_scores,
    residual_tail_length,
    residual_upper_bound,
    select_tokens,
)


class SelectTokensTest(unittest.TestCase):
    def test_prefix_is_always_selected(self):
        scores = torch.tensor([100.0, 99.0, 1.0, 2.0, 3.0, 4.0])
        selection = select_tokens(scores, total_slots=4, force_prefix=2)
        self.assertEqual(selection.indices.tolist(), [0, 1, 4, 5])
        self.assertTrue(selection.mask.all())

    def test_only_prefix_when_slots_equal_prefix(self):
        selection = select_tokens(torch.arange(6.0), total_slots=2, force_prefix=2)
        self.assertEqual(selection.indices.tolist(), [0, 1])

    def test_prefix_larger_than_slots_is_rejected(self):
        with self.assertRaises(ValueError):
            select_tokens(torch.arange(6.0), total_slots=1, force_prefix=2)

    def test_slots_larger_than_sequence_is_rejected(self):
        with self.assertRaises(ValueError):
            select_tokens(torch.arange(6.0), total_slots=7, force_prefix=0)

    def test_max_position_excludes_residual_tail(self):
        scores = torch.tensor([0.1, 0.2, 1.0, 2.0, 3.0, 4.0])
        selection = select_tokens(
            scores,
            total_slots=3,
            force_prefix=0,
            max_position=4,
        )
        self.assertEqual(selection.indices.tolist(), [1, 2, 3])
        self.assertTrue(all(index < 4 for index in selection.indices.tolist()))

    def test_max_position_below_prefix_is_rejected(self):
        with self.assertRaises(ValueError):
            select_tokens(
                torch.arange(6.0), total_slots=1, force_prefix=2, max_position=1
            )

    def test_max_position_too_small_is_rejected(self):
        with self.assertRaises(ValueError):
            select_tokens(
                torch.arange(6.0), total_slots=4, force_prefix=0, max_position=3
            )

    def test_static_selection_respects_max_position(self):
        selection = select_tokens(
            torch.zeros(8),
            total_slots=3,
            force_prefix=0,
            mode="static",
            frozen=[1, 6, 7],
            max_position=5,
        )
        self.assertEqual(selection.indices.tolist(), [0, 1, 2])

    def test_residual_upper_bound_static_helpers(self):
        self.assertEqual(residual_tail_length(512, 128, "v"), 128)
        self.assertEqual(residual_tail_length(512, 128, "k"), 0)
        self.assertEqual(residual_tail_length(480, 128, "k"), 96)
        self.assertEqual(residual_tail_length(100, 128, "k"), 100)
        self.assertEqual(residual_upper_bound(512, 128, "v"), 384)
        self.assertEqual(residual_upper_bound(480, 128, "k"), 384)
        self.assertEqual(residual_upper_bound(100, 128, "v"), 0)

    def test_residual_selection_ignores_prefix_scores(self):
        # If the prefix were eligible, its huge scores would win.
        scores = torch.tensor([1000.0, 1000.0, 0.1, 0.2, 5.0])
        selection = select_tokens(scores, total_slots=3, force_prefix=2)
        self.assertEqual(selection.indices.tolist(), [0, 1, 4])

    def test_batch_with_padding_lengths(self):
        scores = torch.tensor(
            [
                [0.0, 0.0, 1.0, 2.0, 3.0, 4.0],
                [0.0, 0.0, 4.0, 3.0, 2.0, 99.0],  # last position is padding
            ]
        )
        selection = select_tokens(
            scores, total_slots=3, force_prefix=2, lengths=[6, 5]
        )
        self.assertEqual(selection.indices[0].tolist(), [0, 1, 5])
        self.assertEqual(selection.indices[1].tolist(), [0, 1, 2])

    def test_short_row_is_rejected(self):
        scores = torch.tensor([[1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
        with self.assertRaises(ValueError):
            select_tokens(scores, total_slots=4, force_prefix=2, lengths=[4, 3])

    def test_fixed_window_with_only_prefix_ignores_offset(self):
        selection = select_tokens(
            torch.zeros(3),
            total_slots=2,
            force_prefix=2,
            mode="fixed_window",
            offset=10,
        )
        self.assertEqual(selection.indices.tolist(), [0, 1])

    def test_random_is_seeded_and_unique(self):
        scores = torch.arange(20.0)
        first = select_tokens(scores, 6, force_prefix=2, mode="random", seed=3)
        second = select_tokens(scores, 6, force_prefix=2, mode="random", seed=3)
        third = select_tokens(scores, 6, force_prefix=2, mode="random", seed=4)
        self.assertEqual(first.indices.tolist(), second.indices.tolist())
        self.assertNotEqual(first.indices.tolist(), third.indices.tolist())
        chosen = first.indices.tolist()
        self.assertEqual(len(set(chosen)), len(chosen))
        self.assertEqual(chosen[:2], [0, 1])

    def test_first_mode(self):
        selection = select_tokens(torch.arange(6.0), 4, force_prefix=2, mode="first")
        self.assertEqual(selection.indices.tolist(), [0, 1, 2, 3])

    def test_fixed_window_without_prefix(self):
        selection = select_tokens(
            torch.arange(20.0),
            total_slots=10,
            force_prefix=0,
            mode="fixed_window",
            offset=2,
        )
        self.assertEqual(selection.indices.tolist(), list(range(2, 12)))

    def test_fixed_window_with_prefix(self):
        selection = select_tokens(
            torch.arange(20.0),
            total_slots=10,
            force_prefix=2,
            mode="fixed_window",
            offset=2,
        )
        self.assertEqual(selection.indices.tolist(), list(range(10)))

    def test_fixed_window_ignores_scores(self):
        scores = torch.zeros(20)
        scores[15] = 1e6
        selection = select_tokens(
            scores, total_slots=5, force_prefix=0, mode="fixed_window", offset=3
        )
        self.assertEqual(selection.indices.tolist(), [3, 4, 5, 6, 7])

    def test_fixed_window_rejects_overlap_and_overflow(self):
        with self.assertRaises(ValueError):
            select_tokens(
                torch.arange(20.0), 10, force_prefix=2,
                mode="fixed_window", offset=1,
            )
        with self.assertRaises(ValueError):
            select_tokens(
                torch.arange(20.0), 12, force_prefix=0,
                mode="fixed_window", offset=10,
            )
        with self.assertRaises(ValueError):
            select_tokens(
                torch.arange(20.0), 4, force_prefix=0,
                mode="fixed_window", offset=-1,
            )

    def test_single_row_shape(self):
        selection = select_tokens(torch.arange(5.0), 3, force_prefix=1)
        self.assertEqual(selection.indices.dim(), 1)
        self.assertEqual(selection.indices.tolist(), [0, 3, 4])

    def test_invalid_scores(self):
        with self.assertRaises(ValueError):
            select_tokens(torch.tensor([1.0, -1.0]), 1)
        with self.assertRaises(ValueError):
            select_tokens(torch.tensor([1.0, float("nan")]), 1)
        with self.assertRaises(ValueError):
            select_tokens(torch.arange(3.0), 1, mode="nope")


class ScoreSourceTest(unittest.TestCase):
    def test_attention_token_scores(self):
        weights = torch.zeros(1, 2, 4, 4)
        # Query 3 attends 0.5 to key 0 and 0.5 to key 3.
        weights[0, :, 3, 0] = 0.5
        weights[0, :, 3, 3] = 0.5
        scores = attention_token_scores(weights, query_fraction=0.25)
        self.assertAlmostEqual(float(scores[0, 0]), 0.5)
        self.assertAlmostEqual(float(scores[0, 3]), 0.5)
        self.assertAlmostEqual(float(scores.sum()), 1.0, places=6)

    def test_key_norm_scores(self):
        key = torch.zeros(1, 2, 3, 4)
        key[0, :, 1, 0] = 3.0
        scores = key_norm_token_scores(key)
        self.assertAlmostEqual(float(scores[0, 1]), 3.0)
        self.assertEqual(float(scores[0, 0]), 0.0)

    def test_oracle_product(self):
        attention = torch.tensor([0.1, 0.9, 0.0])
        errors = torch.tensor([10.0, 1.0, 5.0])
        scores = oracle_token_scores(attention, errors)
        self.assertTrue(
            torch.allclose(scores, torch.tensor([1.0, 0.9, 0.0]), atol=1e-6)
        )
        self.assertEqual(int(scores.argmax()), 0)

    def test_oracle_validates(self):
        with self.assertRaises(ValueError):
            oracle_token_scores(torch.ones(3), torch.tensor([1.0, -1.0, 1.0]))
        with self.assertRaises(ValueError):
            oracle_token_scores(torch.ones(3), torch.ones(4))


class StaticModeTest(unittest.TestCase):
    def test_static_uses_frozen_positions_and_backfills(self):
        scores = torch.zeros(1, 10)
        selection = select_tokens(
            scores,
            6,
            force_prefix=2,
            mode="static",
            frozen=[4, 6, 8, 99],
        )
        # 99 is out of range; slot 2 is the lowest unused position.
        self.assertEqual(
            selection.row(0).tolist(), [0, 1, 2, 4, 6, 8]
        )

    def test_static_short_sequence_backfills(self):
        scores = torch.zeros(1, 8)
        selection = select_tokens(
            scores,
            4,
            force_prefix=1,
            lengths=[5],
            mode="static",
            frozen=[10, 11],
        )
        self.assertEqual(selection.row(0).tolist(), [0, 1, 2, 3])

    def test_static_deduplicates_and_sorts(self):
        scores = torch.zeros(1, 12)
        selection = select_tokens(
            scores,
            5,
            force_prefix=0,
            mode="static",
            frozen=[7, 3, 7, 11, 3],
        )
        self.assertEqual(selection.row(0).tolist(), [0, 1, 3, 7, 11])

    def test_static_requires_frozen(self):
        with self.assertRaises(ValueError):
            select_tokens(torch.zeros(5), 2, mode="static")
        with self.assertRaises(ValueError):
            select_tokens(torch.zeros(5), 2, mode="static", frozen=[-1])

    def test_static_is_length_aware(self):
        scores = torch.zeros(3, 10)
        selection = select_tokens(
            scores,
            3,
            force_prefix=0,
            lengths=[10, 6, 3],
            mode="static",
            frozen=[1, 4, 8],
        )
        # Row 1 cannot reach position 8; row 2 can only reach position 1.
        self.assertEqual(selection.row(0).tolist(), [1, 4, 8])
        self.assertEqual(selection.row(1).tolist(), [0, 1, 4])
        self.assertEqual(selection.row(2).tolist(), [0, 1, 2])


if __name__ == "__main__":
    unittest.main()
