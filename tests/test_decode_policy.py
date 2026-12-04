# coding=utf-8
"""CPU tests for the M4 decode policy decisions (no model)."""

import unittest

import torch

from kivi_sink.decode_policy import (
    DecodePolicyConfig,
    gather_attention_scores,
    key_norm_token_scores,
    normalize_policy,
    normalize_score_mode,
    rank_decisions,
    reorder_order,
    threshold_decisions,
    update_running_scores,
)


class PolicyNameTest(unittest.TestCase):
    def test_aliases_and_off(self):
        self.assertEqual(normalize_policy("threshold_only"), "threshold")
        self.assertEqual(normalize_policy("score-rank"), "score_rank")
        self.assertIsNone(normalize_policy("off"))
        self.assertIsNone(normalize_policy(None))
        with self.assertRaises(ValueError):
            normalize_policy("magic")

    def test_score_modes(self):
        self.assertEqual(normalize_score_mode("exact"), "attention")
        self.assertEqual(normalize_score_mode("proxy"), "key_norm")
        with self.assertRaises(ValueError):
            normalize_score_mode("l2")


class ConfigTest(unittest.TestCase):
    def test_defaults_resolve_to_residual(self):
        config = DecodePolicyConfig().validate(residual_length=128)
        self.assertEqual(config.resolved_obs_window(128), 128)
        self.assertEqual(config.capacity, 0)

    def test_immediate_window(self):
        config = DecodePolicyConfig(obs_window=0).validate(residual_length=128)
        self.assertEqual(config.resolved_obs_window(128), 0)

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            DecodePolicyConfig(capacity=-1).validate()
        with self.assertRaises(ValueError):
            DecodePolicyConfig(obs_window=-1).validate()
        with self.assertRaises(ValueError):
            DecodePolicyConfig(threshold=-0.1).validate()
        with self.assertRaises(ValueError):
            DecodePolicyConfig(score_decay=0.0).validate()
        with self.assertRaises(ValueError):
            DecodePolicyConfig(reorder_every=-1).validate()
        with self.assertRaises(ValueError):
            DecodePolicyConfig(policy="off")


class ScoreCollectionTest(unittest.TestCase):
    def test_gather_attention_scores(self):
        # [batch=1, heads=2, query=1, key=4]
        head0 = torch.tensor([0.1, 0.2, 0.3, 0.4])
        head1 = torch.tensor([0.4, 0.3, 0.2, 0.1])
        probs = torch.stack([head0, head1]).reshape(1, 2, 1, 4)
        positions = torch.tensor([[0, 2]])
        scores = gather_attention_scores(probs, positions)
        self.assertTrue(torch.allclose(scores, torch.tensor([[0.25, 0.25]])))

    def test_gather_uses_newest_query(self):
        # [batch=1, heads=2, query=2, key=2]; the last query row is scored.
        probs = torch.tensor(
            [
                [
                    [[0.0, 1.0], [0.2, 0.8]],
                    [[1.0, 0.0], [0.1, 0.9]],
                ]
            ]
        )
        scores = gather_attention_scores(probs, torch.tensor([1]))
        self.assertTrue(torch.allclose(scores, torch.tensor([[0.85]])))

    def test_gather_rejects_bad_positions(self):
        probs = torch.full((1, 1, 1, 3), 1.0 / 3.0)
        with self.assertRaises(ValueError):
            gather_attention_scores(probs, torch.tensor([3]))

    def test_running_scores_decay_and_mask(self):
        previous = torch.tensor([[1.0, 2.0]])
        contribution = torch.tensor([[0.5, 0.5]])
        valid = torch.tensor([[True, False]])
        updated = update_running_scores(previous, contribution, valid, decay=0.5)
        self.assertTrue(torch.allclose(updated, torch.tensor([[1.0, 2.0]])))
        updated = update_running_scores(previous, contribution, None, decay=1.0)
        self.assertTrue(torch.allclose(updated, torch.tensor([[1.5, 2.5]])))

    def test_key_norm_scores(self):
        key = torch.tensor([[[[3.0, 4.0]], [[0.0, 2.0]]]])  # [1,2,1,2]
        scores = key_norm_token_scores(key)
        expected = (5.0 + 2.0) / 2.0
        self.assertTrue(torch.allclose(scores, torch.tensor([[expected]])))


class DecisionTest(unittest.TestCase):
    def test_threshold_requires_free_slot(self):
        scores = torch.tensor([0.2, 0.2, 0.01])
        has_free = torch.tensor([True, False, True])
        keep = threshold_decisions(scores, has_free, threshold=0.1)
        self.assertEqual(keep.tolist(), [True, False, False])

    def test_threshold_is_inclusive(self):
        keep = threshold_decisions(
            torch.tensor([0.1]), torch.tensor([True]), threshold=0.1
        )
        self.assertTrue(keep.item())

    def test_rank_admits_into_free_slot(self):
        keep, evict = rank_decisions(
            torch.tensor([0.5]),
            torch.tensor([[0.0, 0.0]]),
            torch.tensor([[False, False]]),
        )
        self.assertTrue(keep.item())
        self.assertEqual(evict.item(), -1)

    def test_rank_uses_partially_free_slots(self):
        # One slot occupied, one empty: any candidate takes the empty slot,
        # even when it is below the occupied slot's score.
        keep, evict = rank_decisions(
            torch.tensor([0.1]),
            torch.tensor([[0.9, 0.0]]),
            torch.tensor([[True, False]]),
        )
        self.assertTrue(keep.item())
        self.assertEqual(evict.item(), -1)

    def test_rank_replaces_minimum(self):
        keep, evict = rank_decisions(
            torch.tensor([0.5]),
            torch.tensor([[0.1, 0.9]]),
            torch.tensor([[True, True]]),
        )
        self.assertTrue(keep.item())
        self.assertEqual(evict.item(), 0)

    def test_rank_rejects_below_minimum(self):
        keep, evict = rank_decisions(
            torch.tensor([0.05]),
            torch.tensor([[0.1, 0.9]]),
            torch.tensor([[True, True]]),
        )
        self.assertFalse(keep.item())
        self.assertEqual(evict.item(), -1)

    def test_rank_tie_is_not_replaced(self):
        keep, _ = rank_decisions(
            torch.tensor([0.1]),
            torch.tensor([[0.1]]),
            torch.tensor([[True]]),
        )
        self.assertFalse(keep.item())

    def test_rank_zero_capacity(self):
        keep, evict = rank_decisions(
            torch.tensor([1.0]), torch.empty((1, 0)), torch.empty((1, 0), dtype=torch.bool)
        )
        self.assertFalse(keep.item())
        self.assertEqual(evict.item(), -1)

    def test_reorder_is_stable_and_puts_unused_last(self):
        scores = torch.tensor([[0.2, 0.9, 0.5, 0.0]])
        mask = torch.tensor([[True, True, False, True]])
        order = reorder_order(scores, mask)
        self.assertEqual(order.tolist(), [[1, 0, 3, 2]])

    def test_reorder_handles_ties(self):
        scores = torch.tensor([[0.5, 0.5, 0.5]])
        mask = torch.ones((1, 3), dtype=torch.bool)
        self.assertEqual(reorder_order(scores, mask).tolist(), [[0, 1, 2]])


if __name__ == "__main__":
    unittest.main()
