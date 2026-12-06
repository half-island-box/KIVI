# coding=utf-8
"""Unit tests for kivi_sink.bench.proxy_metrics (residual top-m overlap)."""

import math
import unittest

import torch

from kivi_sink.bench.proxy_metrics import top_m_overlap


class TopMOverlapTest(unittest.TestCase):
    def test_identical_scores_have_full_recall(self):
        scores = torch.arange(10, dtype=torch.float32)
        metrics = top_m_overlap(scores, scores.clone(), m=3)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["jaccard"], 1.0)
        self.assertAlmostEqual(metrics["chance_recall"], 3 / 10, places=6)
        self.assertEqual(metrics["m"], 3)
        self.assertEqual(metrics["eligible"], 10)

    def test_disjoint_top_m(self):
        exact = torch.tensor([9, 8, 7, 0, 0, 0, 0], dtype=torch.float32)
        # proxy's top-2 are the zeros at positions 3 and 4.
        proxy = torch.tensor([0, 0, 0, 9, 8, 1, 1], dtype=torch.float32)
        metrics = top_m_overlap(exact, proxy, m=2)
        self.assertEqual(metrics["recall"], 0.0)
        self.assertEqual(metrics["jaccard"], 0.0)

    def test_partial_overlap_and_jaccard(self):
        exact = torch.tensor([5, 4, 3, 0, 0], dtype=torch.float32)
        proxy = torch.tensor([5, 4, 0, 0, 9], dtype=torch.float32)
        metrics = top_m_overlap(exact, proxy, m=2)
        # exact top-2 = {0,1}, proxy top-2 = {4,0}; intersection {0}, union 3.
        self.assertEqual(metrics["recall"], 0.5)
        self.assertAlmostEqual(metrics["jaccard"], 1 / 3, places=6)

    def test_exclude_prefix_keeps_prefix_out_of_selection(self):
        # Position 0 is the dominant score for both, but it is the forced
        # prefix, so selection must ignore it and compare the next two.
        exact = torch.tensor([10, 5, 4, 0, 0], dtype=torch.float32)
        proxy = torch.tensor([10, 5, 4, 0, 0], dtype=torch.float32)
        metrics = top_m_overlap(exact, proxy, m=2, exclude_prefix=1)
        self.assertEqual(metrics["recall"], 1.0)
        self.assertEqual(metrics["eligible"], 4)
        self.assertAlmostEqual(metrics["chance_recall"], 2 / 4, places=6)

    def test_residual_too_short_returns_nan(self):
        scores = torch.ones(5, dtype=torch.float32)
        metrics = top_m_overlap(scores, scores, m=3, exclude_prefix=4)
        self.assertTrue(math.isnan(metrics["recall"]))
        self.assertTrue(math.isnan(metrics["jaccard"]))
        self.assertEqual(metrics["eligible"], 1)

    def test_shape_mismatch_raises(self):
        with self.assertRaises(ValueError):
            top_m_overlap(torch.ones(4), torch.ones(5), m=1)

    def test_invalid_m_raises(self):
        with self.assertRaises(ValueError):
            top_m_overlap(torch.ones(4), torch.ones(4), m=0)


if __name__ == "__main__":
    unittest.main()
