# coding=utf-8
"""CPU tests for the M5 three-segment cache partition."""

import unittest

import torch

from kivi_sink.cache_state import (
    PROTECTED,
    QUANTIZED,
    RECENT,
    SegmentLayout,
    partition_positions,
    segment_name,
)


class PartitionTest(unittest.TestCase):
    def test_three_segments_are_exclusive_and_exhaustive(self):
        layout = partition_positions(
            length=10, quant_len=6, protected=[1, 3, 7]
        )
        self.assertEqual(layout.quantized_positions().tolist(), [0, 2, 4, 5])
        self.assertEqual(layout.protected_quant.tolist(), [1, 3])
        self.assertEqual(layout.protected_recent.tolist(), [7])
        self.assertEqual(layout.recent_positions().tolist(), [6, 7, 8, 9])
        self.assertEqual(layout.fp_positions().tolist(), [1, 3, 6, 7, 8, 9])
        counts = layout.counts()
        self.assertEqual(counts["quantized"], 4)
        self.assertEqual(counts["protected"], 2)
        self.assertEqual(counts["recent"], 4)
        self.assertEqual(counts["fp"], 6)
        self.assertEqual(counts["protected_in_recent"], 1)

        segments = layout.position_segments()
        self.assertEqual(int(segments[0]), QUANTIZED)
        self.assertEqual(int(segments[1]), PROTECTED)
        self.assertEqual(int(segments[7]), RECENT)

        # No duplicates / omissions: each position appears in exactly one set.
        all_positions = sorted(
            layout.quantized_positions().tolist()
            + layout.protected_quant.tolist()
            + layout.recent_positions().tolist()
        )
        self.assertEqual(all_positions, list(range(10)))
        layout.validate()

    def test_protected_position_inside_recent_window_is_recent(self):
        layout = partition_positions(
            length=8, quant_len=4, protected=[2, 5, 7]
        )
        self.assertEqual(layout.protected_quant.tolist(), [2])
        self.assertEqual(layout.protected_recent.tolist(), [5, 7])
        self.assertEqual(layout.fp_positions().tolist(), [2, 4, 5, 6, 7])
        layout.validate()

    def test_empty_quantised_prefix(self):
        layout = partition_positions(length=5, quant_len=0, protected=[0, 2])
        self.assertEqual(layout.quantized_positions().tolist(), [])
        self.assertEqual(layout.protected_quant.tolist(), [])
        self.assertEqual(layout.recent_positions().tolist(), [0, 1, 2, 3, 4])
        self.assertEqual(layout.counts()["fp"], 5)
        layout.validate()

    def test_empty_recent_window(self):
        layout = partition_positions(length=6, quant_len=6, protected=[0, 4])
        self.assertEqual(layout.recent_positions().tolist(), [])
        self.assertEqual(layout.quantized_positions().tolist(), [1, 2, 3, 5])
        layout.validate()

    def test_duplicates_are_collapsed(self):
        layout = partition_positions(length=4, quant_len=2, protected=[1, 1, 1])
        self.assertEqual(layout.protected.tolist(), [1])
        layout.validate()

    def test_out_of_range_positions_are_rejected(self):
        with self.assertRaises(ValueError):
            SegmentLayout(length=4, quant_len=2, protected=[4])
        with self.assertRaises(ValueError):
            SegmentLayout(length=4, quant_len=2, protected=[-1])

    def test_invalid_quant_len_is_rejected(self):
        with self.assertRaises(ValueError):
            SegmentLayout(length=4, quant_len=5, protected=[])
        with self.assertRaises(ValueError):
            SegmentLayout(length=4, quant_len=-1, protected=[])

    def test_segment_name(self):
        self.assertEqual(segment_name(QUANTIZED), "quantized")
        self.assertEqual(segment_name(PROTECTED), "protected")
        self.assertEqual(segment_name(RECENT), "recent")
        with self.assertRaises(ValueError):
            segment_name(99)

    def test_position_segments_marks_protected_inside_quant_only(self):
        layout = partition_positions(length=6, quant_len=3, protected=[1, 4])
        segments = layout.position_segments()
        self.assertEqual(
            segments.tolist(),
            [QUANTIZED, PROTECTED, QUANTIZED, RECENT, RECENT, RECENT],
        )


if __name__ == "__main__":
    unittest.main()
