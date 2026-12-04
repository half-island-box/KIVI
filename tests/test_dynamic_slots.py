# coding=utf-8
"""CPU tests for the M4 dynamic-slot state machine."""

import unittest

import torch

from kivi_sink.decode_policy import DecodePolicyConfig
from kivi_sink.dynamic_slots import DynamicSlotTracker


def _make_tracker(
    *,
    obs_window=2,
    capacity=1,
    policy="score_rank",
    score_mode="attention",
    threshold=0.0,
    prefill_length=4,
    batch_size=1,
    heads=1,
    dim=2,
    reorder_every=0,
):
    config = DecodePolicyConfig(
        policy=policy,
        score_mode=score_mode,
        obs_window=obs_window,
        capacity=capacity,
        threshold=threshold,
        reorder_every=reorder_every,
    )
    return DynamicSlotTracker(
        config,
        residual_length=obs_window,
        batch_size=batch_size,
        num_heads=heads,
        head_dim=dim,
        device=torch.device("cpu"),
        dtype=torch.float32,
        prefill_length=prefill_length,
    )


def _probs(key_len, masses):
    probabilities = torch.zeros((1, 1, 1, key_len))
    for position, value in masses.items():
        probabilities[0, 0, 0, position] = value
    return probabilities


def _token(tracker, position, value=1.0):
    key = torch.full((tracker.batch_size, tracker.num_heads, 1, tracker.head_dim), value)
    return key, key.clone()


class ObservationWindowTest(unittest.TestCase):
    def test_decision_waits_for_window_to_fill(self):
        tracker = _make_tracker(obs_window=2, capacity=1)
        key, value = _token(tracker, 4)
        tracker.append(key, value, torch.tensor([4]))
        tracker.accumulate_attention(_probs(5, {4: 1.0}))
        self.assertEqual(tracker.finalize_step(observed_len=5), [])
        self.assertEqual(tracker.metrics.decisions, 0)

        key, value = _token(tracker, 5)
        tracker.append(key, value, torch.tensor([5]))
        tracker.accumulate_attention(_probs(6, {4: 1.0, 5: 1.0}))
        self.assertEqual(tracker.finalize_step(observed_len=6), [])
        self.assertEqual(tracker.metrics.decisions, 0)

        key, value = _token(tracker, 6)
        tracker.append(key, value, torch.tensor([6]))
        tracker.accumulate_attention(_probs(7, {4: 1.0, 5: 1.0, 6: 0.0}))
        events = tracker.finalize_step(observed_len=7)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].position, 4)
        self.assertEqual(events[0].action, "keep")
        self.assertAlmostEqual(events[0].score, 3.0)
        self.assertEqual(tracker.obs_count, 2)

    def test_positions_must_be_consecutive_and_after_prefill(self):
        tracker = _make_tracker()
        key, value = _token(tracker, 5)
        with self.assertRaises(ValueError):
            tracker.append(key, value, torch.tensor([5]))
        with self.assertRaises(ValueError):
            tracker.append(key, value, torch.tensor([4, 5]))

    def test_causal_check_rejects_future_position(self):
        tracker = _make_tracker(obs_window=1)
        for position in (4, 5):
            key, value = _token(tracker, position)
            tracker.append(key, value, torch.tensor([position]))
            tracker.accumulate_attention(_probs(position + 1, {4: 1.0}))
        # Position 4 is reported as not yet observed at length 4.
        with self.assertRaises(ValueError):
            tracker.finalize_step(observed_len=4)


class DecisionTest(unittest.TestCase):
    def _run_to_first_decision(self, tracker, score=1.0):
        for position in (4, 5, 6):
            key, value = _token(tracker, position)
            tracker.append(key, value, torch.tensor([position]))
            tracker.accumulate_attention(
                _probs(position + 1, {4: score})
            )
        return tracker.finalize_step(observed_len=7)

    def test_rank_policy_keeps_top_token(self):
        tracker = _make_tracker(obs_window=2, capacity=1)
        events = self._run_to_first_decision(tracker, score=1.0)
        self.assertEqual([event.action for event in events], ["keep"])
        self.assertEqual(tracker.dyn_pos.tolist(), [[4]])
        self.assertEqual(tracker.metrics.kept, 1)
        self.assertEqual(tracker.metrics.quantized, 0)

    def test_rank_policy_replaces_lowest_score(self):
        tracker = _make_tracker(obs_window=2, capacity=1)
        self._run_to_first_decision(tracker, score=1.0)  # keep token 4
        key, value = _token(tracker, 7)
        tracker.append(key, value, torch.tensor([7]))
        # Token 5 receives a much larger mass than token 4 had.
        tracker.accumulate_attention(_probs(8, {5: 10.0}))
        events = tracker.finalize_step(observed_len=8)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0].action, "keep")
        self.assertEqual(events[0].position, 5)
        self.assertEqual(events[0].evicted_position, 4)
        self.assertEqual(tracker.dyn_pos.tolist(), [[5]])
        self.assertEqual(tracker.metrics.evicted, 1)

    def test_threshold_rejects_below_threshold(self):
        tracker = _make_tracker(
            obs_window=2, capacity=1, policy="threshold", threshold=0.5
        )
        events = self._run_to_first_decision(tracker, score=0.1)
        self.assertEqual(events[0].action, "quantize")
        self.assertEqual(tracker.metrics.threshold_rejects, 1)
        self.assertFalse(tracker.dyn_mask.any())

    def test_threshold_keeps_above_threshold(self):
        tracker = _make_tracker(
            obs_window=2, capacity=1, policy="threshold", threshold=0.5
        )
        events = self._run_to_first_decision(tracker, score=1.0)
        self.assertEqual(events[0].action, "keep")
        self.assertEqual(tracker.dyn_pos.tolist(), [[4]])

    def test_zero_capacity_quantizes_everything(self):
        tracker = _make_tracker(obs_window=2, capacity=0)
        events = self._run_to_first_decision(tracker, score=100.0)
        self.assertEqual(events[0].action, "quantize")
        self.assertEqual(tracker.metrics.quantized, 1)
        self.assertEqual(tracker.used_slots().tolist(), [0])

    def test_capacity_fills_all_free_slots(self):
        tracker = _make_tracker(obs_window=0, capacity=2)
        for position in (4, 5):
            key, value = _token(tracker, position)
            tracker.append(key, value, torch.tensor([position]))
            tracker.accumulate_attention(_probs(position + 1, {position: 1.0}))
            tracker.finalize_step(observed_len=position + 1)
        self.assertEqual(tracker.used_slots().tolist(), [2])
        self.assertEqual(
            sorted(tracker.dyn_pos[tracker.dyn_mask].tolist()), [4, 5]
        )

    def test_threshold_fills_all_free_slots(self):
        tracker = _make_tracker(
            obs_window=0, capacity=2, policy="threshold", threshold=0.5
        )
        for position in (4, 5):
            key, value = _token(tracker, position)
            tracker.append(key, value, torch.tensor([position]))
            tracker.accumulate_attention(_probs(position + 1, {position: 1.0}))
            tracker.finalize_step(observed_len=position + 1)
        self.assertEqual(tracker.used_slots().tolist(), [2])

    def test_key_norm_score_mode(self):
        tracker = _make_tracker(
            obs_window=2, capacity=1, score_mode="key_norm"
        )
        # Token 4 has a much larger key norm than token 5/6.
        norms = {4: 10.0, 5: 1.0, 6: 1.0}
        for position in (4, 5, 6):
            key, value = _token(tracker, position, value=norms[position])
            tracker.append(key, value, torch.tensor([position]))
        events = tracker.finalize_step(observed_len=7)
        self.assertEqual(events[0].position, 4)
        self.assertEqual(events[0].action, "keep")
        self.assertGreater(events[0].score, 5.0)

    def test_reorder_preserves_membership(self):
        tracker = _make_tracker(obs_window=1, capacity=2, reorder_every=1)
        for position in (4, 5):
            key, value = _token(tracker, position)
            tracker.append(key, value, torch.tensor([position]))
            tracker.accumulate_attention(_probs(position + 1, {4: 1.0}))
            tracker.finalize_step(observed_len=position + 1)
        before = set(tracker.dyn_pos[tracker.dyn_mask].tolist())
        tracker.reorder()
        after = set(tracker.dyn_pos[tracker.dyn_mask].tolist())
        self.assertEqual(before, after)
        scores = tracker.dyn_score[tracker.dyn_mask].tolist()
        self.assertEqual(scores, sorted(scores, reverse=True))
        self.assertGreaterEqual(tracker.metrics.reorders, 1)


class ProtectReadTest(unittest.TestCase):
    def _tracker_with_slots(self, positions):
        tracker = _make_tracker(capacity=len(positions), obs_window=1)
        tracker.dyn_mask[:] = True
        tracker.dyn_pos = torch.tensor([positions])
        tracker.dyn_score = torch.tensor([[1.0] * len(positions)])
        for slot in range(len(positions)):
            tracker.dyn_k[:, :, slot, :] = 7.0 + slot
            tracker.dyn_v[:, :, slot, :] = 100.0 + slot
        return tracker

    def test_protect_overwrites_k_and_v(self):
        tracker = self._tracker_with_slots([1, 3])
        cache = torch.zeros((1, 1, 5, 2))
        protected = tracker.protect(cache, side="k")
        self.assertTrue(torch.equal(protected[0, 0, 1], torch.full((2,), 7.0)))
        self.assertTrue(torch.equal(protected[0, 0, 3], torch.full((2,), 8.0)))
        self.assertTrue(torch.equal(protected[0, 0, 0], torch.zeros(2)))
        protected_v = tracker.protect(cache, side="v")
        self.assertTrue(torch.equal(protected_v[0, 0, 1], torch.full((2,), 100.0)))
        # Inputs are never mutated.
        self.assertTrue(torch.equal(cache, torch.zeros_like(cache)))

    def test_protect_rejects_out_of_range(self):
        tracker = self._tracker_with_slots([5])
        with self.assertRaises(ValueError):
            tracker.protect(torch.zeros((1, 1, 5, 2)), side="k")

    def test_zero_capacity_is_identity(self):
        tracker = _make_tracker(capacity=0)
        cache = torch.randn((1, 1, 5, 2))
        self.assertIs(tracker.protect(cache), cache)


class ValidateTest(unittest.TestCase):
    def test_duplicate_dynamic_positions_are_rejected(self):
        tracker = _make_tracker(capacity=2, obs_window=1)
        tracker.dyn_mask[:] = True
        tracker.dyn_pos = torch.tensor([[4, 4]])
        tracker.last_position = torch.tensor([4])
        tracker.decided[0].update({4})
        with self.assertRaises(AssertionError):
            tracker.validate()

    def test_future_position_is_rejected(self):
        tracker = _make_tracker(capacity=1, obs_window=1)
        tracker.dyn_mask[:] = True
        tracker.dyn_pos = torch.tensor([[9]])
        tracker.last_position = torch.tensor([8])
        tracker.decided[0].add(9)
        with self.assertRaises(AssertionError):
            tracker.validate()

    def test_clean_state_validates(self):
        tracker = _make_tracker(obs_window=2, capacity=1)
        for position in (4, 5, 6):
            key, value = _token(tracker, position)
            tracker.append(key, value, torch.tensor([position]))
            tracker.accumulate_attention(_probs(position + 1, {4: 1.0}))
        tracker.finalize_step(observed_len=7)
        tracker.validate()


if __name__ == "__main__":
    unittest.main()
