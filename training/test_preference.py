"""Tests of the two-action labels, symmetry and gradient direction."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from az19 import Board, LIMIT, P
from training.preference import Fork, compare, pair_batch_loss, ranking_loss, sample_forks


class Preferences(unittest.TestCase):
    def test_selection_skips_pass_and_forced_moves(self):
        pi = np.zeros(P+1)
        pi[[0, 3, 6, P]] = [.03, .15, .32, .5]
        b = Board.start()
        b.ply = 100
        forced = np.zeros(P+1)
        forced[[1, P]] = .5
        history = [(Board.start(), pi), (b, pi), (b, forced)]
        forks = sample_forks(history, 8, np.random.default_rng(42))
        self.assertEqual(forks, [Fork(b, 6, 3)])
        self.assertEqual(sample_forks(history, 0, None), [])

    def test_same_margin_reverses_with_the_mover(self):
        black, white = Board.start(), Board.start().child(P)
        forks = [Fork(black, 10, 20), Fork(white, 10, 20)]
        with patch('training.preference.finish'), patch.object(
                Board, 'score', side_effect=[2.5, -1.5, 2.5, -1.5]):
            pairs = compare(forks, None)
        self.assertEqual([p[1:] for p in pairs], [(10, 20, 4.), (20, 10, 4.)])
        self.assertEqual((black.ply, white.ply), (0, 1))

    def test_ignore_small_gap_and_truncation(self):
        b = Board.start()
        with patch('training.preference.finish'), patch.object(Board, 'score', side_effect=[2.5, 1.5]):
            self.assertEqual(compare([Fork(b, 1, 2)], None), [])
            b.ply = LIMIT-1
            self.assertEqual(compare([Fork(b, 1, 2)], None), [])

    def test_mean_margins_and_majority_vote(self):
        rng = np.random.default_rng(1)
        forks = [Fork(Board.start(), 1, 2), Fork(Board.start().child(P), 1, 2)]
        # A is better for Black by (6 + 8 - 2) / 3 = 4. White prefers B.
        scores = [6.5, .5, 8.5, .5, -1.5, .5] * 2
        with patch('training.preference.finish') as roll, patch.object(
                Board, 'score', side_effect=scores):
            pairs = compare(forks, None, 3, rng)
            self.assertEqual(len(roll.call_args.args[0]), 12)
        self.assertEqual([pair[1:] for pair in pairs], [(1, 2, 4.), (2, 1, 4.)])
        with patch('training.preference.finish'), patch.object(
                Board, 'score', side_effect=[90.5, .5, .5, 3.5, .5, 3.5]):
            self.assertEqual(compare(forks[:1], None, 3, rng), [])
        with self.assertRaises(ValueError):
            compare(forks, None, 3)

    def test_paired_draws_change_between_repetitions(self):
        from az19 import Net
        from training.preference import finish
        net = Net(8, 1)
        with torch.no_grad():
            for param in net.parameters():
                param.zero_()
        # Equal starting boards receive identical noise within a pair.
        boards = [Board.start() for _ in range(12)]
        for b in boards:
            b.ply = LIMIT - 1
        finish(boards, net, np.random.default_rng(123))
        last = [b.last for b in boards]
        self.assertEqual(last[::2], last[1::2])
        self.assertGreater(len(set(last)), 1)

    def test_gradient_prefers_better_move_only(self):
        logits = torch.zeros(2, P+1, requires_grad=True)
        good = torch.tensor([5, 5])
        bad = torch.tensor([6, 6])
        loss = ranking_loss(logits, good, bad, torch.tensor([10., 80.]))
        loss.backward()
        self.assertAlmostEqual(loss.item(), np.log(2), places=6)
        self.assertLess(logits.grad[0, 5], 0)
        self.assertGreater(logits.grad[0, 6], 0)
        self.assertEqual(torch.count_nonzero(logits.grad).item(), 4)
        torch.testing.assert_close(logits.grad[0], logits.grad[1])

    def test_symmetries_preserve_candidate_labels(self):
        class Marked(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.ones(()))

            def forward(self, x):
                return self.scale*x[:, 0].flatten(1), None
        x = np.zeros((11, 19, 19), np.float32)
        x[0].flat[27], x[0].flat[106] = 1, -1
        for k in range(4):
            for flip in [True, False]:
                rng = unittest.mock.Mock()
                rng.integers.return_value = k
                rng.random.return_value = 0 if flip else 1
                loss = pair_batch_loss(Marked(), [(x, 27, 106, 10)], rng)
                self.assertAlmostEqual(loss.item(), np.logaddexp(0, -2), places=6)


if __name__ == '__main__':
    unittest.main()
