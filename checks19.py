import tempfile
from argparse import Namespace
from unittest.mock import patch
import unittest
from pathlib import Path

import numpy as np
import torch

from az19 import Board, MCTSTree, Net, Node, backup, replay_board, search, best_action, P, LIMIT
from learn19 import arguments, initialize, load, load_net, save, step_schedule, train
from training.optimization import (
    ema_step, epoch_groups, move_entropy, optimize, outcome_weights
)
from training.replay import pack_round, unpack_round, with_replay
from training.selfplay import choose_move, play
from web19 import NeuralGame

torch.set_num_threads(2)


class Rules(unittest.TestCase):
    def test_capture(self):
        b = Board.start().child(1).child(0)
        self.assertEqual(b.features()[7].flat[19], 1)
        b = b.child(19)
        self.assertEqual(b.cells[0], 0)
        with self.assertRaises(ValueError):
            b.child(0)
        for a in (-1, 1, 362):
            with self.assertRaises(ValueError):
                b.child(a)

    def test_ko(self):
        b = Board.start()
        for a in (1, 19, 39):
            b.cells[a] = 1
        for a in (20, 2, 22, 40):
            b.cells[a] = -1
        b = b.child(21)
        self.assertEqual(b.ko, 20)
        with self.assertRaises(ValueError):
            b.child(20)
        b = b.child(360).child(359).child(20)
        self.assertEqual(b.ko, 21)
        self.assertEqual(b.cells[21], 0)

    def test_area_labels(self):
        empty = Board.start()
        self.assertTrue((empty.ownership() == 0).all())
        b = empty.child(1).child(360).child(19)
        self.assertEqual(b.ownership()[0, 0], 1)
        self.assertEqual(b.ownership()[0, 2], 0)
        self.assertEqual(b.ownership()[-1, -1], -1)
        self.assertEqual(b.score(), int(b.ownership().sum())-7.5)

    def test_end(self):
        b = Board.start()
        self.assertEqual(b.score(), -7.5)
        b = b.child(1).child(360).child(19)
        self.assertEqual(b.score(), -5.5)
        end = b.child(P).child(P)
        self.assertTrue(end.over)
        with self.assertRaises(ValueError):
            end.child(3)
        b.ply = LIMIT-1
        self.assertTrue(b.child(P).over)

    def test_bitboard_incremental_and_replay(self):
        moves = [180, 181, 161, 162, 199, 182, 180+18]
        b = Board.start()
        for a in moves:
            self.assertTrue(b.is_legal(a))
            b = b.child(a)
        b_rep, legal = replay_board(moves)
        self.assertEqual(bytes(b.cells), bytes(b_rep.cells))
        self.assertEqual(b.ply, b_rep.ply)
        np.testing.assert_array_equal(legal, b.legal_mask())
        np.testing.assert_array_equal(legal, b.features()[6].flat)
        with self.assertRaises(ValueError):
            replay_board([180, 180])

    def test_refined_true_escape_feature(self):
        # Corner black stone at (0,0)=0 surrounded by white at (0,1)=1; only liberty is (1,0)=19.
        # Case 1: (1,0)=19 has two empty neighbors (1,1)=20 and (2,0)=38 -> genuine escape (plane 8 == 1).
        b = Board.start()
        b.cells[0] = 1
        b.cells[1] = -1
        f = b.features()
        self.assertEqual(f[8].flat[19], 1)
        # Case 2: white also occupies (1,1)=20 -> playing (1,0)=19 leaves only 1 liberty (2,0)=38 -> self-atari, NOT genuine escape (plane 8 == 0).
        b.cells[20] = -1
        f2 = b.features()
        self.assertEqual(f2[6].flat[19], 1)
        self.assertEqual(f2[8].flat[19], 0)


class Neural(unittest.TestCase):
    def test_evaluation_starts_empty_and_swaps_colors(self):
        a, b = object(), object()
        seen = []
        def simulate(boards, actor, sims, rng, noise, guide, temperature):
            self.assertFalse(noise)
            seen.extend((actor, board.ply, sum(abs(x) for x in board.cells)) for board in boards)
            counts = np.zeros(P + 1)
            counts[P] = sims
            return [(counts / sims, counts, counts, counts)] * len(boards)
        with patch("training.selfplay.search", side_effect=simulate):
            data, margins, capped = play(a, b, 2, 16, None, training=False)
        self.assertEqual(seen, [(a, 0, 0), (b, 0, 0), (b, 1, 0), (a, 1, 0)])
        np.testing.assert_array_equal(margins, [-7.5, 7.5])
        self.assertEqual((data, capped), ([], 0))

    def test_opening_prior_is_symmetric_and_expires(self):
        for ply in (0, 1, 32):
            board = Board.start()
            board.ply = ply
            node = Node(board)
            node.expand(board.features(), np.zeros(P+1), 0., False, None, 0.)
            prior = node.prior[:P].reshape(19, 19)
            np.testing.assert_allclose(prior, np.rot90(prior))
            self.assertTrue(np.all(prior > 0))
            if ply < 32:
                self.assertGreater(prior[3, 3], prior[0, 0])
            else:
                np.testing.assert_allclose(prior, 1/P)

    def test_weighting_keeps_both_sides_and_caps_rare_outcomes(self):
        def game(result):
            return [(Board.start().features(), None, result, 5.5*result),
                    (Board.start().child(P).features(), None, -result, -5.5*result)]
        for sign in (1, -1):
            weights = outcome_weights(game(sign) + 9*game(-sign))
            self.assertAlmostEqual(float(weights.mean()), 1., places=6)
            np.testing.assert_array_equal(weights[::2], weights[1::2])
            self.assertAlmostEqual(weights[0]/weights[-1], 2.)
            np.testing.assert_array_equal(outcome_weights(game(sign)), [1., 1.])

    def test_two_sided_labels(self):
        # Force two passes. Both sides of each game must appear, even on a loss.
        visits = np.zeros(P+1, dtype=np.float32)
        visits[P] = 1
        result = (visits, visits, visits, visits)
        with patch("training.selfplay.search", side_effect=lambda boards, *args: [result]*len(boards)):
            data, _, _ = play(object(), object(), 2, 1, np.random.default_rng(123))
        self.assertEqual([z for _, _, z, *_ in data], [-1, 1, -1, 1])
        self.assertEqual([int(x[4, 0, 0]) for x, *_ in data], [1, 0, 1, 0])
        self.assertEqual(len(data[0]), 7)
        self.assertEqual([row[6] for row in data], [0, 1, 0, 1])
        self.assertEqual(data[0][4].shape, (19, 19))

    def test_replay_preserves_targets(self):
        visits = np.zeros(P+1, dtype=np.float32)
        visits[P] = 1
        with patch("training.selfplay.search", return_value=[(visits,)*4]):
            data, _, _ = play(object(), None, 1, 1, np.random.default_rng(1))
        self.assertEqual([(float(z), float(s)) for _, _, z, s, *_ in data], [(-1., -7.5), (1., 7.5)])
        restored = unpack_round(pack_round(data))
        for row, loaded in zip(data, restored):
            for actual, expected in zip(loaded, row):
                np.testing.assert_array_equal(actual, expected)

    def test_replay_window(self):
        history = []
        for step in range(6):
            new = [(step, i) for i in range(36)]
            mixed = with_replay(new, history, 4, np.random.default_rng(42), ratio=1.5)
            self.assertEqual([d[0][0] for d in history], list(range(max(0, step-3), step+1)))
            self.assertEqual(mixed[:36], new)
            expected_old = min(step * 36, 54)
            self.assertEqual(len(set(mixed)), 36 + expected_old)
            self.assertTrue(all(step-3 <= t < step for t, _ in mixed[36:]))

    def test_epoch_coverage(self):
        for n in (1, 35, 36, 37, 7773):
            groups = epoch_groups(n, 36, np.random.default_rng(42))
            self.assertEqual(len(groups), min(n, 36))
            np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(n))
            sizes = list(map(len, groups))
            self.assertLessEqual(max(sizes)-min(sizes), 1)

    def test_both_sides_reach_gradient_batches(self):
        # Marker plane stays constant under all eight augmentations.
        net = Net(8, 1)
        opt = torch.optim.AdamW(net.parameters())
        data = []
        for i in range(17):
            x = Board.start().features()
            x[0, :, :] = i
            x[4, :, :] = 1-i%2
            data.append((x, np.full(P+1, 1/(P+1)), 1. if i%2 else -1., 7.5 if i%2 else -7.5))
        seen = []
        def record(module, inputs):
            seen.extend(inputs[0][:, 0, 0, 0].int().tolist())
        hook = net.register_forward_pre_hook(record)
        args = Namespace(batch=2, updates=3, entropy=.06, score_weight=.2)
        optimize(net, opt, data, args, np.random.default_rng(0))
        hook.remove()
        self.assertEqual(sorted(seen), list(range(17)))
        self.assertEqual(int(opt.state[net.policy.weight]["step"]), 3)

    def test_value_bias_does_not_block_unvisited(self):
        root = Node(Board.start())
        logits = np.full(P+1, -100., dtype=np.float32)
        logits[0:2] = [np.log(.55), np.log(.45)]
        root.expand(root.board.features(), logits, 0., False, None, -.95)
        a, _ = root.select()
        self.assertEqual(a, 0)
        backup([(root, a)], -.95)
        self.assertEqual(root.select()[0], 1)

    def test_global_context_and_stage2_opening(self):
        from az19 import Residual
        block = Residual(2, True).eval()
        with torch.no_grad():
            for conv in (block.body[0], block.body[3]):
                conv.weight.fill_(.1)
            block.context.weight.fill_(.1)
            x = torch.zeros(1, 2, 19, 19)
            x[0, 0, 0, 0] = 1
            self.assertGreater(block(x)[0, 0, -1, -1].item(), 0)
            net = Net(8, 2)
            net.policy.weight.zero_()
            net.opening_bonus = False
            _, _, _, prior = search([Board.start()], net, 4, np.random.default_rng(4))[0]
            np.testing.assert_allclose(prior[:P], 1/P, atol=1e-6)

    def test_pruning_preserves_search_and_leader(self):
        from training.selfplay import prune_policy
        n = np.array([20., 2., 1.])
        pi = prune_policy(np.array([16., -2., .8]), n, np.array([.8, .1, .1]))
        np.testing.assert_array_equal(n, [20, 2, 1])
        self.assertEqual(pi[1], 0)
        self.assertGreater(pi[2], 0)
        self.assertAlmostEqual(pi.sum(), 1.)
        self.assertEqual(pi.argmax(), 0)

    def test_score_and_endgame(self):
        from az19 import endgame_action
        net = Net(8, 2).eval()
        with torch.no_grad():
            for p in net.parameters():
                p.zero_()
            net.score.net[-1].bias.fill_(.2)
        b = Board.start()
        _, w, n, prior = search([b], net, 1, np.random.default_rng(4))[0]
        self.assertAlmostEqual(w.sum(), -.05*np.tanh(1.), places=6)
        a = best_action(n, prior)
        b.ply = 400
        self.assertEqual(endgame_action(b, net, a, n, prior), a)
        # Saturated opposite-perspective ownership, identical predicted scores.
        with patch.object(net.owner, "forward", return_value=torch.tensor([5., -5., -5.])[:, None, None, None]):
            self.assertEqual(endgame_action(b, net, a, n, prior), P)
            b.ply = 398
            self.assertEqual(endgame_action(b, net, a, n, prior), a)

    def test_last_move_dropout(self):
        from training.optimization import drop_last_move
        # The same random draws give different masks at the two boundaries.
        x = torch.ones(6, 11, 19, 19)
        draws = np.array([.69, .40, .39, .15, .14, .80])
        rng = unittest.mock.Mock()
        rng.random.return_value = draws
        drop_last_move(x, np.array([29, 30, 99, 100, 101, 1]), rng)
        self.assertEqual(x[:, 2, 0, 0].tolist(), [0, 1, 0, 1, 0, 1])
        self.assertTrue(x[:, :2].all() and x[:, 3:].all())

    def test_global_visits_respect_budget_and_legality(self):
        net = Net(8, 1)
        board = Board.start().child(288)
        def draw(seed, k=4, sims=4):
            return search([board], net, sims, np.random.default_rng(seed),
                          global_visits=k)[0][2]
        n = draw(10)
        self.assertEqual(n.sum(), 4)
        self.assertEqual(np.count_nonzero(n), 4)
        self.assertEqual(n[288] + n[P], 0)
        np.testing.assert_array_equal(draw(10), n)
        self.assertFalse(np.array_equal(draw(11), n))
        self.assertEqual(draw(11, 4, 16).sum(), 16)
        self.assertEqual(draw(12, 4, 2).sum(), 2)
        # Every legal location, including a legal eye fill, is eligible.
        board = Board.start()
        for a in (1, 350, 19, 351):
            board = board.child(a)
        self.assertTrue(board.features()[9, 0, 0])
        legal = board.legal_mask()
        all_moves = int(legal.sum())
        np.testing.assert_array_equal(draw(12, all_moves, all_moves)[:P], legal)

    def test_exploration(self):
        rng = np.random.default_rng(9)
        n = np.zeros(P+1, dtype=np.float32)
        w = np.zeros(P+1, dtype=np.float32)
        # Move 8 is best (15 visits, Q=+0.4), move 14 is viable (4 visits, Q=+0.3),
        # move 20 is a 1-visit blunder (Q=-0.9) and must never be selected.
        n[8], n[14], n[20] = 15, 4, 1
        w[8], w[14], w[20] = 6.0, 1.2, -0.9
        def choose(ply, training, epsilon):
            return choose_move(ply, n/20, n, n/20, rng, training, epsilon, w)
        self.assertEqual(choose(140, True, 1), 14)
        self.assertEqual(choose(140, True, 0), 8)
        self.assertEqual(choose(140, False, 1), 8)
        self.assertEqual(choose(240, True, 1), 8)
        # If the only alternative is a severe Q blunder, stay greedy even at epsilon=1.
        n_bad = np.zeros(P+1, dtype=np.float32)
        w_bad = np.zeros(P+1, dtype=np.float32)
        n_bad[8], n_bad[20] = 15, 4
        w_bad[8], w_bad[20] = 6.0, -3.2
        self.assertEqual(choose_move(140, n_bad/19, n_bad, n_bad/19, rng, True, 1.0, w_bad), 8)
        b = Board.start()
        net = Net(8, 1)
        # Temperature must never change an evaluation search.
        x = search([b], net, 16, rng, temperature=1.)
        y = search([b], net, 16, rng, temperature=3.)
        np.testing.assert_array_equal(x[0][2], y[0][2])
        np.testing.assert_array_equal(x[0][3], y[0][3])

    def test_per_board_sims_and_pcr(self):
        net = Net(8, 1).eval()
        a = Board.start().child(180)
        b = Board.start().child(60)
        res = search([a, b], net, [12, 4], np.random.default_rng(7), noise=[True, False])
        self.assertEqual(int(res[0][2].sum()), 12)
        self.assertEqual(int(res[1][2].sum()), 4)

    def test_ownership_head_and_policy_mask(self):
        net = Net(8, 1)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
        x = Board.start().features()
        pi = np.zeros(P+1, dtype=np.float32)
        pi[180] = 1.0
        own_map = np.ones((19, 19), dtype=np.int8)
        # Half full-search (p_weight=1), half fast-search (p_weight=0)
        data = [(x, pi, np.float32(1.0), np.float32(10.0), own_map, np.float32(1.0 if i % 2 == 0 else 0.0))
                for i in range(8)]
        args = Namespace(batch=4, updates=2, entropy=0.01, score_weight=0.2, ownership_weight=1.5, rank_weight=0.0)
        metrics = optimize(net, opt, data, args, np.random.default_rng(0), freeze_bn=False)
        self.assertEqual(len(metrics), 7)
        self.assertGreater(metrics[0], 0.0)
        self.assertGreater(metrics[6], 0.0)
        self.assertTrue(all(np.isfinite(m) for m in metrics))

    def test_entropy(self):
        x = torch.zeros(2, 11, 19, 19)
        x[0, 6, 0, :3] = 1
        x[0, 9, 0, 2] = 1
        logits = torch.zeros(2, P+1, requires_grad=True)
        self.assertAlmostEqual(move_entropy(logits, x).item(), np.log(2)/2, places=6)
        with torch.no_grad():
            logits[0, 0] = 2
        (-move_entropy(logits, x)).backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(logits.grad[0, 0], 0)
        self.assertEqual(logits.grad[0, 2:].abs().sum().item(), 0)
        self.assertEqual(logits.grad[1].abs().sum().item(), 0)

    def test_search(self):
        net = Net(8, 1)
        a = Board.start().child(180)
        b = Board.start().child(P)
        results = search([a, b], net, 8, np.random.default_rng(4))
        pi, w, n, p = results[0]
        self.assertEqual(n.sum(), 8)
        self.assertEqual(pi[180], 0)
        self.assertEqual(pi.sum(), 1)
        self.assertTrue((np.abs(w) <= n).all())
        self.assertEqual(results[1][0][P], 1)
        self.assertEqual(results[1][1][P], 8)
        self.assertEqual(best_action(np.array([1, 1, 0]), np.array([.1, .2, .7])), 1)

    def test_tree_reuse_and_early_stop(self):
        torch.manual_seed(0)
        net = Net(8, 1).eval()
        b = Board.start().child(180)
        t = MCTSTree()
        t.sync(b)
        r1 = search([b], net, 32, np.random.default_rng(1), trees=[t])[0]
        a = best_action(r1[2], r1[3])
        expected_reused = int(r1[2][a])
        self.assertGreater(expected_reused, 0)
        self.assertTrue(t.advance(a))
        # Advancing to a visited child preserves its subtree (node already expanded or visited).
        b2 = b.child(a)
        r_full = search([b2], net, 24, np.random.default_rng(2), early_stop=False)[0]
        r_es = search([b2], net, 24, np.random.default_rng(2), early_stop=True)[0]
        self.assertEqual(best_action(r_full[2], r_full[3]), best_action(r_es[2], r_es[3]))
        self.assertLessEqual(r_es[2].sum(), r_full[2].sum())
        # Forced pass-to-win stops in 1 simulation when early_stop=True.
        win_pass = Board.start().child(P)
        r_pw = search([win_pass], net, 16, np.random.default_rng(3), early_stop=True)[0]
        self.assertEqual(r_pw[2].sum(), 1)
        self.assertEqual(r_pw[0][P], 1.0)
        t.close()

    def test_tactical_soft_prior_not_hard_prune(self):
        # Black stone at 0 in atari from white at 1; white at 20 makes 19 a self-atari.
        # Soft prior should penalize 19 relative to guide=0, but keep prior > 0 (never hard prune).
        torch.manual_seed(1)
        net = Net(8, 1).eval()
        b = Board.start()
        b.cells[0] = 1
        b.cells[1] = -1
        b.cells[20] = -1
        p0 = search([b], net, 1, np.random.default_rng(0), guide=0.0)[0][3]
        p1 = search([b], net, 1, np.random.default_rng(0), guide=1.0)[0][3]
        self.assertGreater(p1[19], 0.0)
        self.assertLess(p1[19], p0[19])

    def test_ema_and_ui(self):
        live, ema = Net(8, 1), Net(8, 1)
        with torch.no_grad():
            live.policy.weight.fill_(1.)
            ema.policy.weight.zero_()
        ema_step(ema, live, .9)
        self.assertAlmostEqual(ema.policy.weight.mean().item(), .1, places=6)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"base.pt"
            save(path, live)
            self.assertFalse(load_net(path, "cpu").training)
            game = NeuralGame(path.parent)
            res = game(dict(moves=[180], sims=6))
            self.assertEqual(len(res["board"]), P)
            self.assertEqual(len(res["moves"]), 2)
            self.assertEqual(res["board"][180], "B")
            self.assertTrue(game(dict(moves=[P], sims=6))["over"])
            with self.assertRaises(ValueError):
                game(dict(moves=[1, 1]))


class Training(unittest.TestCase):
    def test_expansion_preserves_predictions(self):
        from training.expand import expand_network
        small = Net(16, 1).eval()
        large = Net(64, 4).eval()
        state = dict(config=small.config, net=small.state_dict(), stage="stage1")
        expand_network(large, state)
        x = torch.randn(4, 11, 19, 19)
        with torch.no_grad():
            torch.testing.assert_close(large(x), small(x), atol=1e-5, rtol=1e-5)
        with self.assertRaises(ValueError):
            expand_network(Net(8, 1), state)
        with self.assertRaises(ValueError):
            expand_network(large, dict(state, stage="stage2"))
        self.assertEqual(Net().config, (64, 6))
        self.assertEqual(arguments(["stage2"]).rollouts, 3)
        self.assertEqual(arguments(["stage1"]).sims, 16)
        self.assertEqual(arguments(["stage2"]).sims, 16)
        self.assertEqual(arguments(["eval"]).sims, 16)
        # Verify stage2 guide anneals to 0 and stays 0 when extended beyond anneal_rounds.
        a2 = arguments(["stage2"])
        lr1, g1, e1 = step_schedule(1, a2, True)
        lr_end, g_end, e_end = step_schedule(a2.anneal_rounds, a2, True)
        lr_ext, g_ext, e_ext = step_schedule(a2.anneal_rounds + 10, a2, True)
        self.assertAlmostEqual(lr1, a2.lr)
        self.assertAlmostEqual(g1, a2.guide)
        self.assertAlmostEqual(lr_end, a2.min_lr)
        self.assertEqual(g_end, 0.0)
        self.assertAlmostEqual(e_end, 0.2 * e1)
        self.assertEqual((lr_ext, g_ext, e_ext), (lr_end, g_end, e_end))


    @patch("learn19.play")
    def test_transition_and_resume(self, simulated):
        from contextlib import redirect_stdout
        from io import StringIO

        b = Board.start()
        samples = []
        for i in range(8):
            pi = np.zeros(P+1, dtype=np.float32)
            pi[i] = 1.
            owner = np.full((19, 19), b.turn, dtype=np.int8)
            samples.append((b.features(), pi, np.float32(b.turn), np.float32(4.5*b.turn),
                            owner, np.float32(1.0 if i % 2 == 0 else 0.0)))
            b = b.child(i)
        simulated.return_value = samples, np.array([4.5, -4.5]), 0
        with tempfile.TemporaryDirectory() as root, redirect_stdout(StringIO()):
            def config(stage, folder, rounds, *flags):
                return arguments([stage, "--device", "cpu", "--games", "2",
                                  "--batch", "3", "--updates", "2", "--rounds", str(rounds),
                                  "--replay-rounds", "4", "--out", str(Path(root)/folder), *flags])

            cpu = torch.device("cpu")
            first = config("stage1", "base", 1, "--channels", "8")
            train(first, cpu)
            path = first.out/"base.pt"
            base = load(path)
            self.assertIn("owner.weight", base["net"])
            self.assertIn("score.net.0.weight", base["net"])

            def second(folder, rounds, *flags):
                return config("stage2", folder, rounds, "--base", str(path), *flags)

            args = second("whole", 5)
            _, _, net, opt, ema, ck = initialize(args, cpu)
            self.assertIsNone(ck)
            torch.testing.assert_close(net.state_dict(), base["net"])
            torch.testing.assert_close(ema.state_dict(), base["net"])
            self.assertFalse(net.opening_bonus)
            self.assertFalse(ema.opening_bonus)
            self.assertFalse(any(p.requires_grad for p in ema.parameters()))
            # Stage 2 starts with fresh AdamW moments for the new loss/lr schedule.
            self.assertEqual(opt.state_dict()["state"], {})
            self.assertEqual([g["lr"] for g in opt.param_groups], [args.lr, args.score_lr])

            torch.manual_seed(42)
            train(args, cpu)
            torch.manual_seed(42)
            train(second("split", 2), cpu)
            train(second("split", 5, "--resume"), cpu)
            full = load(args.out/"latest.pt")
            restored = load(Path(root)/"split/latest.pt")
            for key in ("net", "ema", "optimizer"):
                torch.testing.assert_close(full[key], restored[key], rtol=0, atol=0)
            self.assertEqual(restored["step"], 5)
            self.assertEqual(restored["replay"], full["replay"])
            self.assertEqual(len(restored["replay"]), 4)
            with self.assertRaises(FileExistsError):
                initialize(args, cpu)
            with self.assertRaises(ValueError):
                initialize(second("split", 6, "--resume", "--sims", "8"), cpu)


if __name__ == "__main__":
    unittest.main()
