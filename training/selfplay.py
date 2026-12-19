"""Run games for training and paired, color-swapped evaluation with MCTS tree reuse."""
import time

import numpy as np

from az19 import (
    Board, MCTSTree, P, LIMIT, get_board_size, get_ply_limit,
    search as _default_search, best_action,
)
from training.preference import sample_forks

search = _default_search


def choose_move(ply, pi, visits, prior, rng, training, epsilon, values=None):
    if training and ply < 36:
        probs = pi if ply < 24 else np.square(pi)
        total = float(probs.sum())
        if total > 0.0:
            probs = probs / total
            return int(rng.choice(P + 1, p=probs))
    greedy = best_action(visits, prior)
    if training and ply < 240 and epsilon and rng.random() < epsilon:
        min_visits = max(1.0, 0.2 * float(visits[greedy]))
        alternatives = np.flatnonzero(visits[:P] >= min_visits)
        alternatives = alternatives[alternatives != greedy]
        if values is not None and visits[greedy] > 0 and len(alternatives):
            q_best = float(values[greedy]) / float(visits[greedy])
            q_alt = values[alternatives] / visits[alternatives]
            alternatives = alternatives[q_alt >= q_best - 0.25]
        if len(alternatives):
            weights = visits[alternatives].astype(np.float64)
            weights /= weights.sum()
            return int(rng.choice(alternatives, p=weights))
    return greedy


def _corner_candidates(quadrant, size=19):
    """Classic Go opening points (star, komoku, san-san, mokuhazushi) in one corner quadrant."""
    base = ((3, 3), (2, 3), (3, 2), (2, 2)) if size < 19 else ((3, 3), (2, 3), (3, 2), (2, 2), (3, 4), (4, 3))
    flip_r = bool(quadrant & 2)
    flip_c = bool(quadrant & 1)
    pts = []
    for r, c in base:
        rr = (size - 1) - r if flip_r else r
        cc = (size - 1) - c if flip_c else c
        pts.append(rr * 19 + cc)
    return pts


def _sample_corner_opening(rng, size=19):
    """Sample a realistic 2- or 4-move opening occupying distinct empty corners."""
    n_moves = 4 if rng.random() < 0.7 else 2
    quads = rng.permutation(4)[:n_moves]
    b = Board.start()
    for q in quads:
        pts = _corner_candidates(int(q), size)
        a = int(pts[int(rng.integers(len(pts)))])
        b = b.child(a, checked=False)
    return b


def play(net, other, games, sims, rng, training=True, guide=0., temperature=1., epsilon=0.,
         forks=None, forks_per_game=0, fork_rng=None, fast_sims=0, full_prob=1.0,
         opening_seed_prob=0.0):
    """One synchronized batch with per-actor MCTS tree reuse, PCR, and ownership labels."""
    cur_size = get_board_size()
    ply_limit = get_ply_limit()
    boards = [Board.start() for _ in range(games)]
    if training and cur_size >= 13 and opening_seed_prob > 0.0 and rng is not None:
        # Pair-seed half the games with balanced distinct-corner openings so the network
        # sees real whole-board fuseki while keeping empty-board starts for the remaining games.
        for i in range(0, games, 2):
            if rng.random() < opening_seed_prob:
                seeded = _sample_corner_opening(rng, cur_size)
                boards[i] = seeded
                if i + 1 < games:
                    boards[i + 1] = Board.from_buffer_copy(seeded)
    start_plies = [b.ply for b in boards]
    histories = [[] for _ in boards]
    sides = [1 if i%2 == 0 else -1 for i in range(games)]
    use_pcr = bool(training and fast_sims > 0 and fast_sims < sims and full_prob < 1.0)

    # Maintain one pure C++ MCTS tree per (actor, game) so distinct networks never share values.
    distinct_actors = other is not None and other is not net
    trees_primary = [MCTSTree() for _ in range(games)]
    trees_other = [MCTSTree() for _ in range(games)] if distinct_actors else None
    for i, b in enumerate(boards):
        trees_primary[i].sync(b)
        if trees_other is not None:
            trees_other[i].sync(b)

    try:
        while any(not b.over for b in boards):
            groups = {}
            for i, b in enumerate(boards):
                if not b.over:
                    actor = net if other is None or b.turn == sides[i] else other
                    groups.setdefault(actor, []).append(i)
            for actor, ids in groups.items():
                actor_trees = trees_primary if (not distinct_actors or actor is net) else trees_other
                sub_trees = [actor_trees[i] for i in ids]
                if use_pcr:
                    full_flags = [bool(rng.random() < full_prob) for _ in ids]
                    move_sims = [sims if f else fast_sims for f in full_flags]
                    move_noise = full_flags
                else:
                    full_flags = [True] * len(ids)
                    move_sims = sims
                    move_noise = training
                if search is _default_search:
                    results = search(
                        [boards[i] for i in ids], actor, move_sims, rng, move_noise, guide,
                        temperature, sub_trees, not training, training
                    )
                else:
                    results = search(
                        [boards[i] for i in ids], actor, sims, rng, training, guide, temperature
                    )
                for i, is_full, (pi, w, visits, prior) in zip(ids, full_flags, results):
                    b = boards[i]
                    is_primary = (not distinct_actors) or (b.turn == sides[i])
                    # Include both colors: even if the learner loses every game,
                    # each trajectory supplies alternating win/loss/ownership targets.
                    if training:
                        histories[i].append((b, pi, is_full, is_primary))
                    a = choose_move(b.ply, pi, visits, prior, rng, training, epsilon, w)
                    boards[i] = b.child(a, checked=False)
                    trees_primary[i].advance(a)
                    if trees_other is not None:
                        trees_other[i].advance(a)
    finally:
        for t in trees_primary:
            t.close()
        if trees_other is not None:
            for t in trees_other:
                t.close()
    samples, margins = [], []
    for i, b in enumerate(boards):
        if training:
            history = histories[i]
            sp = start_plies[i]
            if (len(history) != b.ply - sp or len(history) < 2 or
                    any(board.ply != sp + j for j, (board, *_) in enumerate(history))):
                raise RuntimeError(f"第 {i+1} 盘未完整记录双方局面")
            if forks is not None:
                full_history = [(board, pi) for board, pi, is_full, _ in history if is_full]
                forks.extend(sample_forks(full_history, forks_per_game, fork_rng))
        score = b.score()
        owner = b.ownership()
        margins.append(score*sides[i])
        primary_won = (score * sides[i]) > 0.0
        for board, pi, is_full, is_primary in histories[i]:
            if not is_full:
                p_weight = 0.0
            elif not distinct_actors or is_primary:
                p_weight = 1.0
            else:
                # Only learn policy from lagged EMA moves when EMA actually won the game.
                p_weight = 0.5 if not primary_won else 0.0
            # The same terminal result provides win, margin, and SxS ownership labels.
            feats = board.features()
            if cur_size == 19:
                x_out = feats
                pi_out = pi.astype(np.float32, copy=False)
                own_out = (owner * board.turn).astype(np.int8)
            else:
                x_out = np.ascontiguousarray(feats[:, :cur_size, :cur_size])
                pi_board = pi[:P].reshape(19, 19)[:cur_size, :cur_size].ravel()
                pi_out = np.concatenate((pi_board, pi[P:])).astype(np.float32, copy=False)
                own_out = np.ascontiguousarray((owner[:cur_size, :cur_size] * board.turn).astype(np.int8))
            samples.append((
                x_out,
                pi_out,
                np.float32(board.turn * np.sign(score)),
                np.float32(board.turn * score),
                own_out,
                np.float32(p_weight),
            ))
    return samples, np.asarray(margins), sum(b.ply == ply_limit for b in boards)


def evaluate(net, other, args):
    start = time.monotonic()
    # Greedy MCTS is deterministic. Repeating identical empty openings adds no evidence.
    _, margins, capped = play(net, other, 2, args.sims, np.random.default_rng(0), False)
    wins = margins > 0
    print(f"black={int(wins[0])}/1 white={int(wins[1])}/1"
          f" black_margin={margins[0]:+.1f} white_margin={margins[1]:+.1f}"
          f" win={wins.mean():.1%} mean_margin={margins.mean():.1f} capped={capped}"
          f" seconds={time.monotonic()-start:.1f}", flush=True)
    return wins.mean()
