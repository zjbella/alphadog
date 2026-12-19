"""Run games for training and paired, color-swapped evaluation with MCTS tree reuse."""
import time

import numpy as np

from az19 import Board, MCTSTree, P, LIMIT, search, best_action


def choose_move(ply, pi, visits, prior, rng, training, epsilon):
    if training and ply < 100:
        return int(rng.choice(P+1, p=pi))
    greedy = best_action(visits, prior)
    if training and ply < 300 and epsilon and rng.random() < epsilon:
        alternatives = np.flatnonzero(visits[:P])
        alternatives = alternatives[alternatives != greedy]
        if len(alternatives):
            return int(rng.choice(alternatives))
    return greedy


def play(net, other, games, sims, rng, training=True, guide=0., temperature=1., epsilon=0.):
    """One synchronized batch with per-actor MCTS tree reuse and early stopping."""
    boards = [Board.start() for _ in range(games)]
    if not training:
        # Each pair starts from the same four legal opening moves, with colors swapped.
        for i in range(0, games, 2):
            b = Board.start()
            for _ in range(4):
                b = b.child(int(rng.choice(np.flatnonzero(b.features()[6]))))
            boards[i] = boards[i+1] = b
    histories = [[] for _ in boards]
    sides = [1 if i%2 == 0 else -1 for i in range(games)]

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
                # Pass extra arguments positionally for compatibility with unit test mocks.
                results = search(
                    [boards[i] for i in ids], actor, sims, rng, training, guide, temperature,
                    sub_trees, not training, training
                )
                for i, (pi, _, visits, prior) in zip(ids, results):
                    b = boards[i]
                    # Include both colors: even if the learner loses every game,
                    # each trajectory supplies alternating win/loss targets.
                    if training:
                        histories[i].append((b.features(), pi, b.turn))
                    a = choose_move(b.ply, pi, visits, prior, rng, training, epsilon)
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
            if (len(history) != b.ply or len(history) < 2 or
                    any(side != (-1 if j%2 else 1) for j, (_, _, side) in enumerate(history))):
                raise RuntimeError(f"第 {i+1} 盘未完整记录双方局面")
        score = b.score()
        margins.append(score*sides[i])
        for x, pi, side in histories[i]:
            # The same terminal margin provides both targets, in the mover's frame.
            samples.append((x, pi, side*np.sign(score), side*score))
    return samples, np.asarray(margins), sum(b.ply == LIMIT for b in boards)


def evaluate(net, other, args):
    start = time.monotonic()
    rng = np.random.default_rng(args.seed+100000)
    results, capped = [], 0
    for i in range(0, 2*args.pairs, args.games):
        _, margin, caps = play(net, other, min(2*args.pairs-i, args.games), args.sims, rng, False)
        results.extend(margin)
        capped += caps
    wins = np.array(results) > 0
    print(f"black={wins[::2].sum()}/{args.pairs} white={wins[1::2].sum()}/{args.pairs}"
          f" win={wins.mean():.1%} mean_margin={np.mean(results):.1f} capped={capped}"
          f" seconds={time.monotonic()-start:.1f}", flush=True)
    return wins.mean()
