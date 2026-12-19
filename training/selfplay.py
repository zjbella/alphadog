"""Run games for training and paired, color-swapped evaluation with MCTS tree reuse."""
import time

import numpy as np

from az19 import Board, MCTSTree, P, LIMIT, endgame_action, search as _default_search, best_action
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


def prune_policy(w, visits, prior):
    """Remove up to the forced quota without making a rival outscore the leader."""
    n = visits.copy()
    leader = best_action(n, prior)
    total = n.sum()
    if total <= 0:
        return prior.copy()
    u = 1.5 * np.sqrt(1 + total) * prior
    q = np.divide(w, n, out=np.zeros_like(w), where=n > 0)
    threshold = q[leader] + u[leader] / (1 + n[leader])
    quota = np.maximum(1, np.ceil(np.sqrt(2 * prior * total)))
    for i in np.flatnonzero(n):
        if i == leader:
            continue
        floor = max(0, n[i] - quota[i])
        while n[i] > floor and q[i] + u[i] / n[i] < threshold:
            n[i] -= 1
    return n / n.sum()


def play(net, other, games, sims, rng, training=True, guide=0., temperature=1., epsilon=0.,
         forks=None, forks_per_game=0, fork_rng=None, fast_sims=0, full_prob=1.0, global_visits=4):
    """One synchronized batch with per-actor MCTS tree reuse, PCR, and ownership labels."""
    boards = [Board.start() for _ in range(games)]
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
                        temperature, sub_trees, not training, training,
                        global_visits=global_visits if training else min(4, sims // 4),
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
                        target = prune_policy(w, visits, prior) if is_full else pi
                        histories[i].append((b, target, is_full, is_primary))
                    a = choose_move(b.ply, pi, visits, prior, rng, training, epsilon, w)
                    chosen = endgame_action(b, actor, a, visits, prior)
                    if training and a != chosen:
                        target.fill(0)
                        target[chosen] = 1
                    a = chosen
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
                    any(board.ply != j for j, (board, *_) in enumerate(history))):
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
            # The same terminal result provides win, margin, and 361-point ownership labels.
            samples.append((
                board.features(),
                pi.astype(np.float32, copy=False),
                np.float32(board.turn * np.sign(score)),
                np.float32(board.turn * score),
                (owner * board.turn).astype(np.int8),
                np.float32(p_weight), np.int16(board.ply),
            ))
    return samples, np.asarray(margins), sum(b.ply == LIMIT for b in boards)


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
