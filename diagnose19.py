"""Compare search decisions on identical non-terminal positions, without training."""
from pathlib import Path
import argparse
import numpy as np
import torch
from az19 import Board, P, best_action, load_net, search
from training.selfplay import play


def positions(base):
    # Four independent random openings, then base vs base. Keep one board every 8 moves.
    rng = np.random.default_rng(816)
    games = [Board.start() for _ in range(4)]
    for _ in range(4):
        games = [b.child(int(rng.choice(np.flatnonzero(b.features()[6])))) for b in games]
    sample = []
    for step in range(360):
        games = [b for b in games if not b.over]
        if not games:
            break
        if step%8 == 0:
            sample.extend(games)
        results = search(games, base, 8, rng)
        games = [b.child(best_action(n, p)) for b, (_, _, n, p) in zip(games, results)]
    return sample


def report(name, net, boards):
    rng = np.random.default_rng(123)
    outcomes = []
    for i in range(0, len(boards), 32):
        batch = boards[i:i+32]
        for b, (_, _, n, p) in zip(batch, search(batch, net, 16, rng)):
            captures = b.features()[7].ravel().astype(bool)
            move = best_action(n, p)
            outcomes.append((np.count_nonzero(n), p.max(), captures.any(),
                             move < P and captures[move], n.max() == 16,
                             -np.sum(p[p > 0]*np.log(p[p > 0]))))
    support, top, available, captured, single, entropy = np.array(outcomes).T
    print(f"{name} entropy={entropy.mean():.3f} positions={len(boards)} visited={support.mean():.2f} "
          f"single={single.mean():.1%} max_prior={top.mean():.1%} "
          f"capture={int(captured.sum())}/{int(available.sum())}", flush=True)


def color_report(name, net):
    """Count each deterministic opening once and rescore the same terminal boards."""
    margins = []
    for seed in (73, 2026):
        rng = np.random.default_rng(seed + 100000)
        _, scores, _ = play(net, net, 32, 16, rng, training=False)
        if not np.array_equal(scores[::2], -scores[1::2]):
            raise RuntimeError("同模型换色复盘结果不一致")
        margins.extend(scores[::2])
    print(name, "black_wins", sum(x > 0 for x in margins), "of", len(margins),
          "komi_flips", sum(-7.5 < x < 0 for x in margins),
          "black_margins", *margins, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--color", action="store_true", help="同模型换色自弈并检查贴目影响")
    parser.add_argument("models", nargs="*", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    base = load_net("stage1/base.pt", "cpu")
    if args.color:
        color_report("stage1/base.pt", base)
        for path in args.models:
            color_report(path, load_net(path, "cpu"))
        raise SystemExit
    boards = positions(base)
    report("base", base, boards)
    for path in args.models:
        report(path, load_net(path, "cpu"), boards)
