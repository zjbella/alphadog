"""Evaluate final score margin on positions from a separate, fixed policy."""
import argparse
from pathlib import Path

import numpy as np
import torch

from az19 import Board, best_action, load_net, search
from training.optimization import score_head


def held_out_games(reference, games=8, seed=56123):
    rng = np.random.default_rng(seed)
    boards = [Board.start() for _ in range(games)]
    for _ in range(4):
        boards = [b.child(int(rng.choice(np.flatnonzero(b.features()[6])))) for b in boards]
    snapshots = []
    while True:
        ids = [i for i, b in enumerate(boards) if not b.over]
        if not ids:
            break
        active = [boards[i] for i in ids]
        for i, b, result in zip(ids, active, search(active, reference, 16, rng)):
            if b.ply in (50, 101, 150, 201, 250, 301):
                snapshots.append((i, b))
            boards[i] = b.child(best_action(result[2], result[3]))
    return snapshots, boards


@torch.inference_mode()
def assess(model, reference):
    ck = torch.load(model, map_location="cpu", weights_only=True)
    net = load_net(model, "cpu")
    head = score_head(net.config[0]).eval()
    head.load_state_dict(ck["score_head"])
    samples, final = held_out_games(load_net(reference, "cpu"))
    x = torch.tensor(np.stack([b.features() for _, b in samples]), dtype=torch.float32)
    target = torch.tensor([b.turn*final[i].score() for i, b in samples])
    pred = head(net.trunk(x)).flatten()*100.
    black = torch.tensor([b.turn == 1 for _, b in samples])
    current = torch.tensor([b.turn*b.score() for _, b in samples])
    print(f"games={len(final)} positions={len(samples)}")
    for label, estimate in [("head", pred), ("current_score", current), ("zero", torch.zeros_like(pred))]:
        diff = estimate-target
        print(f"{label} mae={diff.abs().mean():.2f} bias={diff.mean():.2f} black_mae={diff[black].abs().mean():.2f} white_mae={diff[~black].abs().mean():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("stage2/latest.pt"))
    parser.add_argument("--reference", type=Path, default=Path("stage1/base.pt"))
    args = parser.parse_args()
    torch.set_num_threads(2)
    assess(args.model, args.reference)
