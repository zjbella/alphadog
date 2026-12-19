"""Same-position policy ranking from paired, frozen-policy continuations."""
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from az19 import Board, Node, OPENING_PLIES, P, get_board_size, get_ply_limit


@dataclass(frozen=True)
class Fork:
    board: Board
    first: int
    second: int


def sample_forks(history, count, rng):
    """Sample across the game, avoiding forced moves and near-empty openings."""
    eligible = []
    for board, pi in history:
        if board.ply < OPENING_PLIES:
            continue
        candidates = np.flatnonzero(pi[:P])
        if candidates.size >= 2:
            eligible.append((board, candidates, pi))
    forks = []
    if not eligible or not count:
        return forks
    for group in np.array_split(np.arange(len(eligible)), min(count, len(eligible))):
        board, moves, pi = eligible[rng.choice(group)]
        # Randomize ties, without preferring low-numbered moves.
        moves = rng.permutation(moves)
        a, b = moves[np.argsort(-pi[moves], kind="stable")[:2]]
        forks.append(Fork(board, int(a), int(b)))
    return forks


@torch.inference_mode()
def finish(boards, ema, rng):
    """Each adjacent A/B pair shares Gumbel draws, independent across trials and plies."""
    ema.eval()
    device = next(ema.parameters()).device
    active = [i for i, b in enumerate(boards) if not b.over]
    cur_size = get_board_size()
    while active:
        # Index by the original pair, even after one branch terminates early.
        noise = rng.gumbel(size=(len(boards) // 2, P + 1)) if rng is not None else None
        pending = []
        for start in range(0, len(active), 128):
            ids = active[start:start + 128]
            x_full = np.stack([boards[i].features() for i in ids])
            if cur_size == 19:
                x_in = x_full
            else:
                x_in = np.ascontiguousarray(x_full[:, :, :cur_size, :cur_size])
            inputs = torch.as_tensor(x_in, dtype=torch.float32, device=device)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits, _ = ema(inputs.contiguous(memory_format=torch.channels_last))
            logits_np = logits.float().cpu().numpy()
            if cur_size < 19:
                full_logits = np.full((len(ids), P + 1), -1e9, dtype=np.float32)
                full_logits[:, P] = logits_np[:, cur_size * cur_size]
                board_view = full_logits[:, :P].reshape(len(ids), 19, 19)
                board_view[:, :cur_size, :cur_size] = logits_np[:, :cur_size * cur_size].reshape(
                    len(ids), cur_size, cur_size
                )
                logits_np = full_logits
            for i, features, row in zip(ids, x_full, logits_np):
                node = Node(boards[i])
                # expand masks illegal points and applies the shared opening rule.
                node.expand(features, row, 0., False, None, 0.)
                if noise is None:
                    action = node.prior.argmax()
                else:
                    # Gumbel-max draws from the masked prior at temperature 0.65.
                    legal = np.flatnonzero(node.prior)
                    perturbed = np.log(node.prior[legal]) + .65 * noise[i // 2, legal]
                    action = legal[perturbed.argmax()]
                boards[i] = boards[i].child(int(action), checked=False)
                if not boards[i].over:
                    pending.append(i)
        active = pending


def compare(forks, ema, repeats=1, rng=None):
    """Compare mean terminal margins, requiring majority support for the ranking."""
    if repeats < 1 or (repeats > 1 and rng is None):
        raise ValueError("多次续局需要有效的随机数生成器和正次数")
    if not forks:
        return []
    boards = [f.board.child(a) for f in forks for _ in range(repeats)
              for a in (f.first, f.second)]
    finish(boards, ema, rng if repeats > 1 else None)
    cur_size = get_board_size()
    ply_limit = get_ply_limit()
    pairs = []
    for i, f in enumerate(forks):
        trials = boards[2*i*repeats:2*(i+1)*repeats]
        # Avoid partial estimates if any continuation was cut off.
        if any(b.ply == ply_limit for b in trials):
            continue
        margins = np.array([b.score() for b in trials]).reshape(repeats, 2) * f.board.turn
        left, right = margins.mean(axis=0)
        gap = float(left - right)
        support = np.count_nonzero((margins[:, 0] - margins[:, 1]) * gap > 0)
        if abs(gap) < 2 or support * 2 <= repeats:
            continue
        good, bad = (f.first, f.second) if gap > 0 else (f.second, f.first)
        feats = f.board.features()
        if cur_size < 19:
            feats = np.ascontiguousarray(feats[:, :cur_size, :cur_size])
            good = (good // 19) * cur_size + (good % 19)
            bad = (bad // 19) * cur_size + (bad % 19)
        pairs.append((feats, good, bad, abs(gap)))
    return pairs


def ranking_loss(logits, good, bad, gap):
    """Pairwise logistic loss. A single large swing cannot dominate the batch."""
    rows = torch.arange(len(good), device=logits.device)
    difference = logits[rows, good] - logits[rows, bad]
    return (F.softplus(-difference) * (gap / 10.).clamp(max=1.)).mean()


def pair_batch_loss(net, examples, rng):
    """Rotate and reflect both candidate points with their board before ranking."""
    device = next(net.parameters()).device
    x, good, bad, gap = [torch.as_tensor(np.stack(col), device=device)
                         for col in zip(*examples)]
    s = x.shape[-1]
    order = torch.arange(s * s, device=device).reshape(s, s)
    k = int(rng.integers(4))
    x, order = x.rot90(k, (-2, -1)), order.rot90(k)
    if rng.random() < .5:
        x, order = x.flip(-1), order.flip(-1)
    # order is new index -> old index. Invert it to move the labels.
    remap = order.flatten().argsort()
    logits, _ = net(x.float().contiguous(memory_format=torch.channels_last))
    return ranking_loss(logits, remap[good], remap[bad], gap.float())
