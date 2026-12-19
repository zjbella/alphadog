"""Policy/value training, the score regression task and EMA."""
import numpy as np
import torch
from torch.nn import functional as F

from az19 import P
from training.preference import pair_batch_loss


def move_entropy(logits, x):
    # Entropy over playable board points only. Pass retains its supervised target.
    allowed = (x[:, 6].flatten(1) > 0) & (x[:, 9].flatten(1) == 0)
    masked = logits[:, :P].masked_fill(~allowed, -1e9)
    logp = F.log_softmax(masked, dim=1)
    h = -(logp.exp()*logp).sum(1)
    return (h * allowed.any(1)).mean()


def epoch_groups(size, updates, rng):
    return np.array_split(rng.permutation(size), min(size, updates))


def score_head(channels):
    return torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(),
                               torch.nn.Linear(channels, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))


def outcome_weights(data):
    """Reduce color shortcuts in value learning, keeping both sides of a game together."""
    black_won = np.fromiter(((x[4, 0, 0] > 0) == (z > 0) for x, _, z, _ in data),
                            dtype=bool, count=len(data))
    counts = np.bincount(black_won, minlength=2)
    # Square-root correction, capped at 2:1 to limit the effect of a rare upset.
    weights = np.sqrt(counts.max() / counts.clip(min=1)).clip(max=2)
    sample = weights[black_won.astype(int)]
    return (sample / sample.mean()).astype(np.float32)


def optimize(net, opt, data, args, rng, scorer=None, pairs=(), pair_rng=None):
    net.train()
    if scorer is not None:
        # Keep first-stage running statistics stable on small batches of correlated states.
        for layer in net.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
    device = next(net.parameters()).device
    losses = []
    if scorer is not None:
        # Exactly one pass over every move from both sides, with a fixed update budget.
        value_weights = torch.as_tensor(outcome_weights(data), device=device)
        groups = epoch_groups(len(data), args.updates, rng)
    else:
        groups = rng.integers(len(data), size=(args.updates, args.batch))
    # Distribute the current round's pairs over the existing optimizer steps.
    pair_groups = np.array_split(pair_rng.permutation(len(pairs)), len(groups)) if pairs else None
    for update, group in enumerate(groups):
        opt.zero_grad(set_to_none=True)
        metrics = torch.zeros(6, device=device)
        for offset in range(0, len(group), args.batch):
            indices = group[offset:offset+args.batch]
            batch = [data[i] for i in indices]
            x, pi, z, margin = [torch.as_tensor(np.stack(col), device=device, dtype=torch.float32)
                      for col in zip(*batch)]
            # Apply the same dihedral symmetry to input and move target, preserving pass.
            k = int(rng.integers(4))
            flip = rng.random() < .5
            def symmetry(t):
                t = t.rot90(k, (-2, -1))
                return t.flip(-1) if flip else t
            x = symmetry(x).contiguous(memory_format=torch.channels_last)
            pi = torch.cat((symmetry(pi[:, :P].reshape(-1, 19, 19)).flatten(1), pi[:, P:]), 1)
            if scorer is None:
                logits, v = net(x)
            else:
                logits, v, features = net(x, return_features=True)
            margin_loss = mae = logits.new_zeros(())
            if scorer is not None:
                pred = scorer(features).flatten()
                margin_loss = F.smooth_l1_loss(pred, margin/100.)
                mae = (pred.detach()*100.-margin).abs().mean()
            policy = -(pi*F.log_softmax(logits, dim=1)).sum(1).mean()
            squared_error = (v - z).square()
            if scorer is not None:
                squared_error = squared_error * value_weights[indices]
            value = squared_error.mean()
            entropy = move_entropy(logits, x)
            weight = len(batch)/len(group)
            loss = policy+value-(args.entropy if scorer is not None else 0.)*entropy
            if scorer is not None:
                loss = loss + args.score_weight*margin_loss
            (loss*weight).backward()
            metrics[:5] += torch.stack((policy.detach(), value.detach(), entropy.detach(), margin_loss.detach(), mae))*weight
        if pair_groups is not None and len(pair_groups[update]):
            examples = [pairs[i] for i in pair_groups[update]]
            rank = pair_batch_loss(net, examples, pair_rng)
            scale = len(examples) * len(groups) / len(pairs)
            (args.rank_weight * rank * scale).backward()
            metrics[5] = rank.detach() * scale
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        if scorer is not None:
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 2.)
        opt.step()
        losses.append(metrics)
    return torch.stack(losses).mean(0).tolist()


@torch.no_grad()
def ema_step(ema, net, decay):
    for old, new in zip(ema.state_dict().values(), net.state_dict().values()):
        if old.is_floating_point():
            old.lerp_(new, 1-decay)
        else:
            old.copy_(new)
