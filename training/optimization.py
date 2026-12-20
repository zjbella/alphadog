"""Policy/value training, auxiliary score & ownership heads, and EMA."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from az19 import P
from training.preference import pair_batch_loss


def move_entropy(logits, x):
    # Entropy over playable board points only. Pass retains its supervised target.
    p_cur = x.shape[-2] * x.shape[-1]
    allowed = (x[:, 6].flatten(1) > 0) & (x[:, 9].flatten(1) == 0)
    masked = logits[:, :p_cur].masked_fill(~allowed, -1e9)
    logp = F.log_softmax(masked, dim=1)
    h = -(logp.exp()*logp).sum(1)
    return (h * allowed.any(1)).mean()


def epoch_groups(size, updates, rng):
    return np.array_split(rng.permutation(size), min(size, updates))


class ScoreHead(nn.Module):
    """Auxiliary margin head using both mean and max spatial pooling."""
    def __init__(self, channels):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * channels, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, features):
        mean_pool = features.mean(dim=(2, 3))
        max_pool = features.amax(dim=(2, 3))
        return self.net(torch.cat((mean_pool, max_pool), dim=1))


def score_head(channels):
    return ScoreHead(channels)


def ownership_head(channels):
    """Auxiliary 19x19 per-intersection territory ownership head (training only)."""
    return nn.Conv2d(channels, 1, 1)


def outcome_weights(data):
    """Reduce color shortcuts in value learning, keeping both sides of a game together."""
    black_won = np.fromiter(((row[0][4, 0, 0] > 0) == (row[2] > 0) for row in data),
                            dtype=bool, count=len(data))
    counts = np.bincount(black_won, minlength=2)
    # Square-root correction, capped at 2:1 to limit the effect of a rare upset.
    weights = np.sqrt(counts.max() / counts.clip(min=1)).clip(max=2)
    sample = weights[black_won.astype(int)]
    return (sample / sample.mean()).astype(np.float32)


def optimize(net, opt, data, args, rng, scorer=None, pairs=(), pair_rng=None,
             owner_head=None, freeze_bn=None, entropy_weight=None,
             ref_net=None, kl_weight=0.0):
    net.train()
    if freeze_bn is None:
        freeze_bn = scorer is not None
    if freeze_bn:
        # Keep first-stage running statistics stable on correlated states.
        for layer in net.modules():
            if isinstance(layer, torch.nn.BatchNorm2d):
                layer.eval()
    device = next(net.parameters()).device
    has_rich = len(data[0]) >= 6
    use_aux = scorer is not None or owner_head is not None
    ent_w = (getattr(args, "entropy", 0.0) if entropy_weight is None else float(entropy_weight))
    score_w = getattr(args, "score_weight", 0.0)
    own_w = getattr(args, "ownership_weight", 0.0)
    rank_w = getattr(args, "rank_weight", 0.0)
    kl_w = float(kl_weight) if (ref_net is not None and kl_weight) else 0.0

    value_weights = torch.as_tensor(outcome_weights(data), device=device)
    black_won_n = sum(1 for row in data if (row[0][4, 0, 0] > 0) == (row[2] > 0))
    # Dampen binary win/loss MSE when all games share one winner to avoid color-shortcut collapse;
    # ownership and score margin heads still provide rich continuous supervision.
    value_scale = 0.25 if (black_won_n == 0 or black_won_n == len(data)) else 1.0
    if has_rich:
        p_weights_all = np.fromiter((float(row[5]) for row in data), dtype=np.float32, count=len(data))
    else:
        p_weights_all = np.ones(len(data), dtype=np.float32)

    groups = epoch_groups(len(data), args.updates, rng)

    # Distribute preference pairs smoothly across all steps (no sparse multi-x spikes).
    pair_batches = None
    if pairs:
        if len(pairs) >= len(groups):
            pair_batches = [
                [pairs[i] for i in idx]
                for idx in np.array_split(pair_rng.permutation(len(pairs)), len(groups))
            ]
        else:
            perm = pair_rng.permutation(len(pairs))
            pair_batches = [[pairs[int(perm[u % len(pairs)])]] for u in range(len(groups))]

    losses = []
    for update, group in enumerate(groups):
        opt.zero_grad(set_to_none=True)
        metrics = torch.zeros(8, device=device)
        group_p_sum = float(p_weights_all[group].sum())
        for offset in range(0, len(group), args.batch):
            indices = group[offset:offset+args.batch]
            batch = [data[i] for i in indices]
            if has_rich:
                x, pi, z, margin, owner, pw = [
                    torch.as_tensor(np.stack(col), device=device, dtype=torch.float32)
                    for col in zip(*batch)
                ]
            else:
                x, pi, z, margin = [
                    torch.as_tensor(np.stack(col), device=device, dtype=torch.float32)
                    for col in zip(*batch)
                ]
                owner = None
                pw = torch.ones(len(batch), device=device, dtype=torch.float32)

            # Apply the same dihedral symmetry to input, move target, and ownership map.
            k = int(rng.integers(4))
            flip = rng.random() < .5

            def symmetry(t):
                t = t.rot90(k, (-2, -1))
                return t.flip(-1) if flip else t

            s = x.shape[-1]
            p_cur = s * s
            x = symmetry(x).contiguous(memory_format=torch.channels_last)
            pi = torch.cat((symmetry(pi[:, :p_cur].reshape(-1, s, s)).flatten(1), pi[:, p_cur:]), 1)
            if owner is not None:
                owner = symmetry(owner)

            if use_aux:
                logits, v, features = net(x, return_features=True)
            else:
                logits, v = net(x)
                features = None

            margin_loss = mae = own_loss = logits.new_zeros(())
            if scorer is not None:
                pred = scorer(features).flatten()
                margin_loss = F.smooth_l1_loss(pred, margin / 100.)
                mae = (pred.detach() * 100. - margin).abs().mean()
            if owner_head is not None and owner is not None:
                own_pred = torch.tanh(owner_head(features).squeeze(1))
                own_loss = F.mse_loss(own_pred, owner)

            per_policy = -(pi * F.log_softmax(logits, dim=1)).sum(1)
            if group_p_sum > 0.0:
                policy_term = (per_policy * pw).sum() / group_p_sum
            else:
                policy_term = logits.new_zeros(())

            squared_error = (v - z).square() * value_weights[indices]
            value = squared_error.mean()
            entropy = move_entropy(logits, x)
            weight = len(batch) / len(group)

            loss = policy_term + weight * (value_scale * value - ent_w * entropy)
            kl_loss = logits.new_zeros(())
            if kl_w > 0.0:
                with torch.inference_mode():
                    ref_logits, _ = ref_net(x)
                legal_all = torch.cat(
                    (x[:, 6].flatten(1) > 0, torch.ones((len(x), 1), device=device, dtype=torch.bool)),
                    dim=1,
                )
                ref_masked = ref_logits.float().masked_fill(~legal_all, -1e9)
                cur_masked = logits.float().masked_fill(~legal_all, -1e9)
                ref_probs = F.softmax(ref_masked, dim=1)
                kl_loss = F.kl_div(F.log_softmax(cur_masked, dim=1), ref_probs, reduction="batchmean")
                loss = loss + weight * kl_w * kl_loss
            if scorer is not None:
                loss = loss + weight * score_w * margin_loss
            if owner_head is not None and owner is not None:
                loss = loss + weight * own_w * own_loss
            loss.backward()

            metrics[0] += policy_term.detach()
            metrics[1] += value.detach() * weight
            metrics[2] += entropy.detach() * weight
            metrics[3] += margin_loss.detach() * weight
            metrics[4] += mae * weight
            metrics[6] += own_loss.detach() * weight
            metrics[7] += kl_loss.detach() * weight

        if pair_batches is not None and len(pair_batches[update]):
            rank = pair_batch_loss(net, pair_batches[update], pair_rng)
            (rank_w * rank).backward()
            metrics[5] = rank.detach()

        torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
        if scorer is not None:
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 2.)
        if owner_head is not None:
            torch.nn.utils.clip_grad_norm_(owner_head.parameters(), 2.)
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
