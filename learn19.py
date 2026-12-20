"""Neural MCTS self-play with Playout Cap Randomization, ownership/score heads, and EMA."""
import argparse
import copy
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

from az19 import Net, OPENING_PLIES, load_net, set_board_size
from training.optimization import ema_step, optimize, ownership_head, score_head
from training.replay import pack_round, unpack_round, with_replay
from training.selfplay import evaluate, play
from training.preference import compare
from training.expand import expand_network


def arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    for name in ("stage1", "stage2", "eval"):
        p = commands.add_parser(name)
        base = name == "stage1"
        p.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
        p.add_argument("--threads", type=int, default=2)
        p.add_argument("--board-size", type=int, choices=[9, 13, 19], default=19,
                       help="棋盘尺寸（9/13/19），支持多尺寸课程学习")
        p.add_argument("--sims", type=int, default=32 if name == "eval" else 48)
        if name == "eval":
            p.add_argument("--model", type=Path, default=Path("stage2/latest.pt"))
            p.add_argument("--against", type=Path, default=Path("models/best.pt"))
            continue
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--games", type=int, default=8)
        p.add_argument("--out", type=Path, default=Path(name))
        p.add_argument("--resume", action="store_true")
        p.add_argument("--rounds", type=int, default=6 if base else 20)
        p.add_argument("--anneal-rounds", type=int, default=6 if base else 16,
                       help="学习率与先验退火周期（独立于 --rounds 以保证续训一致）")
        p.add_argument("--updates", type=int, default=48)
        p.add_argument("--batch", type=int, default=32)
        p.add_argument("--lr", type=float, default=.0005 if base else .0002)
        p.add_argument("--min-lr", type=float, default=.0002 if base else .00003)
        p.add_argument("--guide", type=float, default=1. if base else .5)
        p.add_argument("--fast-sims", type=int, default=0,
                       help="Playout Cap Randomization 快速模拟次数，0 表示禁用")
        p.add_argument("--full-prob", type=float, default=.35,
                       help="使用完整模拟并计入策略训练的概率")
        p.add_argument("--score-weight", type=float, default=.2)
        p.add_argument("--ownership-weight", type=float, default=1.5)
        p.add_argument("--score-lr", "--aux-lr", dest="score_lr", type=float, default=.003)
        p.add_argument("--replay-rounds", type=int, default=4 if base else 16)
        p.add_argument("--replay-ratio", type=float, default=1.0 if base else 1.5)
        p.add_argument("--opening-seed-prob", type=float, default=0.0,
                       help="训练对局以经典空角开局起步的概率（其余从空盘开始）")
        if base:
            p.add_argument("--expand-from", type=Path, help="扩容旧阶段一网络，重新初始化 AdamW")
            p.add_argument("--channels", type=int, default=64)
            p.add_argument("--blocks", type=int, default=4)
        else:
            p.add_argument("--base", type=Path, default=Path("stage1/base.pt"))
            p.add_argument("--decay", type=float, default=.9)
            p.add_argument("--entropy", type=float, default=.01)
            p.add_argument("--temperature", type=float, default=1.15)
            p.add_argument("--epsilon", type=float, default=.08)
            p.add_argument("--forks", type=int, default=0, help="每盘最多比较的局面数，0 表示禁用")
            p.add_argument("--rollouts", type=int, default=3, help="每个候选动作的配对续局次数")
            p.add_argument("--rank-weight", type=float, default=.08)
            p.add_argument("--kl-weight", type=float, default=0.0,
                           help="相对 base 参考策略的合法着点前向 KL 散度锚定权重，0 表示禁用")
            p.add_argument("--value-lr-mult", type=float, default=1.0,
                           help="价值头相对主干/策略头的学习率倍率（SFT 后训练推荐 4-5）")
    a = parser.parse_args(argv)
    if a.stage != "eval" and (a.games % 2 or a.seed < 0):
        parser.error("games 必须为偶数，seed 不得为负")
    zero_ok = ("seed", "guide", "epsilon", "decay", "entropy", "forks",
               "fast_sims", "score_weight", "ownership_weight", "replay_ratio",
               "opening_seed_prob", "kl_weight")
    for key, value in vars(a).items():
        if type(value) in (int, float) and (not np.isfinite(value) or value < 0 or
                (value == 0 and key not in zero_ok)):
            parser.error(f"{key} 数值无效")
    if a.stage != "eval":
        if not (0 < a.full_prob <= 1):
            parser.error("full-prob 应在 (0, 1] 内")
        if a.opening_seed_prob > 1:
            parser.error("opening-seed-prob 不得大于 1")
        if a.min_lr > a.lr:
            parser.error("min-lr 不得大于 lr")
        if a.replay_rounds < 1:
            parser.error("replay-rounds 至少为 1")
    if a.stage == "stage2" and (a.decay >= 1 or a.epsilon > 1 or a.replay_rounds < 2):
        parser.error("decay 应小于 1，epsilon 不超过 1，replay-rounds 至少为 2")
    return a


def step_schedule(step, a, post):
    """Deterministic per-round annealing independent of --rounds so resume is exact."""
    progress = min(1.0, (step - 1) / max(1, a.anneal_rounds - 1)) if a.anneal_rounds > 1 else 0.0
    lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * progress))
    if post:
        # Reach guide=0 by 75% of anneal_rounds so final rounds match guide=0 inference.
        guide = a.guide * max(0.0, 1.0 - progress / 0.75)
        entropy = a.entropy * (1.0 - 0.8 * progress)
    else:
        guide = a.guide * (1.0 - 0.5 * progress)
        entropy = 0.0
    return lr, guide, entropy


def save(path, net, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(config=net.config, net=net.state_dict(), **state), tmp)
    tmp.replace(path)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def initialize(a, device):
    """Restore exactly one endpoint. Stage 2 starts with fresh AdamW moments for new loss/lr."""
    post = a.stage == "stage2"
    target = a.out / ("latest.pt" if post else "base.pt")
    if target.exists() and not a.resume:
        raise FileExistsError(f"{target} 已存在，请指定新目录或使用 --resume")
    schedule = {k: v for k, v in vars(a).items()
                if k not in ("device", "out", "resume", "rounds", "threads", "base", "expand_from")}
    schedule["opening_prior_plies"] = OPENING_PLIES
    schedule["value_weighting"] = "sqrt_outcome_cap2"
    if post:
        if target.resolve() == a.base.resolve():
            raise ValueError("输出不能覆盖第一阶段模型")
        base = load(a.base)
        if base.get("stage", "stage1") != "stage1" or base.get("ema") is not None:
            raise ValueError("--base 必须是第一阶段终点")
        config = base["config"]
        schedule["base_sha256"] = hashlib.sha256(a.base.read_bytes()).hexdigest()
    else:
        config = (a.channels, a.blocks)
        if a.expand_from:
            schedule["expanded_from_sha256"] = hashlib.sha256(a.expand_from.read_bytes()).hexdigest()
    ck = load(target) if a.resume else None
    if ck is not None and (ck.get("stage") != a.stage or ck.get("schedule") != schedule):
        raise ValueError("续训需要相同阶段、起点和训练配置")
    if post:
        has_gp = "global_fc.weight" in base["net"]
    elif ck is not None:
        has_gp = "global_fc.weight" in ck["net"]
    else:
        has_gp = True
    net = Net(*config, global_pool=has_gp).to(device, memory_format=torch.channels_last)
    if not post and not ck and a.expand_from:
        expand_network(net, load(a.expand_from))
    scorer = score_head(config[0]).to(device)
    owner_head = ownership_head(config[0]).to(device)
    ema = None
    ref_net = None
    if post:
        if ck is None:
            net.load_state_dict(base["net"])
            if "score_head" in base:
                try:
                    scorer.load_state_dict(base["score_head"])
                except RuntimeError:
                    pass
            if "ownership_head" in base:
                try:
                    owner_head.load_state_dict(base["ownership_head"])
                except RuntimeError:
                    pass
        ema = copy.deepcopy(net).eval().requires_grad_(False)
        if a.kl_weight > 0.0:
            ref_net = Net(*config, global_pool=has_gp).to(device, memory_format=torch.channels_last)
            ref_net.load_state_dict(base["net"])
            ref_net.eval().requires_grad_(False)
    if post and a.value_lr_mult != 1.0:
        val_ids = {id(p) for p in net.value.parameters()}
        trunk_params = [p for p in net.parameters() if id(p) not in val_ids]
        val_params = list(net.value.parameters())
        param_groups = [
            dict(params=trunk_params, lr=a.lr),
            dict(params=val_params, lr=a.lr * a.value_lr_mult),
            dict(params=list(scorer.parameters()) + list(owner_head.parameters()), lr=a.score_lr),
        ]
    else:
        param_groups = [
            dict(params=net.parameters(), lr=a.lr),
            dict(params=list(scorer.parameters()) + list(owner_head.parameters()), lr=a.score_lr),
        ]
    opt = torch.optim.AdamW(param_groups, weight_decay=1e-4)
    if ck is not None:
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["optimizer"])
        if "score_head" in ck:
            scorer.load_state_dict(ck["score_head"])
        if "ownership_head" in ck:
            owner_head.load_state_dict(ck["ownership_head"])
        if post:
            ema.load_state_dict(ck["ema"])
    return target, schedule, net, opt, ema, scorer, owner_head, ck, ref_net


def train(a, device):
    target, schedule, net, opt, ema, scorer, owner_head, ck, ref_net = initialize(a, device)
    start = ck["step"] if ck else 0
    packed = ck.get("replay", []) if ck else []
    history = [unpack_round(blob) for blob in packed]
    post = ema is not None
    expected_replay = min(start, a.replay_rounds) if a.replay_rounds > 1 else 0
    if len(history) != expected_replay:
        raise ValueError("回放轮数与检查点不符")
    if a.rounds < start:
        raise ValueError("目标轮数小于已完成轮数")
    if start == a.rounds:
        print(f"已完成 {start} 轮")
        return
    a.out.mkdir(parents=True, exist_ok=True)
    def log(line):
        print(line, flush=True)
    log(f"device={device} start={start} target={a.rounds} config={net.config} {schedule}")
    for step in range(start+1, a.rounds+1):
        begin = time.monotonic()
        lr, step_guide, step_entropy = step_schedule(step, a, post)
        opt.param_groups[0]["lr"] = lr
        if post and a.value_lr_mult != 1.0:
            opt.param_groups[1]["lr"] = lr * a.value_lr_mult
        rng = np.random.default_rng(a.seed + step + (1000000 if post else 0))
        exploration = dict(
            guide=step_guide, fast_sims=a.fast_sims, full_prob=a.full_prob,
            opening_seed_prob=a.opening_seed_prob,
        )
        if post:
            exploration.update(temperature=a.temperature, epsilon=a.epsilon)
        forks = []
        pair_rng = np.random.default_rng(a.seed + step + 2000000)
        if post and a.forks:
            exploration.update(forks=forks, forks_per_game=a.forks, fork_rng=pair_rng)
        data, margins, capped = play(net, ema, a.games, a.sims, rng, **exploration)
        black = sum(int(row[0][4, 0, 0]) for row in data)
        targets = np.stack([row[1] for row in data])
        full_ratio = (float(np.mean([row[5] > 0 for row in data]))
                      if len(data[0]) >= 6 else 1.0)
        mixed = with_replay(data, history, a.replay_rounds, rng, ratio=a.replay_ratio)
        pairs = []
        if forks:
            rollout_rng = np.random.default_rng(a.seed + step + 3000000)
            pairs = compare(forks, ema, a.rollouts, rollout_rng)
        p, v, h, loss, mae, rank, own, kl = optimize(
            net, opt, mixed, a, rng, scorer, pairs, pair_rng,
            owner_head=owner_head, freeze_bn=post, entropy_weight=step_entropy,
            ref_net=ref_net, kl_weight=getattr(a, "kl_weight", 0.0),
        )
        if a.replay_rounds > 1:
            packed = (packed + [pack_round(data)])[-a.replay_rounds:]
        else:
            packed = []
        extra = dict(score_head=scorer.state_dict(), ownership_head=owner_head.state_dict(), replay=packed)
        black_wins = int((margins[::2] > 0).sum() + (margins[1::2] < 0).sum())
        stats = (f" black_wins={black_wins}/{a.games} lr={lr:.6f} guide={step_guide:.2f} full={full_ratio:.1%}"
                 f" replay={len(mixed)-len(data)} pool_rounds={len(history)}"
                 f" score_loss={loss:.4f} score_mae={mae:.2f} own={own:.4f}")
        if post:
            ema_step(ema, net, a.decay)
            extra["ema"] = ema.state_dict()
            stats += (f" vs_ema={(margins > 0).mean():.1%}"
                      f" forks={len(forks)} continuations={2*len(forks)*a.rollouts}"
                      f" pairs={len(pairs)} rank={rank:.4f}")
            if a.kl_weight > 0.0:
                stats += f" kl={kl:.4f}"
        save(target, net, stage=a.stage, step=step, schedule=schedule,
             optimizer=opt.state_dict(), device=str(device), **extra)
        log(f"step={step}/{a.rounds} samples={len(data)} black={black} white={len(data)-black}"
            f" win_labels={np.mean([row[2] > 0 for row in data]):.1%} policy={p:.3f} value={v:.3f}"
            f" entropy={h:.3f} visited={(targets > 0).sum(1).mean():.2f}"
            f" single={(targets.max(1) == 1).mean():.1%}{stats} capped={capped}"
            f" seconds={time.monotonic()-begin:.2f}")


if __name__ == "__main__":
    args = arguments()
    set_board_size(args.board_size)
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit("CUDA 不可用，请确认 GPU 设备已挂载或显式选择 --device cpu")
        torch.set_float32_matmul_precision("high")
        print(torch.cuda.get_device_name(), flush=True)
    if args.stage == "eval":
        evaluate(load_net(args.model, device), load_net(args.against, device), args)
    else:
        torch.manual_seed(args.seed)
        train(args, device)
