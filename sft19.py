"""Supervised Fine-Tuning (SFT) from human/pro 19x19 SGF games -> stage1-compatible checkpoint."""
import argparse
import io
import math
import multiprocessing as mp
import tarfile
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from az19 import Board, Net, P, PLANES, set_board_size


# ---------------------------------------------------------------------------
# Fast, spec-accurate main-line SGF parser
# ---------------------------------------------------------------------------

def parse_sgf(text):
    """Parse main line of a 19x19 SGF game.

    Returns dict(moves=[(color, action), ...], winner=int(-1/0/1),
                 value_ok=bool, komi=float) or None if invalid/filtered.
    """
    n = len(text)
    i = 0
    # Find opening '('
    while i < n and text[i] != "(":
        i += 1
    if i >= n:
        return None

    size = 19
    handicap = 0
    has_setup = False
    komi = 7.5
    winner = 0
    timeout_or_forfeit = False
    moves = []

    depth = 0
    in_first_branch = True
    i += 1
    depth = 1

    while i < n:
        ch = text[i]
        if ch == "(":
            depth += 1
            if depth > 1:
                # Follow only the first variation branch if any, ignore siblings.
                if not in_first_branch:
                    # Skip entire sibling subtree.
                    sub = 1
                    i += 1
                    while i < n and sub > 0:
                        c2 = text[i]
                        if c2 == "[":
                            i += 1
                            while i < n:
                                if text[i] == "\\":
                                    i += 2
                                    continue
                                if text[i] == "]":
                                    break
                                i += 1
                        elif c2 == "(":
                            sub += 1
                        elif c2 == ")":
                            sub -= 1
                        i += 1
                    depth -= 1
                    continue
            i += 1
            continue
        if ch == ")":
            depth -= 1
            if depth <= 0:
                break
            # After finishing the first child variation, skip all sibling variations.
            in_first_branch = False
            i += 1
            continue
        if ch == ";" or ch.isspace():
            i += 1
            continue
        if ch.isalpha():
            start = i
            while i < n and text[i].isalpha():
                i += 1
            ident = text[start:i]
            # Collect all property values [...]
            vals = []
            while True:
                while i < n and text[i].isspace():
                    i += 1
                if i >= n or text[i] != "[":
                    break
                i += 1
                buf = []
                while i < n:
                    c2 = text[i]
                    if c2 == "\\":
                        if i + 1 < n:
                            buf.append(text[i + 1])
                            i += 2
                            continue
                    if c2 == "]":
                        i += 1
                        break
                    buf.append(c2)
                    i += 1
                vals.append("".join(buf))
            if not vals:
                continue
            v0 = vals[0].strip()
            if ident == "SZ":
                try:
                    size = int(v0.split(":")[0])
                except ValueError:
                    return None
                if size != 19:
                    return None
            elif ident == "HA":
                try:
                    handicap = int(v0)
                except ValueError:
                    handicap = 1
                if handicap > 0:
                    return None
            elif ident in ("AB", "AW"):
                has_setup = True
                return None
            elif ident == "KM":
                try:
                    komi = float(v0)
                except ValueError:
                    komi = 7.5
            elif ident == "RE":
                u = v0.upper()
                if u.startswith("B+"):
                    winner = 1
                elif u.startswith("W+"):
                    winner = -1
                if "+T" in u or "+F" in u or "TIME" in u or "FORFEIT" in u:
                    timeout_or_forfeit = True
            elif ident in ("B", "W"):
                color = 1 if ident == "B" else -1
                if v0 == "" or v0 == "tt":
                    action = P
                elif len(v0) == 2:
                    col = ord(v0[0]) - ord("a")
                    row = ord(v0[1]) - ord("a")
                    if 0 <= row < 19 and 0 <= col < 19:
                        action = row * 19 + col
                    else:
                        return None
                else:
                    return None
                moves.append((color, action))
        else:
            i += 1

    if size != 19 or handicap > 0 or has_setup or len(moves) < 20:
        return None
    # Require standard Black-first alternating play (strict match with Board.start()).
    expected = 1
    for color, _ in moves:
        if color != expected:
            return None
        expected = -expected

    value_ok = (
        winner != 0
        and not timeout_or_forfeit
        and len(moves) >= 30
        and 5.5 <= komi <= 8.5
    )
    return dict(moves=moves, winner=winner, value_ok=value_ok, komi=komi)


# ---------------------------------------------------------------------------
# Fast C++ feature extraction with multiprocessing & bit-packing
# ---------------------------------------------------------------------------

def _init_worker():
    set_board_size(19)


def _extract_chunk(sgf_texts):
    """Replay a chunk of raw SGF strings -> packed features, actions, z, vmask, game_ids."""
    xs, acts, zs, vmasks, gids = [], [], [], [], []
    ok_games = 0
    for text in sgf_texts:
        parsed = parse_sgf(text)
        if parsed is None:
            continue
        moves = parsed["moves"]
        winner = parsed["winner"]
        value_ok = 1 if parsed["value_ok"] else 0

        b = Board.start()
        game_x = []
        game_a = []
        game_z = []
        valid_game = True
        for color, a in moves:
            if b.over or b.turn != color:
                valid_game = False
                break
            # Check legality quickly via child() (C++ fast path)
            try:
                nxt = b.child(a, checked=True)
            except ValueError:
                valid_game = False
                break
            feats = b.features()  # (11, 19, 19) int8 of 0/1
            packed = np.packbits(feats.astype(np.uint8, copy=False), axis=-1)  # (11, 19, 3)
            game_x.append(packed)
            game_a.append(a)
            game_z.append(float(winner * b.turn) if value_ok else 0.0)
            b = nxt
        if not valid_game or len(game_a) < 20:
            continue
        xs.extend(game_x)
        acts.extend(game_a)
        zs.extend(game_z)
        vmasks.extend([value_ok] * len(game_a))
        gids.extend([ok_games] * len(game_a))
        ok_games += 1
    if not xs:
        return (
            np.empty((0, PLANES, 19, 3), dtype=np.uint8),
            np.empty((0,), dtype=np.int16),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.uint8),
            np.empty((0,), dtype=np.int32),
            0,
        )
    return (
        np.stack(xs, axis=0),
        np.asarray(acts, dtype=np.int16),
        np.asarray(zs, dtype=np.float32),
        np.asarray(vmasks, dtype=np.uint8),
        np.asarray(gids, dtype=np.int32),
        ok_games,
    )


def iter_sgf_texts(sources, max_games=0):
    """Yield raw SGF text strings from directories, .sgf files, .tar.*, or .zip archives."""
    count = 0
    for src in sources:
        p = Path(src)
        if p.is_dir():
            for f in sorted(p.rglob("*.sgf")):
                yield f.read_text(encoding="utf-8", errors="ignore")
                count += 1
                if max_games and count >= max_games:
                    return
        elif p.suffix.lower() == ".sgf":
            yield p.read_text(encoding="utf-8", errors="ignore")
            count += 1
            if max_games and count >= max_games:
                return
        elif p.suffix.lower() == ".zip":
            with zipfile.ZipFile(p, "r") as zf:
                for name in sorted(zf.namelist()):
                    if name.lower().endswith(".sgf"):
                        yield zf.read(name).decode("utf-8", errors="ignore")
                        count += 1
                        if max_games and count >= max_games:
                            return
        elif ".tar" in p.name.lower() or p.suffix.lower() in (".tgz", ".tbz2", ".zst"):
            # Support .tar.zst via zstandard if installed, else standard tarfile
            if p.name.lower().endswith(".zst"):
                import zstandard as zstd
                with p.open("rb") as raw:
                    dctx = zstd.ZstdDecompressor()
                    with dctx.stream_reader(raw) as reader:
                        with tarfile.open(fileobj=reader, mode="r|*") as tf:
                            for m in tf:
                                if m.isfile() and m.name.lower().endswith(".sgf"):
                                    f = tf.extractfile(m)
                                    if f is not None:
                                        yield f.read().decode("utf-8", errors="ignore")
                                        count += 1
                                        if max_games and count >= max_games:
                                            return
            else:
                with tarfile.open(p, "r:*") as tf:
                    for m in tf:
                        if m.isfile() and m.name.lower().endswith(".sgf"):
                            f = tf.extractfile(m)
                            if f is not None:
                                yield f.read().decode("utf-8", errors="ignore")
                                count += 1
                                if max_games and count >= max_games:
                                    return
        else:
            raise ValueError(f"不支持的数据源格式: {p}")


def build_dataset(sources, max_games=0, workers=8, cache_path=None):
    """Load or build packed SFT dataset arrays."""
    if cache_path is not None and cache_path.exists():
        t0 = time.monotonic()
        d = np.load(cache_path)
        print(
            f"[SFT] Loaded cache {cache_path}: {len(d['actions']):,} positions "
            f"from {int(d['num_games']):,} games ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        return d["x"], d["actions"], d["z"], d["vmask"], d["game_ids"], int(d["num_games"])

    t0 = time.monotonic()
    texts = list(iter_sgf_texts(sources, max_games=max_games))
    if not texts:
        raise RuntimeError("未找到任何 SGF 文件")
    print(f"[SFT] Read {len(texts):,} raw SGF files in {time.monotonic()-t0:.1f}s, extracting features...", flush=True)

    t1 = time.monotonic()
    chunk_size = max(16, min(256, len(texts) // max(1, workers * 4)))
    chunks = [texts[i:i + chunk_size] for i in range(0, len(texts), chunk_size)]
    if workers <= 1 or len(chunks) == 1:
        _init_worker()
        results = [_extract_chunk(c) for c in chunks]
    else:
        with mp.Pool(processes=workers, initializer=_init_worker) as pool:
            results = pool.map(_extract_chunk, chunks)

    xs, acts, zs, vmasks, gids = [], [], [], [], []
    game_offset = 0
    for x, a, z, vm, gid, ng in results:
        if len(a) == 0:
            continue
        xs.append(x)
        acts.append(a)
        zs.append(z)
        vmasks.append(vm)
        gids.append(gid + game_offset)
        game_offset += ng

    if not xs:
        raise RuntimeError("所有 SGF 均被过滤，未能提取任何有效训练局面")

    x_all = np.concatenate(xs, axis=0)
    a_all = np.concatenate(acts, axis=0)
    z_all = np.concatenate(zs, axis=0)
    vm_all = np.concatenate(vmasks, axis=0)
    gid_all = np.concatenate(gids, axis=0)

    print(
        f"[SFT] Extracted {len(a_all):,} positions from {game_offset:,}/{len(texts):,} valid games "
        f"(value-labeled={float(vm_all.mean()):.1%}) in {time.monotonic()-t1:.1f}s "
        f"({x_all.nbytes / 1e6:.1f} MB packed)",
        flush=True,
    )
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_path, x=x_all, actions=a_all, z=z_all, vmask=vm_all,
            game_ids=gid_all, num_games=np.int64(game_offset),
        )
        print(f"[SFT] Saved packed cache to {cache_path}", flush=True)
    return x_all, a_all, z_all, vm_all, gid_all, game_offset


# ---------------------------------------------------------------------------
# 8-fold D4 symmetry augmentation & GPU training loop
# ---------------------------------------------------------------------------

def _build_symmetry_tables():
    """Precompute 8 action-remapping tables for D4 dihedral symmetries (0..361)."""
    tables = []
    base = np.arange(P, dtype=np.int64).reshape(19, 19)
    for k in range(4):
        for flip in (False, True):
            grid = np.rot90(base, k)
            if flip:
                grid = np.flip(grid, axis=-1)
            # grid[new_r, new_c] = old_idx -> invert to old_idx -> new_idx
            inv = np.empty(P + 1, dtype=np.int64)
            inv[grid.ravel()] = np.arange(P, dtype=np.int64)
            inv[P] = P
            tables.append((k, flip, inv))
    return tables


SYM_TABLES = _build_symmetry_tables()


def unpack_batch(x_packed, indices, device, sym_idx=None):
    """Unpack (B, 11, 19, 3) uint8 -> (B, 11, 19, 19) float32 tensor with optional D4 symmetry."""
    x_np = np.unpackbits(x_packed[indices], axis=-1, count=19)
    x_t = torch.as_tensor(x_np, dtype=torch.float32, device=device)
    if sym_idx is not None:
        k, flip, _ = SYM_TABLES[sym_idx]
        if k:
            x_t = torch.rot90(x_t, k, (-2, -1))
        if flip:
            x_t = torch.flip(x_t, (-1,))
    return x_t.contiguous(memory_format=torch.channels_last)


@torch.inference_mode()
def evaluate_split(net, x_all, a_all, z_all, vm_all, val_idx, batch_size, device):
    net.eval()
    total_p = 0.0
    total_top1 = 0
    total_top5 = 0
    total_n = 0
    total_v = 0.0
    total_vacc = 0
    total_vn = 0
    for start in range(0, len(val_idx), batch_size):
        ids = val_idx[start:start + batch_size]
        bx = unpack_batch(x_all, ids, device)
        ba = torch.as_tensor(a_all[ids], dtype=torch.long, device=device)
        bz = torch.as_tensor(z_all[ids], dtype=torch.float32, device=device)
        bvm = torch.as_tensor(vm_all[ids], dtype=torch.bool, device=device)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits, values = net(bx)
        logits_f = logits.float()
        values_f = values.float()
        bs = len(ids)
        total_p += float(F.cross_entropy(logits_f, ba, reduction="sum").item())
        top5 = logits_f.topk(5, dim=-1).indices
        total_top1 += int((top5[:, 0] == ba).sum().item())
        total_top5 += int((top5 == ba.unsqueeze(1)).any(dim=1).sum().item())
        total_n += bs
        if bvm.any():
            vn = int(bvm.sum().item())
            total_v += float(F.mse_loss(values_f[bvm], bz[bvm], reduction="sum").item())
            total_vacc += int(((values_f[bvm] * bz[bvm]) > 0).sum().item())
            total_vn += vn
    return (
        total_p / max(1, total_n),
        total_top1 / max(1, total_n),
        total_top5 / max(1, total_n),
        total_v / max(1, total_vn),
        total_vacc / max(1, total_vn),
    )


def save_stage1_checkpoint(path, net, step, extra=None):
    """Save in exact learn19.py stage1/base.pt format for direct stage2 --base handoff."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(
        config=net.config,
        net={k: v.detach().cpu() for k, v in net.state_dict().items()},
        stage="stage1",
        step=int(step),
    )
    if extra:
        payload.update(extra)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def train_sft(args):
    set_board_size(19)
    device = torch.device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(torch.cuda.get_device_name(0), flush=True)
    else:
        torch.set_num_threads(args.threads)

    x_all, a_all, z_all, vm_all, gid_all, num_games = build_dataset(
        args.data, max_games=args.max_games, workers=args.workers, cache_path=args.cache,
    )

    rng = np.random.default_rng(args.seed)
    # Game-level train/val split so positions from the same game never leak across splits.
    perm_games = rng.permutation(num_games)
    n_val_games = max(1, int(round(num_games * args.val_ratio))) if num_games >= 10 else 0
    val_game_set = np.zeros(num_games, dtype=bool)
    if n_val_games > 0:
        val_game_set[perm_games[:n_val_games]] = True
    is_val = val_game_set[gid_all]
    train_idx = np.flatnonzero(~is_val)
    val_idx = np.flatnonzero(is_val)
    print(
        f"[SFT] Split: train={len(train_idx):,} pos ({num_games - n_val_games:,} games), "
        f"val={len(val_idx):,} pos ({n_val_games:,} games)",
        flush=True,
    )

    net = Net(args.channels, args.blocks, global_pool=True).to(
        device, memory_format=torch.channels_last
    )
    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=True)
        weights = ck.get("ema", ck["net"])
        net.load_state_dict(weights)
        print(f"[SFT] Initialized weights from {args.init_from}", flush=True)

    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, (len(train_idx) + args.batch - 1) // args.batch)
    total_steps = args.epochs * steps_per_epoch
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    sym_inv_tensors = [torch.as_tensor(inv, dtype=torch.long, device=device) for _, _, inv in SYM_TABLES]

    best_val_p = float("inf")
    global_step = 0
    args.out.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, args.epochs + 1):
        t0 = time.monotonic()
        net.train()
        order = rng.permutation(train_idx)
        sum_p = 0.0
        sum_v = 0.0
        n_batches = 0

        for start in range(0, len(order), args.batch):
            ids = order[start:start + args.batch]
            progress = global_step / max(1, total_steps - 1)
            lr = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * progress))
            opt.param_groups[0]["lr"] = lr

            sym_idx = int(rng.integers(8))
            bx = unpack_batch(x_all, ids, device, sym_idx=sym_idx)
            ba = sym_inv_tensors[sym_idx][torch.as_tensor(a_all[ids], dtype=torch.long, device=device)]
            bz = torch.as_tensor(z_all[ids], dtype=torch.float32, device=device)
            bvm = torch.as_tensor(vm_all[ids], dtype=torch.bool, device=device)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", enabled=device.type == "cuda"):
                logits, values = net(bx)
                p_loss = F.cross_entropy(logits, ba, label_smoothing=args.label_smoothing)
                if bvm.any() and args.value_weight > 0.0:
                    v_loss = F.mse_loss(values[bvm], bz[bvm])
                else:
                    v_loss = logits.new_zeros(())
                loss = p_loss + args.value_weight * v_loss

            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()

            sum_p += float(p_loss.item())
            sum_v += float(v_loss.item())
            n_batches += 1
            global_step += 1

        train_p = sum_p / max(1, n_batches)
        train_v = sum_v / max(1, n_batches)

        if len(val_idx) > 0:
            val_p, val_top1, val_top5, val_v, val_vacc = evaluate_split(
                net, x_all, a_all, z_all, vm_all, val_idx, args.batch * 2, device
            )
            dt = time.monotonic() - t0
            print(
                f"epoch={epoch}/{args.epochs} train_p={train_p:.3f} train_v={train_v:.3f} "
                f"val_p={val_p:.3f} val_top1={val_top1:.1%} val_top5={val_top5:.1%} "
                f"val_v={val_v:.3f} val_vacc={val_vacc:.1%} lr={lr:.6f} seconds={dt:.1f}",
                flush=True,
            )
            meta = dict(
                sft_val_p=val_p, sft_val_top1=val_top1, sft_val_top5=val_top5,
                sft_val_v=val_v, sft_val_vacc=val_vacc, sft_games=num_games,
            )
            save_stage1_checkpoint(args.out / "last.pt", net, epoch, meta)
            if val_p < best_val_p:
                best_val_p = val_p
                save_stage1_checkpoint(args.out / "base.pt", net, epoch, meta)
        else:
            dt = time.monotonic() - t0
            print(
                f"epoch={epoch}/{args.epochs} train_p={train_p:.3f} train_v={train_v:.3f} "
                f"lr={lr:.6f} seconds={dt:.1f}",
                flush=True,
            )
            save_stage1_checkpoint(args.out / "base.pt", net, epoch, dict(sft_games=num_games))

    print(f"[SFT] Done! Stage1-compatible checkpoint saved to {args.out / 'base.pt'}", flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", nargs="+", required=True,
                   help="SGF 文件、目录、.tar.bz2/.tar.gz/.tar.zst 或 .zip 路径（可多个）")
    p.add_argument("--cache", type=Path, default=None,
                   help="可选：将打包后的局面缓存为 .npz 以便二次复用")
    p.add_argument("--out", type=Path, default=Path("sft"))
    p.add_argument("--init-from", type=Path, default=None,
                   help="可选：从已有权重热启动 SFT（默认从头训练）")
    p.add_argument("--device", choices=["cpu", "cuda"],
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--workers", type=int, default=8,
                   help="SGF 特征提取的 CPU 进程数")
    p.add_argument("--max-games", type=int, default=0,
                   help="最多读取的原始 SGF 盘数（0 表示全部）")
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.02)
    p.add_argument("--value-weight", type=float, default=0.5)
    p.add_argument("--val-ratio", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


if __name__ == "__main__":
    train_sft(parse_args())
