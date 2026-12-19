"""19x19 neural MCTS with C++ bitboard rules, linear node pool, tree reuse, and early stopping."""
import ctypes as C
from pathlib import Path
import numpy as np
import torch
from torch import nn

P, LIMIT, PLANES = 361, 722, 11
lib = C.CDLL(str(Path(__file__).with_name("rules19.so").resolve()))


class Board(C.Structure):
    _fields_ = [(k, C.c_int) for k in ("ply", "ko", "last", "passes")] + [
        ("cells", C.c_int8 * P)]

    @classmethod
    def start(cls):
        return cls(0, -1, P, 0)

    @property
    def over(self):
        return self.passes >= 2 or self.ply >= LIMIT

    @property
    def turn(self):
        return 1 if self.ply % 2 == 0 else -1

    def score(self):
        return lib.margin(self)

    def ownership(self):
        owner = np.empty((19, 19), dtype=np.int8)
        lib.area_score(self, owner.ctypes.data)
        return owner

    def features(self):
        x = np.empty((PLANES, 19, 19), dtype=np.int8)
        lib.features(self, x.ctypes.data)
        return x

    def is_legal(self, a):
        return bool(lib.is_legal_move(self, int(a)))

    def legal_mask(self):
        out = np.empty(P, dtype=np.int8)
        lib.legal_mask(self, out.ctypes.data)
        return out

    def ladder_dead_mask(self):
        out = np.empty(P, dtype=np.int8)
        lib.ladder_dead_mask(self, out.ctypes.data)
        return out

    def child(self, a, checked=True):
        if not 0 <= a <= P or self.over or (checked and a != P and not lib.is_legal_move(self, int(a))):
            raise ValueError("非法落子")
        b = Board.from_buffer_copy(self)
        lib.advance(b, int(a))
        return b


def replay_board(moves):
    """Validate and replay a move sequence in one incremental C++ call."""
    count = len(moves)
    arr = (C.c_int * count)(*moves) if count else None
    b = Board.start()
    legal = np.empty(P, dtype=np.int8)
    ok = lib.replay_moves(arr, count, C.byref(b), legal.ctypes.data)
    if not ok:
        raise ValueError("非法落子")
    return b, legal


lib.features.argtypes = [C.POINTER(Board), C.c_void_p]
lib.advance.argtypes = [C.POINTER(Board), C.c_int]
lib.is_legal_move.argtypes = [C.POINTER(Board), C.c_int]
lib.legal_mask.argtypes = [C.POINTER(Board), C.c_void_p]
lib.ladder_dead_mask.argtypes = [C.POINTER(Board), C.c_void_p]
lib.features.restype = lib.advance.restype = lib.legal_mask.restype = lib.ladder_dead_mask.restype = None
lib.is_legal_move.restype = C.c_int
lib.margin.argtypes = [C.POINTER(Board)]
lib.margin.restype = C.c_double
lib.area_score.argtypes = [C.POINTER(Board), C.c_void_p]
lib.area_score.restype = C.c_double
lib.replay_moves.argtypes = [C.POINTER(C.c_int), C.c_int, C.POINTER(Board), C.c_void_p]
lib.replay_moves.restype = C.c_int

lib.mcts_tree_create.argtypes = [C.c_int]
lib.mcts_tree_create.restype = C.c_void_p
lib.mcts_tree_destroy.argtypes = [C.c_void_p]
lib.mcts_tree_destroy.restype = None
lib.mcts_tree_sync.argtypes = [C.c_void_p, C.POINTER(Board)]
lib.mcts_tree_sync.restype = None
lib.mcts_tree_advance.argtypes = [C.c_void_p, C.c_int]
lib.mcts_tree_advance.restype = C.c_int
lib.mcts_tree_root_visits.argtypes = [C.c_void_p]
lib.mcts_tree_root_visits.restype = C.c_int
lib.mcts_tree_pool_size.argtypes = [C.c_void_p]
lib.mcts_tree_pool_size.restype = C.c_int

lib.mcts_prepare_batch.argtypes = [
    C.POINTER(C.c_void_p), C.POINTER(Board), C.c_int, C.c_void_p, C.c_float, C.c_uint64
]
lib.mcts_prepare_batch.restype = None

lib.mcts_select_batch.argtypes = [
    C.POINTER(C.c_void_p), C.c_int, C.c_void_p, C.c_int, C.c_int,
    C.c_void_p, C.c_void_p, C.c_void_p
]
lib.mcts_select_batch.restype = C.c_int

lib.mcts_expand_batch.argtypes = [
    C.POINTER(C.c_void_p), C.c_void_p, C.c_void_p, C.c_void_p, C.c_int,
    C.c_float, C.c_void_p, C.c_float, C.c_void_p, C.c_int, C.c_int, C.c_void_p, C.c_void_p
]
lib.mcts_expand_batch.restype = None

lib.mcts_read_roots.argtypes = [
    C.POINTER(C.c_void_p), C.c_int, C.c_void_p, C.c_void_p, C.c_void_p
]
lib.mcts_read_roots.restype = None


class MCTSTree:
    """Handle to a C++ MCTS tree with linear node pool and subtree reuse."""
    __slots__ = ("_handle",)

    def __init__(self, max_nodes=200000):
        self._handle = lib.mcts_tree_create(int(max_nodes))

    def sync(self, board):
        lib.mcts_tree_sync(self._handle, C.byref(board))

    def advance(self, action):
        return bool(lib.mcts_tree_advance(self._handle, int(action)))

    @property
    def root_visits(self):
        return int(lib.mcts_tree_root_visits(self._handle))

    @property
    def pool_size(self):
        return int(lib.mcts_tree_pool_size(self._handle))

    def close(self):
        h = getattr(self, "_handle", None)
        if h:
            self._handle = None
            lib.mcts_tree_destroy(h)

    def __del__(self):
        self.close()


_SCRATCH_TREES = []


def _acquire_scratch_trees(n):
    while len(_SCRATCH_TREES) < n:
        _SCRATCH_TREES.append(MCTSTree())
    return _SCRATCH_TREES[:n]


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                                  nn.ReLU(), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class Net(nn.Module):
    def __init__(self, channels=64, blocks=4, global_pool=True):
        super().__init__()
        c = channels
        self.config = (channels, blocks)
        self.use_global_pool = bool(global_pool)
        self.trunk = nn.Sequential(nn.Conv2d(PLANES, c, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(c), nn.ReLU(), *[Residual(c) for _ in range(blocks)])
        if self.use_global_pool:
            # KataGo-style global context injection: mid-trunk (after block 0) and before policy head.
            self.global_fc = nn.Linear(2 * c, c)
            self.policy_global = nn.Linear(2 * c, c)
        self.policy = nn.Conv2d(c, 1, 1)
        self.skip = nn.Linear(c, 1)
        self.value = nn.Sequential(nn.Linear(c, 32), nn.ReLU(), nn.Linear(32, 1), nn.Tanh())

    def forward(self, x, return_features=False):
        if self.use_global_pool:
            h = self.trunk[2](self.trunk[1](self.trunk[0](x)))
            h = self.trunk[3](h)
            g0 = torch.cat((h.mean((2, 3)), h.amax((2, 3))), 1)
            h = torch.relu(h + self.global_fc(g0)[:, :, None, None])
            for block in self.trunk[4:]:
                h = block(h)
            pooled = h.mean((2, 3))
            g1 = torch.cat((pooled, h.amax((2, 3))), 1)
            h_pol = torch.relu(h + self.policy_global(g1)[:, :, None, None])
        else:
            h = self.trunk(x)
            pooled = h.mean((2, 3))
            h_pol = h
        logits = torch.cat((self.policy(h_pol).flatten(1), self.skip(pooled)), 1)
        value = self.value(pooled).flatten()
        if return_features:
            return logits, value, h
        return logits, value


def load_net(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    has_gp = "global_fc.weight" in ck["net"]
    model = Net(*ck["config"], global_pool=has_gp)
    model.load_state_dict(ck["net"])
    model.checkpoint_step = ck.get("step")
    return model.to(device, memory_format=torch.channels_last).eval()


def _opening_tables():
    """Symmetric log-prior split into edge penalties and open-area corner/side bonuses."""
    edge = np.minimum(np.arange(19), np.arange(18, -1, -1))
    near = np.minimum.outer(edge, edge)
    far = np.maximum.outer(edge, edge)
    edge_pen = np.select([near == 0, near == 1], [-6., -3.], default=0.).astype(np.float32).ravel()
    open_bonus = np.select(
        [near <= 1, ((near == 3) & (far == 3)) | ((near == 2) & (far == 3)),
         ((near == 2) & (far == 2)) | ((near <= 3) & (far == 4)), near <= 3],
        [0., 3.5, 2.5, 1.2], default=0.,
    ).astype(np.float32).ravel()
    return edge_pen, open_bonus


OPENING_PLIES = 32
ANTI_ATTACH_PLIES = 20
OPENING_EDGE_PENALTY, OPENING_OPEN_BONUS = _opening_tables()
OPENING_BIAS = (OPENING_EDGE_PENALTY + OPENING_OPEN_BONUS).astype(np.float32)


def _dynamic_opening_bias(ply, f):
    """Match C++ mcts19.cpp: reward genuinely empty corners/sides and discourage early attachments."""
    delta = np.zeros(P, dtype=np.float32)
    if ply < OPENING_PLIES:
        occ = ((f[0] != 0) | (f[1] != 0)).reshape(19, 19)
        pad = np.pad(occ, 2, mode="constant", constant_values=False)
        near_stone = np.zeros((19, 19), dtype=bool)
        for dy in range(5):
            for dx in range(5):
                near_stone |= pad[dy:dy + 19, dx:dx + 19]
        is_open = ~near_stone.ravel()
        bias = OPENING_EDGE_PENALTY + np.where(is_open, OPENING_OPEN_BONUS, 0.0)
        delta += (1.0 - ply / OPENING_PLIES) * bias
    if ply < ANTI_ATTACH_PLIES:
        enemy = (f[1] != 0).reshape(19, 19)
        adj = np.zeros((19, 19), dtype=bool)
        adj[1:, :] |= enemy[:-1, :]
        adj[:-1, :] |= enemy[1:, :]
        adj[:, 1:] |= enemy[:, :-1]
        adj[:, :-1] |= enemy[:, 1:]
        penalize = adj.ravel() & (f[7] == 0) & (f[8] == 0)
        delta -= np.where(penalize, 2.5 * (1.0 - ply / ANTI_ATTACH_PLIES), 0.0)
    return delta


class Node:
    """Reference Python node kept for direct unit testing."""
    def __init__(self, board):
        self.board = board
        self.children = {}
        self.prior = None
        self.raw_prior = None
        self.explored_prior = 0.0

    def expand(self, x, logits, guide, noise, rng, value, temperature=1.):
        self.fpu = value
        b = self.board
        f = x.reshape(PLANES, P)
        mask = (f[6] & ~f[9]).astype(bool)
        # Restrict premature passes during search only. Human pass is always legal.
        can_pass = b.passes or not mask.any() or b.ply >= 400
        allowed = np.append(mask, bool(can_pass))
        if b.passes and b.score()*b.turn > 0:
            allowed[:P] = False
        # Same dynamic opening prior for both colors and all opponents. Never force a move.
        if b.ply < OPENING_PLIES:
            logits[:P] += _dynamic_opening_bias(b.ply, f)
        dead_ladder = b.ladder_dead_mask()
        if dead_ladder.any():
            logits[:P] -= 3.5 * dead_ladder
        if guide:
            mid = 0.0 if b.ply < 16 else ((b.ply - 16) / 16.0 if b.ply < 32 else 1.0)
            logits[:P] += guide*(3.5*f[7]+1.8*f[8]+.65*mid*f[10])
        logits = logits.astype(np.float32, copy=True)
        logits[~allowed] = -np.inf
        raw = np.exp(logits - logits.max())
        raw /= raw.sum()
        self.raw_prior = raw
        if noise:
            if temperature != 1.:
                p = np.where(raw > 0, np.power(raw, 1.0 / temperature), 0.0)
                p /= p.sum()
            else:
                p = raw.copy()
            n_allowed = int(allowed.sum())
            alpha = min(0.3, 10.83 / max(1, n_allowed))
            p *= .75
            p[allowed] += .25*rng.dirichlet(np.full(n_allowed, alpha))
        else:
            p = raw
        self.prior = p
        self.n = np.zeros(P+1, np.float32)
        self.w = np.zeros_like(self.n)
        self.total = 0
        self.sum_value = 0.0
        self.explored_prior = 0.0

    def select(self, is_root=False):
        # Q is from the perspective of the player selecting this edge.
        # Apply KataGo-style FPU reduction scaled by sqrt(explored_prior).
        base_v = self.sum_value/self.total if self.total else self.fpu
        fpu_red = 0.10 if is_root else 0.25
        explored = min(1.0, max(0.0, self.explored_prior))
        untried = base_v - fpu_red * (explored ** 0.5)
        q = np.where(self.n > 0, self.w/np.maximum(1, self.n), untried)
        u = q + 1.5*(1+self.total)**.5*self.prior/(1+self.n)
        u[self.prior == 0] = -np.inf
        a = int(u.argmax())
        if a not in self.children:
            self.children[a] = Node(self.board.child(a, checked=False))
        return a, self.children[a]


@torch.inference_mode()
def search(boards, net, sims, rng, noise=False, guide=0., temperature=1.,
           trees=None, early_stop=False, dynamic_budget=False):
    count = len(boards)
    if not boards or any(b.over for b in boards):
        raise ValueError("搜索需要未终局棋盘和正模拟次数")
    if isinstance(sims, (int, np.integer)):
        if int(sims) < 1:
            raise ValueError("搜索需要未终局棋盘和正模拟次数")
        target_sims = np.full(count, int(sims), dtype=np.int32)
    else:
        target_sims = np.asarray(sims, dtype=np.int32)
        if target_sims.shape != (count,) or (target_sims < 1).any():
            raise ValueError("搜索需要未终局棋盘和正模拟次数")
    if isinstance(noise, (bool, int, np.bool_, np.integer)):
        noise_arr = np.full(count, int(bool(noise)), dtype=np.int32)
    else:
        noise_arr = np.asarray([int(bool(v)) for v in noise], dtype=np.int32)
        if noise_arr.shape != (count,):
            raise ValueError("noise 数量必须与 boards 一致")
    net.eval()
    device = next(net.parameters()).device

    if trees is None:
        use_trees = _acquire_scratch_trees(count)
        # Force fresh roots when caller does not supply persistent trees.
        empty_sentinel = Board(-1, -1, P, 0)
        for t in use_trees:
            t.sync(empty_sentinel)
    else:
        if len(trees) != count:
            raise ValueError("trees 数量必须与 boards 一致")
        use_trees = trees

    handle_arr = (C.c_void_p * count)(*(t._handle for t in use_trees))
    board_arr = (Board * count)(*boards)
    seed = int(rng.integers(0, (1 << 63) - 1)) if rng is not None else 0

    lib.mcts_prepare_batch(
        handle_arr, board_arr, count, noise_arr.ctypes.data, float(temperature), seed
    )

    feat_buf = np.empty((count, PLANES, 19, 19), dtype=np.int8)
    done_sims = np.zeros(count, dtype=np.int32)
    finished = np.zeros(count, dtype=np.uint8)
    es_flag = int(bool(early_stop))
    db_flag = int(bool(dynamic_budget))
    guide_f = float(guide)
    temp_f = float(temperature)
    use_cuda_amp = device.type == "cuda"

    while not finished.all():
        n_pending = lib.mcts_select_batch(
            handle_arr, count, target_sims.ctypes.data, es_flag, db_flag,
            done_sims.ctypes.data, finished.ctypes.data, feat_buf.ctypes.data
        )
        if n_pending == 0:
            if finished.all():
                break
            continue
        batch = torch.from_numpy(feat_buf[:n_pending]).to(
            device, dtype=torch.float32, memory_format=torch.channels_last
        )
        with torch.autocast("cuda", enabled=use_cuda_amp):
            logits, values = net(batch)
        logits_np = np.ascontiguousarray(logits.float().cpu().numpy(), dtype=np.float32)
        values_np = np.ascontiguousarray(values.float().cpu().numpy(), dtype=np.float32)
        lib.mcts_expand_batch(
            handle_arr, feat_buf.ctypes.data, logits_np.ctypes.data, values_np.ctypes.data,
            n_pending, guide_f, noise_arr.ctypes.data, temp_f, target_sims.ctypes.data,
            es_flag, db_flag, done_sims.ctypes.data, finished.ctypes.data
        )

    out_w = np.empty((count, P + 1), dtype=np.float32)
    out_n = np.empty((count, P + 1), dtype=np.float32)
    out_p = np.empty((count, P + 1), dtype=np.float32)
    lib.mcts_read_roots(handle_arr, count, out_w.ctypes.data, out_n.ctypes.data, out_p.ctypes.data)

    results = []
    for i in range(count):
        n = out_n[i]
        total = float(n.sum())
        pi = n / total if total > 0.0 else out_p[i].copy()
        results.append((pi, out_w[i], n, out_p[i]))
    return results


def backup(path, value):
    for node, a in reversed(path):
        value = -value
        if node.n[a] == 0:
            node.explored_prior += float(node.raw_prior[a])
        node.w[a] += value
        node.n[a] += 1
        node.total += 1
        node.sum_value += value


def best_action(visits, prior):
    # Prior breaks ties without changing the actual policy training targets.
    return int(np.where(visits == visits.max(), prior, -1.).argmax())
