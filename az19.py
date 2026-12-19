"""19x19 neural MCTS. Each search batches leaves across independent boards."""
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

    def child(self, a, checked=True):
        if not 0 <= a <= P or self.over or (checked and a != P and not self.features()[6].flat[a]):
            raise ValueError("非法落子")
        b = Board.from_buffer_copy(self)
        lib.advance(b, int(a))
        return b


lib.features.argtypes = [C.POINTER(Board), C.c_void_p]
lib.advance.argtypes = [C.POINTER(Board), C.c_int]
lib.features.restype = lib.advance.restype = None
lib.margin.argtypes = [C.POINTER(Board)]
lib.margin.restype = C.c_double
lib.area_score.argtypes = [C.POINTER(Board), C.c_void_p]
lib.area_score.restype = C.c_double


class Residual(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c),
                                  nn.ReLU(), nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class Net(nn.Module):
    def __init__(self, channels=64, blocks=4):
        super().__init__()
        c = channels
        self.config = (channels, blocks)
        self.trunk = nn.Sequential(nn.Conv2d(PLANES, c, 3, padding=1, bias=False),
                                   nn.BatchNorm2d(c), nn.ReLU(), *[Residual(c) for _ in range(blocks)])
        self.policy = nn.Conv2d(c, 1, 1)
        self.skip = nn.Linear(c, 1)
        self.value = nn.Sequential(nn.Linear(c, 32), nn.ReLU(), nn.Linear(32, 1), nn.Tanh())

    def forward(self, x, return_features=False):
        h = self.trunk(x)
        pooled = h.mean((2, 3))
        logits = torch.cat((self.policy(h).flatten(1), self.skip(pooled)), 1)
        value = self.value(pooled).flatten()
        if return_features:
            return logits, value, h
        return logits, value


def load_net(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    model = Net(*ck["config"])
    model.load_state_dict(ck["net"])
    model.checkpoint_step = ck.get("step")
    return model.to(device, memory_format=torch.channels_last).eval()


def opening_bias():
    """Symmetric log-prior. Distances are zero-based from the closest board edges."""
    edge = np.minimum(np.arange(19), np.arange(18, -1, -1))
    near = np.minimum.outer(edge, edge)
    far = np.maximum.outer(edge, edge)
    bias = np.select([near == 0, near == 1, (near <= 3) & (far <= 3), near <= 3],
                     [-6., -3., 3., 1.], default=0.)
    return bias.astype(np.float32).ravel()


OPENING_PLIES = 32
OPENING_BIAS = opening_bias()


class Node:
    def __init__(self, board):
        self.board = board
        self.children = {}
        self.prior = None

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
        # Same prior for both colors and all opponents. Never force a move.
        if b.ply < OPENING_PLIES:
            logits[:P] += (1 - b.ply / OPENING_PLIES) * OPENING_BIAS
        if guide:
            logits[:P] += guide*(3.5*f[7]+1.6*f[8]+.65*f[10])
        if noise:
            logits /= temperature
        logits[~allowed] = -np.inf
        p = np.exp(logits - logits.max())
        p /= p.sum()
        if noise:
            p *= .75
            p[allowed] += .25*rng.dirichlet(np.full(allowed.sum(), .3))
        self.prior = p
        self.n = np.zeros(P+1, np.float32)
        self.w = np.zeros_like(self.n)
        self.total = 0
        self.sum_value = 0.0

    def select(self):
        # Q is from the perspective of the player selecting this edge.
        # After one simulation, compare untried edges on the same value scale
        # as tried edges, even when V(parent) and -V(child) disagree.
        untried = self.sum_value/self.total if self.total else self.fpu
        q = np.where(self.n > 0, self.w/np.maximum(1, self.n), untried)
        u = q + 2.0*(1+self.total)**.5*self.prior/(1+self.n)
        u[self.prior == 0] = -np.inf
        a = int(u.argmax())
        if a not in self.children:
            self.children[a] = Node(self.board.child(a, checked=False))
        return a, self.children[a]


@torch.inference_mode()
def search(boards, net, sims, rng, noise=False, guide=0., temperature=1.):
    if not boards or sims < 1 or any(b.over for b in boards):
        raise ValueError("搜索需要未终局棋盘和正模拟次数")
    net.eval()
    device = next(net.parameters()).device
    roots = [Node(b) for b in boards]
    for iteration in range(sims+1):
        pending, paths, inputs = [], [], []
        for root in roots:
            leaf, path = root, []
            while leaf.prior is not None:
                a, child = leaf.select()
                path.append((leaf, a))
                leaf = child
            if leaf.board.over:
                backup(path, float(np.sign(leaf.board.score())*leaf.board.turn))
            else:
                pending.append(leaf)
                paths.append(path)
                inputs.append(leaf.board.features())
        if not pending:
            continue
        batch = torch.from_numpy(np.stack(inputs)).to(device, dtype=torch.float32,
                                                       memory_format=torch.channels_last)
        with torch.autocast("cuda", enabled=device.type == "cuda"):
            logits, values = net(batch)
        out = torch.cat((logits, values[:, None]), 1).float().cpu().numpy()
        for leaf, path, x, row in zip(pending, paths, inputs, out):
            leaf.expand(x, row[:-1], guide, noise and iteration == 0, rng, float(row[-1]), temperature)
            backup(path, float(row[-1]))
    return [(root.n/sims, root.w, root.n, root.prior) for root in roots]


def backup(path, value):
    for node, a in reversed(path):
        value = -value
        node.w[a] += value
        node.n[a] += 1
        node.total += 1
        node.sum_value += value

def best_action(visits, prior):
    # Prior breaks ties without changing the actual policy training targets.
    return int(np.where(visits == visits.max(), prior, -1.).argmax())
