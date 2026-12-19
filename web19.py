from threading import Lock
import numpy as np
import torch
from az19 import Board, P, LIMIT, load_net, search, best_action


class NeuralGame:
    def __init__(self, path):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(2)
        if path.is_dir():
            path = path / ("latest.pt" if (path / "latest.pt").exists() else "base.pt")
        self.name = path.stem
        self.model = load_net(path, device)
        self.lock = Lock()

    def __call__(self, data):
        moves = data["moves"]
        sims = data.get("sims", 0)
        if (not isinstance(moves, list) or len(moves) > LIMIT or any(type(i) != int for i in moves)
                or type(sims) != int or sims not in (0, 6, 16, 32, 64, 128)):
            raise ValueError("输入无效")
        b = Board.start()
        for a in moves:
            b = b.child(a)
        visits = rate = 0
        if sims and not b.over:
            with self.lock:
                _, w, n, prior = search([b], self.model, sims, np.random.default_rng())[0]
            a = best_action(n, prior)
            b = b.child(a)
            moves = moves+[a]
            visits, rate = int(n[a]), float((w[a]/n[a]+1)/2)
        legal = "0"*P if b.over else "".join(map(str, b.features()[6].flat))
        return dict(board="".join(".BW"[c] for c in b.cells), legal=legal, over=b.over,
                    score=b.score(), moves=moves, visits=visits, rate=rate, model=self.name,
                    step=self.model.checkpoint_step)
