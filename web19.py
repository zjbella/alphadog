from threading import Lock
import numpy as np
import torch
from az19 import endgame_action, MCTSTree, P, LIMIT, load_net, replay_board, search, best_action


class NeuralGame:
    def __init__(self, path):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(2)
        if path.is_dir():
            path = path / ("latest.pt" if (path / "latest.pt").exists() else "base.pt")
        self.name = path.stem
        self.model = load_net(path, device)
        self.lock = Lock()
        self.tree = MCTSTree()
        self.last_moves = []

    def __call__(self, data):
        moves = data["moves"]
        sims = data.get("sims", 0)
        if (not isinstance(moves, list) or len(moves) > LIMIT or any(type(i) != int for i in moves)
                or type(sims) != int or sims not in (0, 6, 16, 32, 64, 128)):
            raise ValueError("输入无效")
        b, legal_arr = replay_board(moves)
        visits = rate = 0
        if sims and not b.over:
            with self.lock:
                # Reuse MCTS subtree when continuing the same game line.
                if len(moves) == len(self.last_moves) + 1 and moves[:-1] == self.last_moves:
                    self.tree.advance(moves[-1])
                elif moves != self.last_moves:
                    self.tree.sync(b)
                _, w, n, prior = search(
                    [b], self.model, sims, np.random.default_rng(moves),
                    trees=[self.tree], early_stop=True, global_visits=min(4, sims // 4)
                )[0]
                a = endgame_action(b, self.model, best_action(n, prior), n, prior)
                self.tree.advance(a)
                self.last_moves = moves + [a]
            b = b.child(a, checked=False)
            moves = moves + [a]
            visits = int(n[a])
            rate = float((w[a]/n[a]+1)/2) if n[a] > 0 else 0.5
            if not b.over:
                legal_arr = b.legal_mask()
        legal = "0"*P if b.over else "".join("1" if v else "0" for v in legal_arr)
        return dict(board="".join(".BW"[c] for c in b.cells), legal=legal, over=b.over,
                    score=b.score(), moves=moves, visits=visits, rate=rate, model=self.name,
                    step=self.model.checkpoint_step)
