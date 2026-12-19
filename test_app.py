"""In-process HTTP tests. Use temporary weights for all tests."""
import io
import json
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
import torch
from pathlib import Path
from types import SimpleNamespace

from export19 import export
from server import Handler, ROOT
from web19 import NeuralGame
from az19 import Net, P
from learn19 import save


class AppTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        save(folder / "base.pt", Net(8, 1))
        cls.server = SimpleNamespace(game=NeuralGame(folder))

    def request(self, data=None):
        if data is None:
            raw = b"GET / HTTP/1.0\r\n\r\n"
        else:
            payload = json.dumps(data).encode()
            raw = (b"POST /play HTTP/1.0\r\nContent-Type: application/json\r\n"
                   + f"Content-Length: {len(payload)}\r\n\r\n".encode()+payload)
        output = bytearray()

        class Request:
            def makefile(self, *args):
                return io.BytesIO(raw)

            def sendall(self, data):
                output.extend(data)

        Handler(Request(), ("127.0.0.1", 0), self.server)
        head, body = output.split(b"\r\n\r\n", 1)
        return int(head.split()[1]), body

    def test_page(self):
        status, body = self.request()
        self.assertEqual(status, 200)
        self.assertIn(b'id="board"', body)
        self.assertIn(b'const size=19', body)
        self.assertIn("白贴 7.5 目", body.decode())

    def test_move(self):
        status, body = self.request(dict(moves=[180], sims=16))
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(len(result["board"]), P)
        self.assertEqual(result["model"], "base")
        self.assertEqual(result["board"][180], "B")
        self.assertEqual(result["board"][result["moves"][1]], "W")
        _, replay = self.request(dict(moves=result["moves"]))
        self.assertEqual(json.loads(replay)["board"], result["board"])

    @unittest.skipUnless(shutil.which("node"), "离线棋盘测试需要 Node.js 18+")
    def test_offline_board(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "latest.pt"
            page = Path(tmp) / "board.html"
            save(source, Net(8, 6), stage="stage2", step=1)
            export(source, page)
            subprocess.run(["node", ROOT / "offline/check.js", page], check=True, timeout=30)

    @unittest.skipUnless(shutil.which("node"), "网络导出测试需要 Node.js 18+")
    def test_export_matches_pytorch(self):
        from az19 import Board
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            net = Net(8, 6).eval()
            for block in net.trunk[3:]:
                if block.context is not None:
                    block.context.weight.normal_(0, .05)
            path = Path(tmp) / "new.pt"
            page = path.with_suffix(".html")
            save(path, net, stage="stage2", step=2)
            export(path, page)
            engine = next(line for line in page.read_text().splitlines()
                          if line.startswith("const engineSource="))
            script = json.loads(engine.split("=", 1)[1]) + """
const [l,v,m,o]=infer(features(move(start(),60)),true)
console.log(JSON.stringify([[...l],v,m,[...o],W.plies]))
"""
            actual = json.loads(subprocess.check_output(
                ["node"], input="const self={};\n" + script, text=True))
            x = torch.tensor(Board.start().child(60).features()[None], dtype=torch.float32)
            logits, v, h = net(x, return_features=True)
            score = net.score(h).item() * 100
            expected = .95*v.item() + .05*np.tanh(score/20)
            np.testing.assert_allclose(actual[0], logits[0].numpy(), atol=1e-5)
            self.assertAlmostEqual(actual[1], expected, places=5)
            self.assertAlmostEqual(actual[2], score, places=3)
            np.testing.assert_allclose(actual[3], net.owner(h).tanh().flatten().numpy(), atol=1e-5)
            self.assertEqual(actual[4], 0)

    @unittest.skipUnless(shutil.which("node"), "离线全盘抽样测试需要 Node.js 18+")
    def test_global_budget_offline(self):
        script = "const self={};\n" + (ROOT / "offline/engine.js").read_text() + """
infer=()=>[new Float32Array(P+1),0]
const W={plies:0}
const b=move(start(),288)
const picks=globalCandidates(b,16)
const root=searchRoot(b,16)
console.log(JSON.stringify([picks,globalCandidates(b,16),root.total,picks.map(a=>root.n[a])]))
"""
        picks, repeat, total, visits = json.loads(subprocess.check_output(["node", "-e", script]))
        self.assertEqual(picks, repeat)
        self.assertEqual(len(set(picks)), 4)
        self.assertNotIn(288, picks)
        self.assertEqual(total, 16)
        self.assertGreaterEqual(min(visits), 1)

    @unittest.skipUnless(shutil.which("node"), "离线特征测试需要 Node.js 18+")
    def test_offline_late_features(self):
        from az19 import Board
        rng = np.random.default_rng(23)
        b, moves = Board.start(), []
        for _ in range(400):
            f = b.features()
            legal = np.flatnonzero(f[6] & ~f[9])
            a = int(rng.choice(legal)) if len(legal) else P
            moves.append(a)
            b = b.child(a)
        script = "const self={};\n" + (ROOT / "offline/engine.js").read_text() + """
const b=JSON.parse(require('fs').readFileSync(0,'utf8')).reduce(move,start())
console.log(JSON.stringify([...features(b)]))
"""
        actual = subprocess.check_output(["node", "-e", script], input=json.dumps(moves), text=True)
        np.testing.assert_array_equal(json.loads(actual), b.features().flatten())

    @unittest.skipUnless(shutil.which("node"), "卷积测试需要 Node.js 18+")
    def test_offline_convolution(self):
        # Compare the Winograd transform, odd-width padding and residual skip with PyTorch.
        rng = np.random.default_rng(42)
        x = rng.normal(size=(3, 19, 19)).astype("float32")
        w = rng.normal(size=(5, 3, 3, 3)).astype("float32")
        bias = rng.normal(size=(5,)).astype("float32")
        skip = rng.normal(size=(5, 19, 19)).astype("float32")
        expected = torch.nn.functional.conv2d(
            torch.from_numpy(x), torch.from_numpy(w), torch.from_numpy(bias), padding=1)
        expected = torch.relu(expected + torch.from_numpy(skip))
        script = (ROOT / "offline/winograd.js").read_text() + """
const P=361
const [x,w,b,skip]=JSON.parse(require('fs').readFileSync(0,'utf8')).map(a=>new Float32Array(a))
console.log(JSON.stringify([...conv(x,[w,b],skip)]))
"""
        payload = json.dumps([a.flatten().tolist() for a in (x, w, bias, skip)])
        actual = subprocess.check_output(["node", "-e", script], input=payload, text=True)
        np.testing.assert_allclose(json.loads(actual), expected.flatten().numpy(), atol=1e-5)

    def test_invalid(self):
        for moves in ([1, 1], [-1], [P+1], [P, P, 40], [True]):
            self.assertEqual(self.request(dict(moves=moves))[0], 400)

    def test_finish(self):
        _, body = self.request(dict(moves=[P], sims=16))
        result = json.loads(body)
        self.assertTrue(result["over"])
        self.assertEqual(result["legal"], "0"*P)
        self.assertEqual(result["score"], -7.5)
