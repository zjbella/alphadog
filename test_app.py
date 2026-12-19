"""In-process HTTP tests. Cover both the release model and a temporary network."""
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

    def test_published_model(self):
        game = NeuralGame(ROOT / "models/best.pt")
        result = game({"moves": [], "sims": 6})
        self.assertEqual(result["model"], "best")
        self.assertEqual(len(result["moves"]), 1)
        self.assertGreater(result["visits"], 0)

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
            save(source, Net(8, 1), stage="stage2", step=1)
            export(source, page)
            subprocess.run(["node", ROOT / "offline/check.js", page], check=True, timeout=30)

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
