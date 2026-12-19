"""In-process HTTP tests. Use a temporary network so a fresh clone needs no trained weights."""
import io
import json
import shutil
import subprocess
import tempfile
import unittest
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
            save(source, Net(8, 1), stage="stage2", step=1)
            export(source, page)
            subprocess.run(["node", ROOT / "offline/check.js", page], check=True, timeout=30)

    def test_invalid(self):
        for moves in ([1, 1], [-1], [P+1], [P, P, 40], [True]):
            self.assertEqual(self.request(dict(moves=moves))[0], 400)

    def test_finish(self):
        _, body = self.request(dict(moves=[P], sims=16))
        result = json.loads(body)
        self.assertTrue(result["over"])
        self.assertEqual(result["legal"], "0"*P)
        self.assertEqual(result["score"], -7.5)
