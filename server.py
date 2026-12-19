"""Local 19x19 Go board and neural search API."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from web19 import NeuralGame

ROOT = Path(__file__).resolve().parent


class Handler(BaseHTTPRequestHandler):
    def reply(self, body, mime="application/json", status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/":
            return self.send_error(404)
        self.reply((ROOT/"board.tmpl").read_bytes(), "text/html")

    def do_POST(self):
        if self.path != "/play" or self.headers.get_content_type() != "application/json":
            return self.send_error(400)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 4096:
                raise ValueError("请求长度无效")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("请求格式无效")
            self.reply(json.dumps(self.server.game(data)).encode())
        except (ValueError, KeyError, TypeError):
            self.reply(b'{"error":true}', status=400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", "--run19", type=Path, default=ROOT / "stage2/latest.pt",
                        help="模型文件或训练目录")
    args = parser.parse_args()
    game = NeuralGame(args.model)
    with ThreadingHTTPServer(("127.0.0.1", 8765), Handler) as server:
        server.game = game
        print("http://127.0.0.1:8765", flush=True)
        server.serve_forever()
