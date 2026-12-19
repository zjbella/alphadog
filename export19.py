"""Bundle one trained policy/value network and the board in an offline HTML file."""
import argparse
import base64
import json
from pathlib import Path

import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval

from az19 import Net, OPENING_BIAS, OPENING_PLIES

ROOT = Path(__file__).resolve().parent


def encode(array):
    return base64.b64encode(array.astype("<f4").tobytes()).decode("ascii")


def layer(module):
    return [encode(t.detach().numpy()) for t in (module.weight, module.bias)]


def weights(checkpoint):
    model = Net(*checkpoint["config"]).eval()
    model.load_state_dict(checkpoint["net"])

    def conv(seq, i):
        return layer(fuse_conv_bn_eval(seq[i], seq[i + 1]))

    return {
        "step": checkpoint["step"],
        "plies": OPENING_PLIES if checkpoint.get("stage") == "stage1" else 0,
        "opening": encode(OPENING_BIAS),
        "stem": conv(model.trunk, 0),
        "blocks": [[conv(block.body, 0), conv(block.body, 3),
                    layer(block.context) if block.context is not None else None]
                   for block in model.trunk[3:]],
        "score": [layer(model.score.net[0]), layer(model.score.net[2])],
        "owner": layer(model.owner),
        "policy": layer(model.policy),
        "skip": layer(model.skip),
        "hidden": layer(model.value[0]),
        "value": layer(model.value[2]),
    }


def export(source, target):
    ck = torch.load(source, map_location="cpu", weights_only=True)
    if not {"config", "net", "step"}.issubset(ck) or target.suffix.lower() != ".html":
        raise ValueError("需要有效的模型与 .html 输出文件")
    payload = json.dumps(weights(ck), separators=(",", ":"))
    script = """const W=JSON.parse('""" + payload + """', (_,x) => typeof x === 'string'
      ? new Float32Array(Uint8Array.from(atob(x), c=>c.charCodeAt(0)).buffer) : x)
"""
    for module in ("winograd.js", "engine.js"):
        script += (ROOT / "offline" / module).read_text(encoding="utf-8") + "\n"
    client = (ROOT / "offline/client.js").read_text(encoding="utf-8")
    client = client.replace("/*ENGINE*/", json.dumps(script, ensure_ascii=False))
    html = (ROOT / "board.tmpl").read_text(encoding="utf-8")
    start = html.index("// BEGIN TRANSPORT")
    end = html.index("// END TRANSPORT", start)
    html = html[:start] + client + html[end:]
    html = html.replace("请检查本地服务并重新开始。", "请用新版浏览器重新打开离线棋盘。")
    html = html.replace("连接失败", "棋盘加载失败")
    target.write_text(html, encoding="utf-8")
    print(f"{target}  第 {ck['step']} 轮  {target.stat().st_size:,} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "stage2/latest.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "alphadog.html")
    args = parser.parse_args()
    export(args.model, args.out)
