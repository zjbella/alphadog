"""Bundle one trained policy/value/score network and the board in an offline HTML file."""
import argparse
import base64
import json
from pathlib import Path

import torch
from torch.nn.utils.fusion import fuse_conv_bn_eval

from az19 import (
    ScoreHead, SCORE_WEIGHT, SCORE_SCALE,
    ANTI_ATTACH_PLIES, Net, OPENING_BIAS, OPENING_EDGE_PENALTY, OPENING_OPEN_BONUS, OPENING_PLIES,
)

ROOT = Path(__file__).resolve().parent


def encode(array):
    return base64.b64encode(array.astype("<f4").tobytes()).decode("ascii")


def layer(module):
    return [encode(t.detach().numpy()) for t in (module.weight, module.bias)]


def weights(checkpoint):
    has_gp = "global_fc.weight" in checkpoint["net"]
    model = Net(*checkpoint["config"], global_pool=has_gp).eval()
    model.load_state_dict(checkpoint["net"])

    def conv(seq, i):
        return layer(fuse_conv_bn_eval(seq[i], seq[i + 1]))

    out = {
        "step": checkpoint["step"],
        "plies": OPENING_PLIES,
        "anti_attach_plies": ANTI_ATTACH_PLIES,
        "opening": encode(OPENING_BIAS),
        "opening_edge": encode(OPENING_EDGE_PENALTY),
        "opening_open": encode(OPENING_OPEN_BONUS),
        "stem": conv(model.trunk, 0),
        "blocks": [[conv(block.body, 0), conv(block.body, 3)] for block in model.trunk[3:]],
        "policy": layer(model.policy),
        "skip": layer(model.skip),
        "hidden": layer(model.value[0]),
        "value": layer(model.value[2]),
    }
    if "score_head" in checkpoint:
        scorer = ScoreHead(checkpoint["config"][0])
        scorer.load_state_dict(checkpoint["score_head"])
        out.update(scoreHidden=layer(scorer.net[0]), scoreOut=layer(scorer.net[2]),
                   scoreWeight=SCORE_WEIGHT, scoreScale=SCORE_SCALE)
    if has_gp:
        out["global_fc"] = layer(model.global_fc)
        out["policy_global"] = layer(model.policy_global)
    return out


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
    client = client.replace("/*ENGINE*/", script)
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
    parser.add_argument("--model", type=Path, default=ROOT / "models/best.pt")
    parser.add_argument("--out", type=Path, default=ROOT / "index.html")
    args = parser.parse_args()
    export(args.model, args.out)
