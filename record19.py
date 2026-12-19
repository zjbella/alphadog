"""Play one empty-board game, then export SGF, a late position and optional MP4."""
import argparse
from functools import lru_cache
from pathlib import Path
import subprocess

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from az19 import Board, P, best_action, load_net, search


def selfplay(model, sims, device):
    net = load_net(model, device)
    rng = np.random.default_rng(0)
    board = Board.start()
    boards, moves = [board], []
    while not board.over:
        _, _, visits, prior = search([board], net, sims, rng)[0]
        action = best_action(visits, prior)
        board = board.child(action)
        moves.append(action)
        boards.append(board)
    return boards, moves


def sgf(moves, margin, sims):
    winner = 'B' if margin > 0 else 'W'
    name = f'AlphaDog MCTS {sims}'
    header = f'(;GM[1]FF[4]CA[UTF-8]SZ[19]KM[7.5]PB[{name}]PW[{name}]RE[{winner}+{abs(margin)}]'
    entries = []
    for i, a in enumerate(moves):
        loc = '' if a == P else chr(97 + a % 19) + chr(97 + a // 19)
        entries.append(f";{'BW'[i % 2]}[{loc}]")
    return header + ''.join(entries) + ')\n'


# Rendering is separate from play. Only actual game states appear in the recording.
SIZE = 1440, 900
STEP, ORIGIN = 42, 72
CREAM, MUTED, GOLD = '#fff7e0', '#b3c5bb', '#e2b373'


def xy(a):
    return ORIGIN + STEP * (a % 19), ORIGIN + STEP * (a // 19)


@lru_cache(None)
def font(px, face='Regular'):
    directory = Path('/usr/share/fonts/opentype/noto')
    family = 'Serif' if face == 'Title' else 'Sans'
    weight = 'Bold' if face == 'Title' else face
    return ImageFont.truetype(str(directory / f'Noto{family}CJK-{weight}.ttc'), px, index=2)


def text(draw, x, y, value, size, color=CREAM, face='Regular', anchor='lm'):
    draw.text((x, y), str(value), fill=color, font=font(size, face), anchor=anchor)


def background(sims, step):
    frame = Image.new('RGB', SIZE, '#102e2b')
    rng = np.random.default_rng(9)
    y, x = np.mgrid[:860, :860]
    grain = (rng.normal(0, 1.6, (860, 860)) + 2*np.sin(x/4 + y/160)
             + 3*np.sin(x/16 + np.sin(y/120)) + 4*np.sin(x/65) - y/65)
    wood = np.clip(np.array([239, 192, 125])+grain[..., None], 0, 255).astype('uint8')
    mask = Image.new('L', (860, 860))
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, 859, 859), 15, 255)
    frame.paste(Image.fromarray(wood), (20, 20), mask)
    draw = ImageDraw.Draw(frame)
    for i in range(19):
        n = ORIGIN + STEP*i
        draw.line((n, 72, n, 828), '#80562f', width=2 if i in (0, 18) else 1)
        draw.line((72, n, 828, n), '#80562f', width=2 if i in (0, 18) else 1)
        for edge in [43, 856]:
            text(draw, n, edge, 'ABCDEFGHJKLMNOPQRST'[i], 16, '#644222', anchor='mm')
            text(draw, edge, n, 19-i, 16, '#644222', anchor='mm')
    for a in (60, 66, 72, 174, 180, 186, 288, 294, 300):
        x, y = xy(a)
        draw.ellipse((x-4, y-4, x+4, y+4), fill='#53351b')
    text(draw, 938, 87, 'ALPHADOG     /     19 × 19', 23, GOLD, 'Bold')
    text(draw, 934, 167, '围棋自对弈', 58, face='Title')
    text(draw, 938, 240, f'第 {step} 轮模型   ·   每手 {sims} 次模拟', 23, MUTED)
    for y in (296, 585):
        draw.line((938, y, 1378, y), '#44605a', width=2)
    text(draw, 938, 642, '黑棋先行', 25)
    text(draw, 1378, 642, '白贴 7.5 目', 25, anchor='rm')
    text(draw, 938, 796, '按盘面面积计分，红圈标记上一手', 21, MUTED)
    return frame


@lru_cache(None)
def stone(color):
    # Supersample a small shaded disc and its shadow.
    y, x = np.mgrid[-24:24:.25, -24:24:.25]
    r = np.hypot(x, y)
    light = np.exp(-((x+7)**2+(y+9)**2)/108)
    shade = np.minimum(r/20, 1)**3
    gray = (38 + 49*light - 29*shade if color == 1 else 244 + 15*light - 56*shade) - .4*y
    shadow = 85*np.clip(1-(np.hypot(x-1, y-2)-19)/3, 0, 1)
    rgba = np.zeros((*x.shape, 4))
    rgba[:, :, :3] = np.where(r < 20, gray, 12)[..., None] + [1, 1, 0]
    rgba[:, :, 3] = np.where(r < 20, 255, shadow)
    return Image.fromarray(np.clip(rgba, 0, 255).astype('uint8')).resize((48, 48), Image.Resampling.LANCZOS)


def render(base, board, total):
    frame = base.copy()
    for a, c in enumerate(board.cells):
        if c:
            x, y = xy(a)
            img = stone(c)
            frame.paste(img, (x-24, y-24), img)
    draw = ImageDraw.Draw(frame)
    if board.last < P:
        x, y = xy(board.last)
        draw.ellipse((x-8, y-8, x+8, y+8), outline='#ee4932', width=4)
    text(draw, 937, 370, f'第 {board.ply} 手' if board.ply else '开局', 43, face='Bold')
    if board.over:
        margin = board.score()
        result = ('黑' if margin > 0 else '白') + f'胜 {abs(margin)} 目'
        text(draw, 938, 480, result, 42, GOLD, 'Title')
    elif board.ply:
        a = board.last
        loc = '停一手' if a == P else 'ABCDEFGHJKLMNOPQRST'[a % 19] + str(19-a//19)
        name = '黑棋' if board.turn == -1 else '白棋'
        img = stone(-board.turn)
        frame.paste(img, (938, 458), img)
        text(draw, 1006, 480, f'{name}   {loc}', 32, GOLD)
    else:
        text(draw, 938, 480, '空盘起手', 32, GOLD)
    draw.rounded_rectangle((938, 730, 1378, 738), 4, '#3d5b54')
    if board.ply:
        draw.rounded_rectangle((938, 730, 938+440*board.ply//total, 738), 4, GOLD)
    return frame


def movie(path, base, boards):
    args = ['ffmpeg', '-loglevel', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'rgb24',
            '-s', '1440x900', '-framerate', '8', '-i', '-', '-vf', 'fps=24',
            '-c:v', 'libx264', '-threads', '4', '-crf', '17', '-preset', 'veryfast',
            '-pix_fmt', 'yuv420p', '-movflags', '+faststart', str(path)]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as proc:
        for b in boards:
            data = render(base, b, len(boards)-1).tobytes()
            repeats = 8 if not b.ply else 32 if b.over else 1
            for _ in range(repeats):
                proc.stdin.write(data)
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError('ffmpeg failed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, default=Path('stage2/latest.pt'))
    parser.add_argument('--sims', type=int, default=16)
    parser.add_argument('--out', type=Path, default=Path('demo'))
    parser.add_argument('--video', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(exist_ok=True, parents=True)
    boards, moves = selfplay(args.model, args.sims, 'cpu')
    margin = boards[-1].score()
    (args.out/'selfplay.sgf').write_text(sgf(moves, margin, args.sims), encoding='utf-8')
    model_step = torch.load(args.model, map_location='cpu', weights_only=True)['step']
    base = background(args.sims, model_step)
    late = next(b for b in reversed(boards[:max(2, len(boards)-32)]) if b.last < P)
    render(base, late, len(moves)).save(args.out/'endgame.png')
    print(f'moves={len(moves)} black_margin={margin} snapshot={late.ply}', flush=True)
    if args.video:
        movie(args.out/'selfplay.mp4', base, boards)
