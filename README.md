# AlphaDog · 19 路围棋

AlphaDog 使用 C++ 处理棋规，使用 PyTorch 训练策略与价值网络，使用蒙特卡洛树搜索（MCTS）选择动作。新训练任务默认使用 **64 通道、4 个残差块**，对局按模型文件自动加载网络结构。训练只有两个阶段，主对局从空棋盘开始，训练默认采用 Playout Cap Randomization（完整 **48 次** / 快速 **10 次** 模拟），评估与对局默认 **32 次**，可用 `--sims 64` 增加模拟数。

[快速开始](#快速开始) · [两阶段训练](#两阶段训练) · [续训和扩容](#续训和扩容) · [对局和导出](#对局和导出) · [代码地图](#代码地图)

## 快速开始

仓库内含 [发布模型](models/best.pt)。对局和离线导出默认使用它，无需重新训练。权重文件只含网络、结构和轮次等推理信息，不包含优化器与回放池。

在 Linux 下准备 Python 3、GNU Make 和支持 C++17 的 g++，在项目根目录运行以下命令。

```bash
python3 -m pip install torch numpy
make test
make serve
```

浏览器访问 [本地棋盘](http://127.0.0.1:8765/)。默认你执黑，选白棋后点“开始新局”让 AI 先下。每手 32 次模拟，可在页面调整。

运行 `make offline` 可生成单文件棋盘 `alphadog-best.html`，打开后无需网络或 Python。Winograd 卷积在浏览器工作线程中运行，浮点舍入可能使接近的候选点调换次序。离线交互测试需要 Node.js 18+。

## 发布模型

默认模型为 **16 通道、1 个残差块，阶段二第 30 轮**。8 个检查点从空盘两两交换棋色，每手 MCTS 模拟 32 次，白贴 7.5 目，共 56 盘。按胜局数排名，同分看平均净胜目。

发布模型取得 **13 胜 1 负**，执黑 6 胜、执白 7 胜，平均净胜 79.4 目。64 通道、4 个残差块的阶段二第 16 轮模型为 10 胜 4 负。每个模型只下了 14 盘，这组结果仅用于本次选模。新训练默认采用大网络，复现实验时请区分训练配置和发布权重。

![发布模型自对弈残局](demo/endgame.png)

## 两阶段训练

以下命令用于从头训练。训练产物与发布模型分开保存，已有检查点会触发覆盖保护。

```bash
python3 -B learn19.py stage1
python3 -B learn19.py stage2
```

| 默认设置 | 阶段一 | 阶段二 |
|---|---|---|
| 输入 | 随机初始化或扩容后的基础网络 | `stage1/base.pt` |
| 对手 | 同一网络 | 当前网络与冻结的 EMA 副本交替执黑 |
| 轮数 × 每轮盘数 | 6 × 8 | 20 × 8 |
| 每手 MCTS 模拟（PCR） | 完整 48 / 快速 10（35% 完整） | 完整 48 / 快速 10（35% 完整） |
| 战术软先验 `guide` | 1.0 → 0.5 线性退火 | 0.5 → 0.0 退火至零 |
| 回放池窗口 / 比例 | 最近 4 轮 / 1.0× | 最近 16 轮 / 1.5× |
| 每轮 AdamW 更新 | 48 | 48 |
| 微批大小 | 32 | 32 |
| 主网络学习率（余弦退火） | 0.0005 → 0.0002 | 0.0002 → 0.00003 |
| 训练目标 | 策略、胜负、目差、361 点归属地 | 策略、胜负、目差、361 点归属地、轻熵正则（可选成对排序） |
| 输出 | `stage1/base.pt` | `stage2/latest.pt` |

默认自动选择 CUDA 或 CPU。指定 `--device cuda` 时若显卡不可用会直接报错。棋规、树遍历和落子始终在 CPU 上。可用 `--threads 8` 调整 PyTorch 的 CPU 线程数。上表是便于本机运行的短训练配置，增加网络容量后通常还需更多独立棋局。

### 阶段一 · 生成基础策略

1. `rules19.cpp` 根据当前局面提取 11 个输入平面。网络包含输入卷积、4 个双卷积残差块、策略头与价值头，输出 361 个交叉点和停一手的分数，以及当前行棋方视角的价值。
2. `az19.search` 按 PUCT（带 KataGo 风格 FPU reduction 与自适应 Dirichlet 噪声）在树上选择动作，结合 Playout Cap Randomization（默认 35% 完整 48 次模拟计入策略训练，65% 快速 10 次模拟推进棋局）合批推理。
3. `training.selfplay.play` 保存双方每一手的特征、搜索访问比例、终局净目差与 361 点归属地标签。
4. `training.optimization.optimize` 结合短期回放池完整遍历样本，联合优化策略交叉熵、色彩均衡胜负均方误差、目差 SmoothL1 与 361 点归属地均方误差，保存基础模型与辅助头。

### 阶段二 · EMA 自对抗与退火精调

首次进入阶段二，加载阶段一的网络与辅助头权重，重新初始化 AdamW 动量，主网络学习率按余弦从 `0.0002` 退火至 `0.00003`，战术先验 `guide` 在退火周期前 75% 内线性降至 `0.0`（与无偏置推理完全对齐）。主网络副本作为初始 EMA，辅助头（均值+最大池化目差头与 361 点归属地头）学习率为 `0.003`。

| 顺序 | 函数 | 工作 |
|---|---|---|
| 1 | `selfplay.play` | 冻结当轮对手。主网络与 EMA 各执一半黑棋；双方全部局面提供胜负/目差/归属地监督，仅主网络完整模拟（及 EMA 胜局完整模拟）提供策略监督；中盘探索过滤明显低 Q 失误。 |
| 2 | `preference.sample_forks` / `compare` | 可选（默认 `--forks 0` 关闭以把算力集中于主自对弈）；开启后抽取完整模拟的候选局面做配对续局排序。 |
| 3 | `replay.with_replay` | 保留全部新局面，从此前最多 15 轮中均衡抽取最多 `1.5×` 新局面数的旧样本。 |
| 4 | `optimization.optimize` | 冻结批归一化运行统计量，分组累积梯度并同步旋转/镜像棋盘、策略标签与 361 点归属地图。 |
| 5 | `optimization.ema_step`、`learn19.save` | EMA 更新为 0.9 × 旧 EMA + 0.1 × 当前网络，原子替换最新检查点并保存最近 16 轮压缩样本。 |

### 损失函数与可选成对续局

默认关闭分支续局（`--forks 0`），如需启用可传 `--forks 4 --rollouts 3`。同一局面的 A、B 各走 `rollouts` 次，由冻结 EMA 负责后续落子，采用温度 0.65 的共享噪声 Gumbel-Max 采样，要求均值差至少 2 目且超过半数对局支持均值更高一方，平滑分摊到全部更新步。

```text
偏好损失 = min(平均目差之差的绝对值 / 10, 1) × softplus(较差动作分数 − 较好动作分数)
总损失   = 完整模拟加权策略交叉熵 + 色彩均衡胜负均方误差
         + 0.2 × SmoothL1(目差预测, 净目差 / 100)
         + 1.5 × MSE(归属地预测, 终局归属图)
         − 退火熵权重 × 合法非眼位策略熵 + 0.08 × 偏好损失（开启 forks 时）
```

黑胜、白胜样本按数量比的平方根调整价值项权重，少数类最多为多数类的两倍，同一盘双方权重相同。目差头与归属地头只用于训练，实际对局与离线导出只使用策略和价值网络，完全兼容原有权重格式与浏览器推理。

## 续训和扩容

### 从已有的 16 通道模型开始

将已有的 16 通道阶段一权重放到 `stage1/seed.pt` 后，可以用 `--expand-from` 保留其推理输出。以下命令把大网络放入新目录，不覆盖旧权重。

```bash
python3 -B learn19.py stage1 --expand-from stage1/seed.pt \
  --channels 64 --blocks 4 --out runs/new/stage1 --threads 8
python3 -B learn19.py stage2 --base runs/new/stage1/base.pt \
  --out runs/new/stage2 --sims 48 --threads 8
```

扩容时复制旧通道，先将新通道到原通道的连接清零，新增残差块以恒等映射开始。参数形状已改变，扩容时重新建立 AdamW；从阶段一切换至阶段二时也会重新建立 AdamW，以匹配新的学习率退火与自对抗分布，同时继承目差头与归属地头权重。阶段二的网络尺寸由 `--base` 决定，直接指定小模型不会自动扩容。

### 接着已有阶段二训练

```bash
# 将默认目录中的训练从第 20 轮延长到第 32 轮
python3 -B learn19.py stage2 --resume --rounds 32 --device cuda

# 从大网络阶段一终点开一个新的高预算任务
python3 -B learn19.py stage2 --base stage1/base.pt --out runs/sims64 \
  --device cuda --games 16 --rounds 30 --sims 64 --fast-sims 12
```

`--rounds` 是目标总轮数；退火周期由 `--anneal-rounds` 固定控制，延长 `--rounds` 续训时与单次连续训练完全逐位一致。恢复时会检查阶段、训练配置和起点文件的 SHA-256。设备、线程数和目标总轮数可改。改模拟次数、每轮盘数或续局次数请使用新目录。每轮记录写入输出目录的 `train.log`，包含 `own`（归属地损失）、`full`（完整模拟占比）、`lr`、`guide` 等指标。

## 对局和导出

```bash
# 训练完成后，让本地训练终点与发布模型交换棋色
make evaluate
python3 -B learn19.py eval --model stage2/latest.pt --against stage1/base.pt --sims 32

# 也可自己指定要下棋或导出的模型
make serve MODEL=stage2/latest.pt
python3 -B export19.py --model stage2/latest.pt --out new.html
```

每组从空棋盘开始，双方交换棋色各下一盘。相同配置会重复棋谱，两盘不足以说明稳定棋力。

```bash
python3 -m pip install Pillow
python3 -B record19.py              # 需要 Noto CJK 字体
make record                        # 另需带 libx264 的 ffmpeg
```

自对弈的 SGF、残局 PNG 和可选的 MP4 保存在 `demo/`。现有 [棋谱](demo/selfplay.sgf) 和 [残局](demo/endgame.png) 是示例，重新生成会覆盖同名文件。

## 代码地图

| 路径 | 职责 |
|---|---|
| `rules19.cpp`、`az19.py` | 棋规、特征、网络、搜索和回传 |
| `learn19.py`、`training/expand.py` | 训练入口、检查点恢复、网络扩容 |
| `training/selfplay.py`、`training/preference.py` | 自对抗、换色评估、分支采样和成对排序 |
| `training/replay.py`、`training/optimization.py` | 回放与压缩、数据增强、损失、优化器和 EMA |
| `server.py`、`web19.py`、`index.html` | 本地服务、对局接口和模板 |
| `export19.py`、`offline/` | 单文件离线棋盘和浏览器推理 |
| `record19.py` | 从实际自对弈导出棋谱、局面图和视频 |
| `checks19.py`、`training/test_preference.py`、`test_app.py` | 棋规、训练、排序、网页和恢复测试 |

棋规采用简单劫、禁止自杀、白贴 7.5 目和面积计分。连续两次停手或达到 722 手结束。未实现全局同形再现判定与死子协商。除 `models/best.pt` 外的检查点、日志、内嵌权重的离线页面和视频不跟踪到 Git，`make clean` 保留模型与训练数据。
