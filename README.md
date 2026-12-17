# 19 路围棋 AI 课程设计

项目用 C++ 实现棋规，用 Python 和 PyTorch 实现神经网络引导的蒙特卡洛树搜索（MCTS）、自对弈训练和网页对局。**训练只有两个阶段**，全程维护一条学习轨迹。评估只读取模型，不参与更新或选模。

```text
阶段一    同一网络执黑、执白 → MCTS 自对弈 → 策略与价值学习 → stage1/base.pt
                                                          │ 网络和 AdamW 状态
阶段二    当前网络与 EMA 换色对弈 ←───────────────────────────┘
              ↓ 逐手记录双方局面
          全部新样本 + 近期回放 → 联合优化策略、价值、目差 → 更新 EMA
              ↑______________________________________________│
                                              每轮覆盖 stage2/latest.pt
```

完整运行包包含阶段一终点和阶段二第 30 轮模型。Git 仓库只跟踪源码、测试和文档。实验结果、误差和限制见 [课程设计报告](REPORT19.md)。

## 1. 快速运行

在 Linux 项目根目录执行。需要 Python 3、NumPy、PyTorch、GNU Make 和支持 C++17 的 g++。本次运行使用 Python 3.13.11、NumPy 2.5.1、PyTorch 2.13.0+cu130，阶段二前 14 轮使用 CPU，后 16 轮使用 CUDA，评估使用 CPU。已装好 PyTorch 的环境可直接编译运行。

```bash
# 缺少 Python 依赖时安装
python3 -m pip install numpy torch

make -B
make test
# 仅从 Git 克隆且没有模型时，先运行以下两个命令
# python3 -B learn19.py stage1
# python3 -B learn19.py stage2 --rounds 30
make serve
```

浏览器打开 [本地棋盘](http://127.0.0.1:8765/)。选择执黑或执白并开始新局，点击交叉点落子。支持悔棋、停一手和每手 6、16、32、128 次搜索模拟。默认使用阶段二当前网络。使用阶段一对局可运行 `python3 -B server.py --run19 stage1`。服务启动时读取模型，切换模型需重启服务。

## 2. 项目结构与阅读顺序

| 路径 | 职责 |
|---|---|
| `rules19.cpp` | 棋块与气、提子、简单劫、合法着点、面积计分、11 个输入平面 |
| `az19.py` | 用 ctypes 调用棋规，定义 Board、残差网络 Net、树节点 Node、批量搜索和价值回传 |
| `learn19.py` | 统一命令入口，解析参数、初始化两个阶段、保存和恢复训练状态 |
| `training/selfplay.py` | 按网络分组并行推理、落子探索、双方标签生成、换色评估 |
| `training/replay.py` | 近期对局的压缩、解压和无放回抽样 |
| `training/optimization.py` | 棋盘对称变换、梯度累积、损失函数、目差头及 EMA 更新 |
| `assess_score.py` | 用独立开局检查终局目差预测误差 |
| `diagnose19.py` | 在相同局面上比较搜索覆盖范围与提子行为 |
| `server.py`、`web19.py`、`index.html` | 本地 HTTP 服务、棋谱回放和推理接口、网页棋盘 |
| `checks19.py`、`test_app.py` | 棋规、搜索、训练状态恢复与 HTTP 接口测试 |
| `Makefile` | 构建、测试、启动网页、评估、清理编译产物 |
| `stage1/base.pt` | 阶段一终点，包含训练完成的网络与优化器 |
| `stage2/latest.pt` | 当前网络、EMA、目差头、两个参数组的 AdamW 状态、回放池、轮数和配置 |
| `stage2/*.log` | 本次训练、换色对局、目差验证和固定局面诊断记录 |

## 3. 训练和续训

### 从运行包的阶段一终点重跑阶段二

```bash
python3 -B learn19.py stage2 --base stage1/base.pt --out runs/repeat/stage2 --rounds 30 --device cpu
```

此命令从阶段二第 1 轮开始，输出到新目录。已有检查点受覆盖保护。要在 RTX 5070 上运行，先在执行训练的同一终端检查设备，再把命令中的 `--device cpu` 换成 `--device cuda`。

```bash
python3 -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")'
```

省略设备参数时自动选择可用的 CUDA 或 CPU。显式指定 CUDA 而设备不可用时程序会退出。棋规与树遍历始终在 CPU 上，CUDA 加速网络批量推理和梯度更新。小网络的实际加速幅度需实测。

### 从随机网络完整训练两个阶段

```bash
python3 -B learn19.py stage1 --out runs/new/stage1
python3 -B learn19.py stage2 --base runs/new/stage1/base.pt --out runs/new/stage2 --rounds 30
python3 -B learn19.py eval --model runs/new/stage2/latest.pt --against runs/new/stage1/base.pt
python3 -B server.py --run19 runs/new/stage2
```

### 从中断处恢复，或延长同一次训练

```bash
# 在随附的第 30 轮之后再训练 4 轮
python3 -B learn19.py stage2 --resume --rounds 34
# 恢复自定义目录下中断的 30 轮任务
python3 -B learn19.py stage2 --base stage1/base.pt --out runs/repeat/stage2 --resume --rounds 30
```

`--rounds` 是目标总轮数。每轮结束先写临时文件，再原子替换检查点。恢复时检查阶段、训练参数和阶段一文件的 SHA-256。可以改变设备、线程数和目标总轮数。需要改变其他超参数时使用新输出目录。随附的阶段一文件来自早期格式，可作为 `--base` 读取，缺少同阶段恢复所需的配置。新命令生成的阶段一文件支持 `stage1 --resume`。不同设备与软件环境可能产生不同棋谱。

## 4. 每轮训练如何工作

下表列出命令行默认值。报告中的阶段二在第 14 轮后使用 `--resume --rounds 30 --device cuda` 继续，训练参数保持不变。

| 默认参数 | 阶段一 | 阶段二 |
|---|---:|---:|
| 训练轮数 × 每轮对局 | 4 × 16 | 14 × 16 |
| 每手 MCTS 模拟 | 8 | 16 |
| 每轮 AdamW 更新 | 100 | 36 |
| 每批最多局面数 | 64 | 64 |
| 主网络学习率 | 0.003 | 0.0001 |
| 战术先验系数 | 1.0 | 0.5 |
| 训练根节点温度 | 1.0 | 1.45 |
| 训练随机种子 | 42 | 42 |

1. **搜索**。输入形状为 11×19×19。16 通道、1 个残差块的网络输出 361 个交叉点与停一手的策略分数，以及当前行棋方视角的价值。PUCT 根据先验、平均价值和访问次数选边，叶节点由网络估值，回传每层翻转符号。多盘棋的叶节点合批推理。
2. **探索**。训练根节点混入 25% Dirichlet 噪声。前 100 手按访问比例采样。阶段二第 101 至 300 手以 12% 概率改走搜索访问过的其他非停手着点，其余情况按最大访问次数落子，同票用先验打破。评估关闭噪声、探索和额外战术加分。
3. **标签**。每盘从第一手到终局都记录双方。策略目标为根访问比例。终局黑方净目差为黑方面积减白方面积再减 7.5。轮到白方时将其取反，得到当前方目差 m，胜负目标为 sign(m)。
4. **阶段切换**。加载阶段一网络、AdamW 一阶矩、二阶矩和步数，将主网络学习率降至 0.0001。复制网络作为首轮冻结对手，初始化目差头并加入独立学习率为 0.003 的参数组，回放池从空开始。阶段一没有这三项新增状态。
5. **样本与更新**。阶段一有放回抽样。阶段二每轮使用所有新局面，再从之前最多 3 轮中均分抽样额度，合计最多为新局面数的三分之一。首轮无历史数据。混合后打乱并均分为 36 组，组内按最多 64 个局面累积梯度，每组更新一次。输入和策略同步旋转或翻转，停手位置保持不变。
6. **联合损失**。阶段二使用策略交叉熵 + 胜负均方误差 + 0.2 × Smooth L1(目差预测, m/100) − 0.06 × 策略熵。熵只统计合法非眼位棋点。阶段二固定 BatchNorm 运行统计量。目差头通过共享特征参与训练，搜索和网页直接使用策略与价值。
7. **延迟对手**。同一轮 16 盘对手固定，当前网络各执黑白 8 盘。轮末更新 EMA 为 0.9 × 旧 EMA + 0.1 × 当前网络，保存最近 4 轮原始样本。没有候选池、胜率晋级或最优模型回滚。

## 5. 评估和日志

```bash
make evaluate
# 也可以单独运行
python3 -B learn19.py eval --device cpu --seed 73
python3 -B learn19.py eval --device cpu --seed 2026
python3 -B assess_score.py
python3 -B diagnose19.py stage2/latest.pt
# 额外检查棋色与贴目，按相同终局重新计分
python3 -B diagnose19.py --color stage2/latest.pt
# 运行包保留第 14 轮模型，仅供直接对照
for seed in 73 2026; do
  python3 -B learn19.py eval --device cpu --against runs/reference/round14.pt --seed "$seed"
done
```

每个种子生成 16 个随机四手开局，同一开局交换黑白，共 32 盘。双方每手均模拟 16 次。评估读取阶段二当前网络和阶段一固定网络，不写入检查点。`make evaluate DEVICE=cuda` 可让换色对局使用 GPU，诊断脚本固定使用 CPU。

- `samples` 等于 `black + white`，只计本轮新局面。`replay` 为额外使用的旧局面数。`pool_rounds` 为保存的历史窗口长度。
- `win_labels` 统计赢家视角样本比例。由于双方都入池，该值通常接近一半。`vs_ema` 是当轮更新前对动态对手的胜率，固定基线胜率见 `eval`。
- `visited` 表示每手搜索访问的不同动作数均值。`single` 是全部模拟集中到一个动作的局面比例。`capped` 统计达到 722 手上限的对局。
- `score_mae` 是优化过程中混合样本的平均绝对误差，单位为目。独立棋局误差看 `score-validation.log`。

## 6. 规则边界与维护

`.gitignore` 排除训练目录、权重、日志、二进制构建产物和本地环境。运行包中的 `stage2/*.log` 是当次实验快照，`make evaluate` 将复测结果输出到终端。

使用简单劫、禁止自杀、白贴 7.5 目和面积计分。连续两次停手或达到 722 手结束。搜索会过滤疑似眼位，并在前 400 手限制主动停手。人类可随时停手。未实现全局同形再现判定或终局死子协商，未提净的死子会影响计分。

`make clean` 只删除共享库、构建临时文件及 Python 字节码缓存，保留模型和日志。跨机器复制后运行 `make -B`，因为共享库默认针对本机 CPU 编译。只需要运行网页时也必须先构建该库。
