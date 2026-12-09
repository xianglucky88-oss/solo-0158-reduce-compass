# 分段 CTC 训练轮次 · 规格说明（Segmented CTC Round）

本文件描述在 `reducecompass` 集合规约运行时之上新增的**分段录音 CTC 训练**能力。
实现只使用 Python 3.11 标准库，数学核心与分布式协议共用同一套逐帧 DP，因此
片段边界、工作端归属或提交到达次序的任何合法变化，结果都与整段录音一次性训练
逐位一致（随机对拍最大误差为 `0.0`，并通过穷举帧路径神谕与有限差分校验）。

## 需求到实现的映射

| 任务要求 | 实现位置与保证 |
| --- | --- |
| 每条录音给出有效帧总数 | `Recording(id, transcript, frames, classes=None, blank=0)`，`frames` 为有效帧总数；分片必须恰好覆盖 `[0, frames)` |
| 每端最多保管同一录音的一段连续帧 | `Segment(recording, worker, start, end, scores)`；装配校验 `worker_multiple_segments`；`segments_for_recording` 强制每录音每端一段 |
| 全批各录音等权 CTC 负对数似然 | `CtcPublication.loss = (1/B) Σ_r NLL_r`；`recording_losses` 给出每条录音的 NLL |
| 按录音标识与原帧位置取归一化前分数的梯度 | `CtcPublication.gradients[worker][(recording_id, frame)]` 是批损失对**原始 logits** 的梯度（已乘 `1/B`）；`recording_gradients[rid][frame]` 是单条录音 NLL 的未缩放梯度；键中的帧号是原帧位置 |
| 边界/归属/到达次序变化后与整段训练一致 | 边界波协议只按原帧位置链接 DP 行；`tests/test_ctc_segmented.py` 中 40 种布局×随机顺序、300 批压力测试与 `example.py ctc_segmented` 三种布局全部对拍 `ctc_loss_and_grad` |
| 原始分数与逐帧梯度留在所属端 | 分数只存在于 `Segment.scores`；线上消息 `BoundaryMessage` 只携带宽度 `2L+1` 的 DP 边界行或标量似然；梯度按 worker 分束返回（`for_worker`），不进入消息 |
| 转写与参与端固定时通信量不随帧数增长 | 每条录音 `K` 段、转写长度 `L`（状态数 `S=2L+1`）时，载荷浮点数为 `2(K-1)S + K + 1`（含控制消息），与 `T` 无关；`test_traffic_independent_of_frame_count` 用 T=6 与 T=60 断言字节数/浮点数完全相等 |
| 无法形成有效整句输入的轮次不发布 | `CtcRound.publish()` / `run_ctc_batch` 对缺头缺尾、空洞、重叠、未知录音、同端多段、词表不一致、空转写、不可行转写等抛出 `CtcRoundRejected`（携带可定位的 `RoundProblem` 元组）；`CtcRound.latest` 保持不变、revision 不增长、轮次保持打开 |

## 公开 API

从 `reducecompass` 包根导出；也可直接从子模块导入：

```python
from reducecompass import (
    Recording, Segment, CtcRound, CtcPublication, CtcTrace, BoundaryMessage,
    RoundProblem, CtcRoundRejected, CtcInfeasible,
    run_ctc_batch, ctc_loss_and_grad, ctc_nll, ctc_gradients,
    split_frames, segments_for_recording, Wire,
)
# 描述性别名模块：
from reducecompass.distributed_ctc import run_ctc_batch as segmented_ctc
from reducecompass.ctc_distributed import CtcRound
# 仓库根还提供顶层 shim：import ctc, ctc_round
```

### 整段参考实现

```python
result = ctc_loss_and_grad(scores, transcript=(1, 2, 1), blank=0)
result.loss          # 该录音的 CTC 负对数似然（float）
result.gradients[t][c]  # dNLL / d raw scores[t][c]
```

`scores` 是 `T × C` 的原始（softmax/log-softmax 之前）类别分数。核心 DP 使用
blank 插入展开序列 `pi = (blank, y0, blank, y1, ..., yL-1, blank)`，长度
`S = 2L+1`；前向递推在 `s-2` 边仅当 `pi[s] != pi[s-2]` 时接入（相邻不同
目标 token 可在相邻帧直接发出；相同相邻 token 必须经过 blank 帧）。

### 分段批量执行（函数式）

```python
recordings = [Recording("r1", (1, 2, 3), frames=12, classes=5)]
segments = [
    Segment("r1", "w0", 0, 5, scores[0:5]),    # scores 为该端本地原始分数
    Segment("r1", "w1", 5, 12, scores[5:12]),
]
publication = run_ctc_batch(recordings, segments, wire=Wire())
publication.loss                       # 批等权损失
publication.recording_losses["r1"]     # 单条录音 NLL
publication.gradients["w0"][("r1", 3)]  # 批损失对 r1 原帧 3、w0 所持分数的梯度
publication.recording_gradients["r1"][7]  # 未缩放的单录音梯度
publication.trace.messages             # 边界/控制消息记录
publication.communication_bytes        # 按 Wire(header=16, entry=8) 计费
publication.communication_summary()    # 消息数/载荷浮点数/原始分数浮点数等
```

便捷构造：

```python
ranges = split_frames(12, 3)                 # 与 split_chunks 相同的余数前置约定
segments = segments_for_recording(recording, full_scores, ("w0", "w1", "w2"))
```

### 轮次提交与发布（有状态）

```python
round_ = CtcRound(recordings, wire=Wire(), revision=0)
round_.submit(segment)        # 乱序提交；同 (rid,worker,start,end) 相同载荷幂等，冲突立即拒绝
round_.missing                # 尚未完整覆盖的录音 id 元组
try:
    publication = round_.publish()   # 不完整/非法时抛 CtcRoundRejected
except CtcRoundRejected as error:
    error.problems            # (RoundProblem(code, recording, worker, detail), ...)
assert round_.latest is publication and round_.revision == 1
```

失败发布不清除已提交片段、不更新 `latest`、不递增 revision，补齐后可再次发布，
与 `reducecompass.Rounds` 的轮次语义一致。

## 通信协议（每录音）

1. **前向边界波**：首段以 CTC 起始约定计算本地 α 行；每段把本端最后一帧的
   α 行（宽度 `S`）发给下一段属主，下一段以该行作为 `start-1` 帧的边界播种
   递推。末段得到全局对数似然 `ell = logsumexp(A[T-1,S-1], A[T-1,S-2])`，
   并向协调器发送 1 个标量控制消息。
2. **反向边界波**：末段以终端约定初始化 β 行；每段把本端首帧 β 行（宽度
   `S`）发给前一段；前段以该行为 `end` 帧边界反向递推。
3. **梯度阶段**：协调器向每段属主下发标量 `ell`；各端用本地 α/β 与原始
   分数计算 `g[t,c] = softmax(z[t])[c] - q[t,c]`
   （`q` 为 CTC 路径后验），按批大小 `B` 缩放后按
   `(录音标识, 原帧位置)` 归入本端梯度束。

消息规模：每条录音 `2(K-1)` 条宽度 `S` 的边界消息、`K+1` 条宽度 1 的控制
消息，合计 `2(K-1)S + K + 1` 个浮点载荷。`S` 只取决于转写长度，`K` 只
取决于分段数/参与端数；帧数 `T` 增大只让各段本地 DP 变长，不增加任何消息
宽度或条数。

## 验证

```sh
python3 -m compileall -q reducecompass example.py ctc.py ctc_round.py tests
python3 -B example.py ctc_segmented          # 三条布局 + 乱序 + 流量不变 + 拒绝路径
python3 -B example.py                          # 原有十条工作流与新工作流全部运行
python3 -B -m unittest discover -s tests -v    # 23 个测试（含穷举神谕/有限差分）
```

`tests/test_ctc_segmented.py` 内嵌穷举帧路径神谕（小输入枚举全部
`C^T` 条帧序列并按 CTC 折叠映射求和），生产实现的损失与梯度对神谕
`places=9 / 1e-8`；解析梯度另经中心有限差分核对。
