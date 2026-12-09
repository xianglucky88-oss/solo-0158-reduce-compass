# Reduce Compass

训练运行时以每个 rank 的同版梯度和样本数为输入，执行分片环形或顺序加倍的集合规约；模拟并行链路延迟与流量，在全部 rank 完成后发布同一加权结果。

此外，包内新增**分段录音 CTC 训练轮次**（`reducecompass.ctc` / `reducecompass.ctc_round`）：一句话录音的有效帧被切成连续片段分散到多个工作端，各端只持有本片段的原始分数；轮次通过宽度只依赖转写长度的 CTC 前向/反向边界波算出整句等权 CTC 负对数似然，并按 `(录音标识, 原帧位置)` 把原始 logits 梯度交回所属端。片段边界、归属或到达次序变化后结果与整段录音训练一致；通信量不随帧数增长；无法拼出有效整句输入的轮次拒绝发布。详见 [CTC_SPEC.md](CTC_SPEC.md)。

## Linux 快速开始

需要 Python 3.11.2。实现只使用标准库。在仓库根目录运行全部样例，或传入一个工作流名称。

```sh
python3 --version
python3 -m compileall -q reducecompass example.py
python3 -B example.py
python3 -B example.py weighted
python3 -B example.py ctc_segmented
python3 -B -m unittest discover -s tests -v
```

应用可以从 `reducecompass` 导入公开 API。`example.py` 展示输入对象的构建与输出解释，结果以 JSON 打印。

## 可运行工作流

| 标识 | 场景 | 可观察结果 |
| --- | --- | --- |
| `ctc_segmented`（别名 `ctc`/`segmented_ctc`/`ctc_round`/`distributed_ctc`） | 分段录音 CTC 整句损失与逐帧梯度 | 三种边界/归属/乱序布局均与整段 CTC 零误差；T=10 与 T=100 通信字节相同；缺尾轮次拒绝发布 |
| `weighted` | 样本加权梯度 | 全部 rank 获得相同的样本加权结果 |
| `uneven_chunks` | 不等分片 | 余数分片覆盖全部字段并保持元素次序 |
| `doubling` | 顺序加倍 | 按成对阶段合并并产生完整结果 |
| `non_power_tree` | 树形集合归约 | 非二次幂规模可归约并广播 |
| `disconnected` | 不可达拓扑 | 断路输入返回可定位的计划拒绝 |
| `routed_trace` | 链路路由跟踪 | 报告消息路由、链路字节和阶段时间 |
| `load_plan` | 工作负载计划比较 | 同一工作量对照多个算法所得成本 |
| `round_publication` | 轮次提交与发布 | 只有完整的轮次才发布一致结果 |
| `conflicting_retry` | 消息重试 | 相同重试幂等且冲突重试被拒绝 |
| `rounding_agreement` | 浮点一致性保护 | 误差超容差的归约结果不会发布 |

执行和链路计时均为单进程模拟。数据来自人工构造的 rank 输入，支持环形、递归加倍与树形规约。链路时间以模拟配置为准。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
