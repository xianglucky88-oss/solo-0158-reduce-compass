# Reduce Compass

训练运行时以每个 rank 的同版梯度和样本数为输入，执行分片环形或顺序加倍的集合规约；模拟并行链路延迟与流量，在全部 rank 完成后发布同一加权结果。

## Linux 快速开始

需要 Python 3.11.2。实现只使用标准库。在仓库根目录运行全部样例，或传入一个工作流名称。

```sh
python3 --version
python3 -m compileall -q reducecompass example.py
python3 -B example.py
python3 -B example.py weighted
```

应用可以从 `reducecompass` 导入公开 API。`example.py` 展示输入对象的构建与输出解释，结果以 JSON 打印。

## 可运行工作流

| 标识 | 场景 | 可观察结果 |
| --- | --- | --- |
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
| `sparsemax` | 跨端类别分数的 Sparsemax 轮次 | 分片分数补全后发布等权损失与按样本/类别路由的梯度；换序换端与集中训练一致；单条消息宽度不随类别数增长 |

执行和链路计时均为单进程模拟。数据来自人工构造的 rank 输入，支持环形、递归加倍与树形规约。链路时间以模拟配置为准。

`sparsemax` 工作流对应 `reducecompass.sparsemax`：调用方指定本轮有效样本与标签，以及各工作端拥有的全局类别分片；各端原始分数留在本端，跨端消息只携带每样本固定数量的标量摘要（阈值探针、计数/求和、平方质量与标签项）。协调端通过二分与支撑集精化得到全局 Sparsemax 阈值后，各端用本地分数计算属于自己类别的概率与梯度，结果按原样本 id 和全局类别 id 交回。`python3 -B example.py sparsemax`（别名 `sparsemax_sharded`、`sharded_sparsemax`、`sparsemax_round`）运行完整断言。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
