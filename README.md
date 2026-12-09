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
| `calibration` | 区间标签等级校准与端折外概率 | 区间标签按可判定门槛计分，单调加权拟合；联邦定宽统计与集中拟合一致，通信不随样本数增长 |

执行和链路计时均为单进程模拟。数据来自人工构造的 rank 输入，支持环形、递归加倍与树形规约。链路时间以模拟配置为准。

## 等级校准工作流

`python3 -B example.py calibration` 演示复核区间标签的完整校准链路：6 个工作端按 3 折分组（每折两端），4 个评分档、5 个等级；区间标签只在可判定的等级门槛上产生 0/1 加权投票，每档每门槛按给定正权重计入与先验的平方偏差，并用加权 PAVA 求跨评分档单调的概率曲线。部署曲线基于全批数据；每条记录的折外概率来自排除所有同折端后的拟合。端间只交换 `2·折数·档数·(等级数-1)` 个定宽充分统计量，47 条与 940 条记录的链路字节数相同。发布前联邦结果与同一折划分下的集中拟合逐概率比对，超容差则拒绝发布。

核心 API 位于 `reducecompass.calibration`（亦有顶层 `calibration` 兼容垫片）：`CalibrationConfig`、`CalibrationRecord`、`LabelInterval`、`CalibrationEnd`、`accumulate_summary`、`fit_curve`、`publish_calibration`、`federated_calibration`、`centralized_calibration`、`compare_calibration_results`、`assign_score_bins`。规格级测试见 `tests/test_calibration.py`（`python3 -B -m unittest discover -s tests`）。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
