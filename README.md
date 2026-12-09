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
| `sparse_fields` | 字段稀疏多任务归约 | 各端只提交部分字段，每字段按有效样本数报告加权平均与样本数；缺席字段与恰为零的均值可区分；链路按实际条目计费 |
| `empty_round` | 整轮无更新发布 | 所有端均无字段贡献时轮次仍发布，全部字段标记为缺席且链路只计帧头 |

执行和链路计时均为单进程模拟。数据来自人工构造的 rank 输入，支持环形、递归加倍与树形规约。链路时间以模拟配置为准。

## 字段稀疏的多任务轮次

`Schema` 仍描述全部字段；rank 可以只提交其中一部分。使用 `field_contribution(schema, rank, revision, examples, tensors)` 构造输入：`tensors` 中每个字段可以是普通数值序列（沿用该 rank 的 `examples`），也可以是 `FieldPart(values, examples)`，为该字段单独指定有效样本数。空映射表示纯转发端。

```python
from reducecompass import Schema, Field, Topology, FieldPart, field_contribution, reduce_fields

schema = Schema((Field('task_a', 2), Field('task_b', 1), Field('task_c', 1)))
items = [
    field_contribution(schema, 0, 0, 2, {'task_a': [1.0, 2.0]}),
    field_contribution(schema, 1, 0, 4, {'task_a': [3.0, 4.0],
                                          'task_b': FieldPart([5.0], 2)}),
    field_contribution(schema, 2, 0, 1, {'task_b': FieldPart([-5.0], 2)}),
    field_contribution(schema, 3, 0, 0, {}),          # 纯转发端
]
result = reduce_fields(items, Topology.mesh(4), 0)
result.fields['task_a'].examples   # 6，按 task_a 的有效样本数
result.fields['task_a'].values    # 加权平均梯度 (14/6, 20/6)
result.fields['task_b'].values    # (0.0,)：有贡献且均值恰为零
result.fields['task_b'].examples  # 4
result.fields['task_c']           # 无人提交：status='absent', values=None, examples=0
result.empty                      # 整轮无任何字段贡献时为 True，轮次仍可发布
result.trace.bytes_on_links       # 仅按实际传输的梯度条目计费，缺席字段不占占位
```

`Rounds` 同样接受 `FieldContribution`：集齐全部 rank（含提交空字段的纯转发端）后 `publish()` 会走字段级归约；全空轮次也会发布并推进修订号。经典 `Contribution` 输入与原有 `reduce` 行为保持不变。字段级行为校验见 `tests/test_sparse_fields.py`（可用 `python3 -B tests/test_sparse_fields.py` 直接运行）。

模块职责与接口见 [PROJECT_SPEC.md](PROJECT_SPEC.md)。
