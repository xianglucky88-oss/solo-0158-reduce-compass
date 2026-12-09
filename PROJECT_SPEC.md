# Reduce Compass · 项目规格

训练运行时以每个 rank 的同版梯度和样本数为输入，执行分片环形或顺序加倍的集合规约；模拟并行链路延迟与流量，在全部 rank 完成后发布同一加权结果。

## API 与数据

执行和链路计时均为单进程模拟。数据来自人工构造的 rank 输入，支持环形、递归加倍与树形规约。链路时间以模拟配置为准。

公开入口为 `split_chunks`、`contribution`、`field_contribution`、`FieldPart`、`FieldContribution`、`reduce`、`reduce_fields`、`Field`、`FieldReport`、`RoundResult`、`hot_links`、`Link`、`plan_for`、`Rounds`、`Schema`、`rank_plans`、`simulate`、`Topology`、`Wire`、`compare_workloads`。`reduce` 遇到 `FieldContribution` 输入时自动转字段级归约；`sparse_contribution`、`partial_contribution`、`reduce_sparse`、`sparse_reduce` 等为同义别名。

## 生产工作流

### 样本加权梯度

可通过 `python3 -B example.py weighted` 执行。全部 rank 获得相同的样本加权结果。
边界与不变量。无样本贡献不应稀释有效更新。求和与除以全局样本数是两个阶段。

### 不等分片

可通过 `python3 -B example.py uneven_chunks` 执行。余数分片覆盖全部字段并保持元素次序。
边界与不变量。分片尺寸不能由固定等分假定。小张量的空分片仍影响阶段消息安排。

### 顺序加倍

可通过 `python3 -B example.py doubling` 执行。按成对阶段合并并产生完整结果。
边界与不变量。现有加倍要求 rank 数满足结构约束。伙伴集合划分不正确会重复贡献。

### 树形集合归约

可通过 `python3 -B example.py non_power_tree` 执行。非二次幂规模可归约并广播。
边界与不变量。固定加倍对非支持规模拒绝。上行聚合与下行分发的关键链路不同。

### 不可达拓扑

可通过 `python3 -B example.py disconnected` 执行。断路输入返回可定位的计划拒绝。
边界与不变量。部分可达不能生成全局结果。路由可达与成员齐全互相独立。

### 链路路由跟踪

可通过 `python3 -B example.py routed_trace` 执行。报告消息路由、链路字节和阶段时间。
边界与不变量。共享边上的竞争影响完成时间。网络总字节和单链路瓶颈是不同指标。

### 工作负载计划比较

可通过 `python3 -B example.py load_plan` 执行。同一工作量对照多个算法所得成本。
边界与不变量。冠军依赖尺寸和拓扑。时延最小的算法可能使用更高流量。

### 轮次提交与发布

可通过 `python3 -B example.py round_publication` 执行。只有完整的轮次才发布一致结果。
边界与不变量。少 rank 时拒绝发布。完成通信不等于匹配当前版本。

### 消息重试

可通过 `python3 -B example.py conflicting_retry` 执行。相同重试幂等且冲突重试被拒绝。
边界与不变量。冲突输入不能覆盖首次提交。幂等身份仍依赖轮次与载荷内容。

### 浮点一致性保护

可通过 `python3 -B example.py rounding_agreement` 执行。误差超容差的归约结果不会发布。
边界与不变量。算法顺序导致浮点结果变化必须能观察。允许误差需兼顾字段尺度与消去。

### 字段稀疏的多任务轮次

可通过 `python3 -B example.py sparse_fields` 执行（别名 `partial_fields`、`sparse_round`、`field_samples`）。各端只提交一部分字段，纯转发端提交空字段集合并参与全部阶段；所有 rank 获得同一份 `RoundResult`。
边界与不变量。每个字段按其提交端的有效样本数之和加权：先合并 `梯度 × 样本数`，再除以该字段的样本总数，求和与除法仍是两个阶段。无人提交的字段为 `status='absent'`、`values=None`、`examples=0`，必须与有贡献但加权均值恰为零的字段（`status='contributed'`、零元组、`examples>0`）可区分。

### 整轮无更新发布

可通过 `python3 -B example.py empty_round` 执行（别名 `empty`）。全部 rank 都不提交任何字段时，轮次不被拒绝：`RoundResult.empty=True`，所有字段报告为缺席，`Rounds.publish` 仍发布结果并推进修订号。
边界与不变量。缺席字段不进入报文载荷；链路字节按每条消息发送时实际存在的梯度条目计算（帧头 + 每条目 `entry_bytes`），空轮只计帧头，但阶段与消息安排不因空载荷消失。

## 源码职责

- `reducecompass/__init__.py`。公开 API 导出。
- `reducecompass/chunks.py`。实现 Chunk、split_chunks。
- `reducecompass/comparison.py`。实现 Agreement、compare。
- `reducecompass/contribution.py`。实现 Contribution、contribution，以及字段稀疏输入 FieldPart、FieldContribution、field_contribution。
- `reducecompass/doubling.py`。实现 doubling_phases。
- `reducecompass/execution.py`。实现 reduce。
- `reducecompass/field.py`。实现 Field。
- `reducecompass/flatten.py`。实现 flatten、unflatten。
- `reducecompass/hot_links.py`。实现 hot_links。
- `reducecompass/link.py`。实现 Link。
- `reducecompass/membership.py`。实现 ordered_contributions、ordered_field_contributions（接受 Contribution 与 FieldContribution，允许全空轮）。
- `reducecompass/messages.py`。实现 Message、Phase。
- `reducecompass/packet.py`。实现 Packet、SparsePacket（None 槽位表示缺席字段，按实际条目计费与合并）。
- `reducecompass/payloads.py`。实现 begin_packets、complete_packets。
- `reducecompass/plan.py`。实现 Plan、plan_for。
- `reducecompass/reference.py`。实现 reference。
- `reducecompass/result.py`。实现 Result、FieldReport、RoundResult（缺席字段为 None/absent，零均值为零元组/contributed）。
- `reducecompass/ring.py`。实现 ring_phases。
- `reducecompass/rounds.py`。实现 Rounds。
- `reducecompass/routing.py`。实现 Unreachable、route。
- `reducecompass/schema.py`。实现 Schema。
- `reducecompass/selection.py`。实现 Estimate、rank_plans。
- `reducecompass/simulation.py`。实现 simulate。
- `reducecompass/sparse.py`。实现 reduce_fields：字段级有效样本加权、稀疏阶段传输与按实际条目报告的 Trace。
- `reducecompass/timing.py`。实现 Transit、schedule_phase（支持按消息实际字节数计费）。
- `reducecompass/topology.py`。实现 Topology。
- `reducecompass/trace.py`。实现 PhaseTrace、Trace。
- `reducecompass/transfer.py`。实现 transfer_phase。
- `reducecompass/tree.py`。实现 tree_phases。
- `reducecompass/weights.py`。实现 scale_contribution、merge_values。
- `reducecompass/wire.py`。实现 Wire。
- `reducecompass/workload.py`。实现 WorkloadChoice、compare_workloads。

## 验证边界

编译检查和十二条生产工作流基于公开 API（原十条 plus `sparse_fields`、`empty_round`）。工作流内的有限输入和断言用于本地复现；字段稀疏语义的独立检查见 `tests/test_sparse_fields.py`，可 `python3 -B tests/test_sparse_fields.py` 直接运行，也兼容 pytest。
