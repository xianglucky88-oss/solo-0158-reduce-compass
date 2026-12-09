# Reduce Compass · 项目规格

训练运行时以每个 rank 的同版梯度和样本数为输入，执行分片环形或顺序加倍的集合规约；模拟并行链路延迟与流量，在全部 rank 完成后发布同一加权结果。

## API 与数据

执行和链路计时均为单进程模拟。数据来自人工构造的 rank 输入，支持环形、递归加倍与树形规约。链路时间以模拟配置为准。

公开入口为 `split_chunks`、`contribution`、`reduce`、`Field`、`hot_links`、`Link`、`plan_for`、`Rounds`、`Schema`、`rank_plans`、`simulate`、`Topology`、`Wire`、`compare_workloads`，以及分片 Sparsemax 轮次的 `SparsemaxRound`、`SparsemaxResult`、`SparsemaxTrace`、`ScoreShard`、`centralized_sparsemax`、`run_sparsemax_round`、`shard_scores`、`sparsemax`（子模块与投影函数 `sparsemax_projection`）、`sparsemax_loss`、`sparsemax_gradient`。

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

### 跨端类别分数的 Sparsemax 轮次

可通过 `python3 -B example.py sparsemax` 执行（别名 `sparsemax_sharded`、`sharded_sparsemax`、`sparsemax_round`）。调用方指定本轮有效样本与对应标签，以及各工作端应为这些样本提供的全局类别分片；只有全部样本的全部类别分数与标签组成完整有效批次，才发布 Sparsemax 损失与按原样本、全局类别寻址的分数梯度。
边界与不变量。损失按有效样本等权，调用方未选中的样本不进入批次；分片必须恰好划分 `range(K)`，重复归属或类别缺口、缺端提交、宽度不符、非有限分数与冲突提交都拒绝发布。类别换序或把类别改派到其他工作端后，把梯度映射回原类别身份仍与 `centralized_sparsemax` 集中参考一致。原始分数留在本端，跨端消息只携带每样本常数个标量（边界极值、阈值探针、计数与求和、概率/平方质量与标签项）；固定有效样本数 N 与工作端数 W 时，单条消息宽度为 O(N)，不随类别数 K 增长，空类别分片的工作端仍参与消息安排。阈值经二分与支撑集精化得到，默认发布 `1/2||sparsemax(z)-onehot(y)||^2` 与梯度 `sparsemax(z)-onehot(y)`，结果同时给出 Fenchel-Young 与论文公式两种损失值。

## 源码职责

- `reducecompass/__init__.py`。公开 API 导出。
- `reducecompass/chunks.py`。实现 Chunk、split_chunks。
- `reducecompass/comparison.py`。实现 Agreement、compare。
- `reducecompass/contribution.py`。实现 Contribution、contribution。
- `reducecompass/doubling.py`。实现 doubling_phases。
- `reducecompass/execution.py`。实现 reduce。
- `reducecompass/field.py`。实现 Field。
- `reducecompass/flatten.py`。实现 flatten、unflatten。
- `reducecompass/hot_links.py`。实现 hot_links。
- `reducecompass/link.py`。实现 Link。
- `reducecompass/membership.py`。实现 ordered_contributions。
- `reducecompass/messages.py`。实现 Message、Phase。
- `reducecompass/packet.py`。实现 Packet。
- `reducecompass/payloads.py`。实现 begin_packets、complete_packets。
- `reducecompass/plan.py`。实现 Plan、plan_for。
- `reducecompass/reference.py`。实现 reference。
- `reducecompass/result.py`。实现 Result。
- `reducecompass/ring.py`。实现 ring_phases。
- `reducecompass/rounds.py`。实现 Rounds。
- `reducecompass/routing.py`。实现 Unreachable、route。
- `reducecompass/schema.py`。实现 Schema。
- `reducecompass/selection.py`。实现 Estimate、rank_plans。
- `reducecompass/simulation.py`。实现 simulate。
- `reducecompass/sparse_round.py`。sparsemax 公开 API 的兼容再导出入口。
- `reducecompass/sparsemax.py`。实现 sparsemax、SparsemaxRound、SparsemaxResult、SparsemaxTrace、ScoreShard、centralized_sparsemax 与跨端标量摘要协议。
- `reducecompass/timing.py`。实现 Transit、schedule_phase。
- `reducecompass/topology.py`。实现 Topology。
- `reducecompass/trace.py`。实现 PhaseTrace、Trace。
- `reducecompass/transfer.py`。实现 transfer_phase。
- `reducecompass/tree.py`。实现 tree_phases。
- `reducecompass/weights.py`。实现 scale_contribution、merge_values。
- `reducecompass/wire.py`。实现 Wire。
- `reducecompass/workload.py`。实现 WorkloadChoice、compare_workloads。

## 验证边界

编译检查和十一条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。`sparsemax` 工作流额外断言与集中参考的损失/梯度一致、类别换序与换端后的映射一致性、完整批次闸门，以及 K 从 8 增长到 1024 时单条跨端消息最大宽度恒为 `5N`。
