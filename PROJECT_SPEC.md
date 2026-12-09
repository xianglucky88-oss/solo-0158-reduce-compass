# Reduce Compass · 项目规格

训练运行时以每个 rank 的同版梯度和样本数为输入，执行分片环形或顺序加倍的集合规约；模拟并行链路延迟与流量，在全部 rank 完成后发布同一加权结果。

## API 与数据

执行和链路计时均为单进程模拟。数据来自人工构造的 rank 输入，支持环形、递归加倍与树形规约。链路时间以模拟配置为准。

公开入口为 `split_chunks`、`contribution`、`reduce`、`Field`、`hot_links`、`Link`、`plan_for`、`Rounds`、`Schema`、`rank_plans`、`simulate`、`Topology`、`Wire`、`compare_workloads`，以及分段 CTC 的 `Recording`、`Segment`、`CtcRound`、`CtcPublication`、`run_ctc_batch`、`ctc_loss_and_grad`、`split_frames`、`segments_for_recording`、`CtcRoundRejected`。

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

### 分段录音 CTC 轮次

可通过 `python3 -B example.py ctc_segmented` 执行（别名 `ctc`、`segmented_ctc`、`segment_ctc`、`ctc_round`、`distributed_ctc`）。多条录音各给有效帧总数，每条录音的帧域切成连续片段，每端对同一录音至多保管一段；全批取各录音等权 CTC 负对数似然，各端按录音标识与原帧位置取得损失对归一化前类别分数的梯度。
边界与不变量。片段边界、工作端归属或提交到达次序变化后，损失与逐帧梯度必须与整段录音 CTC 一致（对拍 `ctc_loss_and_grad`，并由 `tests/test_ctc_segmented.py` 的穷举帧路径神谕与有限差分守护）。
通信与隐私。跨端消息只携带宽度 `2L+1` 的 CTC 边界行与标量似然；转写和参与端固定时，消息宽度与条数不随有效帧数增长（T=10 与 T=100 计费字节相同）。原始分数与逐帧梯度留在所属端，只按 worker 分束返回。
发布边界。缺头/缺尾、空洞、重叠、未知录音、同端多段、词表不一致、空转写或帧数不足以形成对齐的轮次抛出 `CtcRoundRejected`（携带可定位问题），不发布结果、不递增 revision、保留 `latest`。
API 细节见 [CTC_SPEC.md](CTC_SPEC.md)。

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
- `reducecompass/timing.py`。实现 Transit、schedule_phase。
- `reducecompass/topology.py`。实现 Topology。
- `reducecompass/trace.py`。实现 PhaseTrace、Trace。
- `reducecompass/transfer.py`。实现 transfer_phase。
- `reducecompass/tree.py`。实现 tree_phases。
- `reducecompass/weights.py`。实现 scale_contribution、merge_values。
- `reducecompass/wire.py`。实现 Wire。
- `reducecompass/workload.py`。实现 WorkloadChoice、compare_workloads。
- `reducecompass/ctc.py`。实现 CTC 数学核心：log-softmax、展开目标序列、`CtcGraph` 逐帧前向/反向 DP、后验梯度、`ctc_loss_and_grad`/`ctc_nll`/`ctc_gradients` 整段参考。
- `reducecompass/ctc_round.py`。实现 Recording、Segment、FrameRange、split_frames、segments_for_recording、BoundaryMessage、CtcTrace、CtcPublication、RoundProblem、CtcRoundRejected、run_ctc_batch、CtcRound（提交/幂等/冲突/发布门控）与边界波协议和通信计费。
- `reducecompass/distributed_ctc.py`、`reducecompass/ctc_distributed.py`。分段 CTC 公开 API 的描述性别名再导出。
- `/workspace/ctc.py`、`/workspace/ctc_round.py`。仓库根的顶层导入 shim。
- `tests/test_ctc_segmented.py`。穷举神谕、有限差分、分段不变量、通信不随帧增长、发布门控与别名导入测试。

## 验证边界

编译检查和十条生产工作流基于公开 API。工作流内的有限输入和断言用于本地复现。

新增分段 CTC 能力的验证命令：`python3 -B example.py ctc_segmented` 与
`python3 -B -m unittest discover -s tests -v`（23 个测试）。
