# VAOForce: 面向 vLLM Serving 优化、Profiling 与 Kernel 实验的本地 Agent 工作台

## 摘要

VAOForce 是一个基于 Hermes 的本地 agent 工作台，目标是把 vLLM serving 优化、ROCm profiling、源码分析、通信分析、kernel 实验和项目经验沉淀连接成一个可追踪、可复用、可持续迭代的工程系统。它不是单一 benchmark 脚本，也不是只负责聊天的前端，而是围绕“证据闭环”组织工具：先建立项目上下文，再在目标容器内运行 benchmark、sweep 和 profiler，随后把 trace、源码、operator signature、kernel candidate 和最终经验记录到统一工作空间中。

系统的核心设计思想是：LLM serving 性能问题通常不是单点问题。一次慢请求可能来自 scheduler 参数、KV cache 压力、prefill/decode 干扰、operator 实现、通信 collective、ROCm kernel 行为、容器环境或硬件状态。VAOForce 因此将优化流程拆成多个证据层，并通过 Hermes 插件把它们组织成 agent 可调用的稳定工具集。项目当前已经形成了本地启动框架、项目管理、容器管理、vLLM benchmark/sweep、torch profiler/TraceLens、通信分析、源码和签名分析、kernelLab、modelSim、rocProf 和 ISA 查询等模块。

本文从系统动机、整体架构、模块设计、关键工作流、已实现成果和未来工作六个方面介绍 VAOForce。

## 1. 背景与动机

大模型 serving 优化的难点在于链路长、状态多、证据分散。以 vLLM 为例，用户面对的不只是单个 kernel 是否快，而是一整套在线 serving 系统：请求长度分布、并发压力、batching 策略、chunked prefill、prefix cache、KV cache、tensor parallel、MoE routing、collective 通信、ROCm runtime、Triton/HIP kernel，以及容器内实际安装的 vLLM/PyTorch/ROCm 版本都会影响结果。

传统手工调优通常存在几个问题。

第一，实验结果难复用。benchmark 日志、trace、源码结论和经验总结经常散落在不同目录、不同聊天上下文或不同终端输出里。后续遇到相似模型时，agent 很难判断之前的经验是否可迁移。

第二，优化顺序容易倒置。很多性能问题看起来像 kernel 慢，但根因可能是 GPU 没有被稳定喂饱、并发点不合理、KV cache 压力过高、batch 形态不稳定或通信拖尾。直接进入 kernel 修改会扩大验证成本。

第三，agent 缺少持久项目上下文。一个复杂优化任务可能跨越多轮对话、多个长运行 workflow 和多个 artifact。如果 agent 只依赖当前聊天窗口，就很难知道哪些步骤已经完成、哪些证据可信、哪些经验值得保留。

VAOForce 的设计目标正是解决这些问题：把优化过程从“一次性问答”转变为“项目化、证据化、可复用”的工作流。

## 2. 总体架构

VAOForce 运行在本地环境中，由 `start.py` 启动三个核心进程：

- LiteLLM proxy：暴露稳定的 OpenAI-compatible model name，并把请求转发到实际 AMD LLM API 或其他上游部署。
- Hermes gateway：加载 VAOForce 插件，向 agent 暴露工具能力。
- VAOForce chat server：提供本地 chat UI、项目卡片、工具事件记录和确认交互。

系统配置由 `~/.hermes/config.yaml` 管理。当前启用的主要插件包括 `dockerOp`、`vllmBench`、`vllmSweep`、`torchProf`、`traceLens`、`commLab`、`codeScope`、`kernelLab`、`ProjectMgr`、`modelSim`、`tinyUtil`、`systemSpy`、`isaEncyclopedia` 和 `rocProf`。

VAOForce 的 artifact 设计围绕 ProjectMgr workspace 展开。项目记录默认位于：

```text
${VAOFORCE_HOME:-$HOME/.vaoforce}/projects/workspaces/<uuid>/
```

容器内建议挂载为：

```text
<active project workspace> -> /app/VAOForce/workdir
```

这样，vLLM benchmark、profiler trace、TraceLens 输入输出、commLab replay、kernelLab workspace 和最终报告都可以在容器内运行、在宿主机持久化，并被 ProjectMgr 归档。

系统整体关系如下：

```mermaid
flowchart TD
  User["User"] --> ChatUI["VAOForce Chat UI"]
  ChatUI --> Hermes["Hermes Gateway"]
  ChatUI --> ProjectCard["Project Card"]
  Hermes --> Plugins["VAOForce Plugins"]
  Plugins --> Workspace["Project Workspace"]
  Plugins --> Container["Target Docker Container"]
  Container --> Vllm["vLLM / PyTorch / ROCm"]
  Vllm --> Artifacts["Logs, Traces, Reports, Results"]
  Artifacts --> Workspace
  Workspace --> ProjectMgr["ProjectMgr Experience"]
  ProjectMgr --> Hermes
```

## 3. 核心设计原则

### 3.1 项目级上下文优先

VAOForce 把复杂工作视为项目，而不是一串孤立 tool call。ProjectMgr 维护 active project、progress card、tool-event audit、最终报告和可复用经验。这样 agent 可以知道当前任务的阶段、关键 artifact 路径、历史决策和 blocker。

这个设计的原因是性能优化往往不是单轮完成的。一次模型 serving 优化可能先创建容器，再跑 baseline，再 sweep 参数，再 profile，再分析 trace，再决定是否进入 kernelLab。项目级上下文使这些步骤可以跨轮持续推进。

### 3.2 容器内执行优先

VAOForce 默认要求 vLLM、profiling、benchmark、replay 和 kernel 实验在目标容器内执行。Hermes host 只负责调度、状态记录和结果读取。

这样设计是为了避免环境污染。vLLM serving 的真实行为依赖容器中的 PyTorch、ROCm、Triton、AITER、vLLM patch 状态和设备挂载。如果为了满足某个工具在 Hermes host 上临时安装框架，很容易导致证据与真实 serving 环境不一致。

### 3.3 Scheduler-first，而不是 kernel-first

VAOForce 的 serving 优化策略是先调 scheduler 和 serving 参数，再进入 profiling 和 kernel。典型顺序是：

1. 确认模型、硬件、dtype/quantization、TP/PP/EP 和 workload。
2. 用 `vllmSweep` 进行 concurrency、batch token、max seq、chunked prefill 等参数扫描。
3. 找到稳定 capacity 区域和 SLA-safe 配置。
4. 只有当 sweep 说明 GPU 已经被充分喂饱、剩余瓶颈集中在 operator 或 kernel 时，才进入 profiling、源码分析和 kernelLab。

这个原则避免了过早优化 kernel。若 GPU 空闲或 batch 形态不稳定，kernel 级优化通常不会带来真实 serving 收益。

### 3.4 证据分层

VAOForce 将证据分为多个层级：配置和静态结构、benchmark/sweep 曲线、torch profiler trace、TraceLens 报告、源码和 operator signature、kernelLab correctness/benchmark、rocProf/ISA 解释。每一层回答不同问题。

例如，torch trace 能说明模型运行时热点和 operator mix，但不能直接说明最佳 concurrency；runtime curve 能说明 serving 参数在压力下的变化，但不能解释某个 kernel 为什么慢；rocProf ATT 可以解释 validated candidate 的底层行为，但不应该替代 correctness 和 benchmark。

### 3.5 经验结构化复用

自然语言经验容易被错误召回。VAOForce 通过 `modelSim` 把 tuning case 结构化为 before/action/after，并用 static architecture、torch trace 和 runtime curve 三层证据判断跨模型参数复用是否可靠。

这个设计的目标不是比较模型语义质量，而是比较 vLLM serving 行为：两个模型是否在结构、运行时 operator mix、性能曲线上足够相似，以至于一个模型的 tuning 方法可以作为另一个模型的 seed。

## 4. 模块设计

### 4.1 ProjectMgr：项目生命周期与经验系统

ProjectMgr 是 VAOForce 的项目管理中枢。它维护 active project、workspace、progress card、step 记录、tool-event audit、最终 `project_report.md` 和 experience recall/rating。

设计原因是长任务需要“外部记忆”。Agent 不应该每次都从聊天上下文重新推断当前状态，而应该读取项目卡片和项目报告。ProjectMgr 同时把成功经验、失败 blocker 和用户反馈固化下来，使未来相似任务可以更精确地召回。

阶段性成果包括：

- 一个 active project 对应一个持久 workspace。
- 工具输出默认落到当前 workspace。
- 关闭项目时生成最终报告并沉淀经验。
- 对 recalled experience 支持 helpful/not helpful 反馈，以改进触发质量。

### 4.2 dockerOp、tinyUtil 与 systemSpy：环境和容器基础层

`dockerOp` 负责创建和删除 Docker 容器，并强调确认模式和 workspace mount。它不鼓励 agent 隐式创建容器，而是要求先展示 image、devices、mounts、env、cmd 等配置。

`tinyUtil` 提供容器内 vLLM source 安装/卸载、TraceLens patch 检查/应用等小型但高影响操作。它把修改容器 Python 环境的行为封装成可确认、可轮询的 workflow。

`systemSpy` 提供只读系统检查，包括 ROCm/PyTorch 环境、GPU 状态、GPU 进程、拓扑和健康检查。它的设计边界很清晰：只读，不做 reset、调 clock、改 power 等破坏性操作。

这些模块共同解决“运行环境是否可信”的问题。没有健康的容器、正确的挂载和稳定的 GPU 状态，后续 benchmark 和 profiler 结论都不可靠。

### 4.3 vllmBench 与 vllmSweep：单次执行和参数扫描

`vllmBench` 负责单次 vLLM serve + benchmark workflow。它的职责是启动 vLLM serve、等待 readiness、运行 `vllm bench serve`、记录日志和解析 benchmark 指标。

`vllmSweep` 负责参数组合生成和调度。它支持 grid 和 cascade 两类模式，可以把 `fixed`、`workloads`、`sweep/stages` 合成为多个 case，并在 ramp 中根据 objective 和 early stop 策略选择下一阶段候选。

近期代码边界已经收敛：单 case 的具体执行逻辑被抽到 `vaoforce_common.vllm_runner`，`vllmBench` 和 `vllmSweep` 都调用同一个 helper。这样 `vllmSweep` 不再复制启动 serve、等待 health、运行 bench、解析 metrics、kill process 等底层逻辑，而是专注于 case expansion、orchestration、ranking 和 summary。

这个设计原因是避免两套执行逻辑漂移。Benchmark 和 sweep 的差别不在于“怎么跑一个 case”，而在于“要跑哪些 case、如何选择下一轮、如何汇总结果”。

阶段性成果包括：

- 统一的 serve+bench case result 结构，包含 commands、pids、logs、artifacts、timing、metrics、metric rows 和 warnings。
- `vllmSweep` 可以输出 successful/failed case、best-so-far、Pareto candidates、failure groups 和 next-round suggestions。
- Docker client 增加 fork-safe 保护，避免后台 workflow 复用父进程 Docker socket。

### 4.4 torchProf 与 traceLens：Profiler 与性能报告

`torchProf` 负责 vLLM torch profiling workflow。它支持 eager 和 graph 两种 profiling mode，并要求在 graph mode 前检查 vLLM 是否具备 TraceLens patch。对于 operator signature 场景，VAOForce 推荐使用 `torch_profiler_record_shapes=true`，并关闭不必要的 stack、memory、flops 和 detailed annotation，以降低 trace 复杂度。

`traceLens` 负责把 profiler trace 转为 TraceLens 报告，也能生成 hardware baseline。TraceLens analysis 需要 `gpu_arch_json_path`，VAOForce 支持在容器内运行 hardware microbenchmark，也支持在 TraceLens 不可用时用 standalone torch backend 生成基础硬件 JSON。

设计原因是 profiling 不能只看“哪个 kernel 名字最长”。VAOForce 强调语义 operator、rank 间差异、硬件 baseline 和 compute/memory/communication 解释。TraceLens 负责从 trace 到性能报告的转化，torchProf 负责收集可分析的 trace。

### 4.5 commLab：通信分析与 collective replay

`commLab` 面向 ROCm/vLLM 多 rank 通信问题。它可以读取 TraceLens 或 benchmark artifact，汇总 collective 耗时、带宽和 rank skew；也可以运行 torch.distributed/RCCL collective benchmark，记录通信硬件 baseline，并创建 collective replay workspace。

它的设计原因是通信瓶颈不应被混入 kernelLab。all-reduce、all-gather、reduce-scatter、all-to-all 或 broadcast 的问题需要独立看 topology、rank mapping、link health、collective baseline 和 replay。若不先排除硬件或 topology 问题，直接优化算法或 kernel 可能会误判。

阶段性成果包括 communication report summary、collective benchmark、hardware baseline 和 replay workspace 四类能力。

### 4.6 codeScope：源码理解、operator 索引和签名证据

`codeScope` 是从 profiler 证据走向源码和 operator 的桥。它负责构建 vLLM operator/source index、解析 custom op 和 kernel implementation、把 TraceLens hotspot 映射回可能的语义 operator，并在需要时捕获 runtime signature 或 replay fixture。

设计原因是 GPU kernel 名字只是相关性线索。真正可优化的边界通常是语义 operator 或 Python-visible launcher。VAOForce 对 MoE 等场景明确要求先证明 owning operator，再下钻到真实 launcher，例如从 `FusedMoE.forward` 或 `moe_forward` 走到实际接收 kernel launch 参数的调用边界。

阶段性成果包括：

- `summarize_torch_trace` 将大型 torch trace 压缩为 top operators、top kernels、operator input shapes 和 kernel-to-operator mapping。
- runtime signature capture 作为 profiler shape 不足时的 fallback。
- replay fixture capture 为 kernelLab 提供真实输入和 oracle 基础。

### 4.7 kernelLab：可复现 kernel 实验工作区

`kernelLab` 负责创建隔离的 kernel candidate workspace，管理 baseline、candidate、correctness、benchmark、profiling artifact 和 promotion decision。

它的设计原因是 kernel 优化必须 correctness-first。Workspace 创建本身不是可复现性证明；只有 baseline/replay correctness 跑通、candidate correctness 跑通、benchmark 有对比、profiling 能解释行为后，candidate 才可能被 promote。

kernelLab 和 codeScope 的边界是：codeScope 负责理解源码和拿到 operator evidence，kernelLab 负责候选实现、验证、benchmark 和归档。这样可以避免把源码索引、trace 分析和候选管理混在一个工具里。

### 4.8 modelSim：跨模型性能相似性与 tuning case 复用

`modelSim` 负责比较模型在 vLLM serving 性能上的相似性。它明确不比较语义质量，而是比较调优可迁移性。

它有三层 comparison level：

- simple：只比较 static architecture/config features，用于零 runtime 成本筛选。
- medium：比较 static features 和 torch profiling trace features，用于判断运行时 operator mix 是否相似。
- precise：比较 static、trace 和 runtime performance curve，用于高置信度判断 tuning 参数是否可迁移。

设计原因是不同证据层成本和可信度不同。static features 可以快速过滤明显不相似模型，但不能保证 serving 参数可复用；trace 能说明运行机制相似性，但不能给出 capacity/knee point；runtime curve 最直接，但需要 sweep 或 benchmark series。modelSim 因此让 agent 根据问题成本选择证据层，并对 medium/precise 缺失证据返回 collection plan，而不是编造相似度。

阶段性成果包括：

- nested config expansion，适配 Qwen 等 wrapper config。
- SQLite 中持久化 static、trace fingerprint、runtime curve 和 before/action/after optimization case。
- `rank_reusable_cases` 根据当前模型和 workload 排序历史 case，给出 seed params 和 validation plan。

### 4.9 rocProf 与 isaEncyclopedia：底层 profiling 和 ISA 解释

`rocProf` 负责 focused rocprofv3 profiling，包括 PMC counters、PC sampling 和 ATT/thread trace。VAOForce 明确规定 rocProf 应用于已经具备 correctness 和 benchmark 对比的对象，不应在没有可复现 workload 时直接采集大范围底层 trace。

`isaEncyclopedia` 将 AMD RDNA ISA PDF 索引到 SQLite，用于快速查找 instruction、page、snippet 和 category note。它不是替代 PDF 的真源，而是帮助解释 ATT 或 PC sampling 中出现的指令。

设计原因是底层 profiling 成本高、容易过度解释。VAOForce 把它放在证据链后段：先有 validated behavior，再用 PMC/PC/ATT/ISA 解释为什么会这样。

## 5. 关键工作流

### 5.1 vLLM Serving 调优闭环

vLLM serving 调优从 workload 和 SLA 开始，而不是从 kernel 开始。典型流程是：

1. 确认模型、容器、硬件、GPU 数、dtype/quantization、TP/PP/EP、workload 和 objective。
2. 用 `modelSim` 查询是否存在相似模型的历史 tuning case。
3. 用 `vllmSweep` 运行 scheduler-first sweep，优先扫描 concurrency、batch token、max seq、max model len、chunked prefill、prefix cache 等参数。
4. 总结 best SLA-safe config、Pareto candidates、failure groups 和下一轮 refinement。
5. 若 sweep 显示剩余瓶颈来自特定 operator，再进入 torchProf/TraceLens。
6. 若 TraceLens/codeScope 证明某个 operator 或 kernel 是主瓶颈，再进入 kernelLab 和 rocProf。
7. 调优完成后，用 `modelSim.record_optimization_case` 和 ProjectMgr 记录经验。

### 5.2 从 trace 到 kernel 的证据链

VAOForce 的 operator-to-kernel 工作流强调语义边界：

```mermaid
flowchart TD
  Sweep["vLLM Sweep Result"] --> Profile["torchProf Trace"]
  Profile --> TraceLensReport["TraceLens Report"]
  TraceLensReport --> CodeScope["codeScope Source Resolution"]
  CodeScope --> Signature["Operator Signature Evidence"]
  Signature --> KernelLab["kernelLab Workspace"]
  KernelLab --> Correctness["Correctness Validation"]
  Correctness --> Benchmark["Candidate Benchmark"]
  Benchmark --> RocProf["rocProf / ISA Evidence"]
  RocProf --> Decision["Promote, Revise, or Reject"]
```

这个链路避免了两个常见错误：只凭 kernel 名字写优化，以及没有 replay/correctness 就直接 benchmark。

### 5.3 Model Similarity 与调优复用

modelSim 的工作流分为 screening、runtime mechanism 和 runtime curve 三步。对于简单问题，static-only comparison 可以快速筛选候选；对于可复用参数，必须收集 trace 和 runtime curve。precise comparison 要求 static、trace 和 runtime curve 证据齐全，否则返回 missing evidence 和 collection plan。

这个流程让“经验复用”从模糊记忆变成可验证决策：历史 case 是否同模型架构相似、是否 runtime hotspot 相似、是否 capacity/knee point 相似、哪些参数可以作为 seed、还需要哪些本地 validation sweep。

### 5.4 长任务模板与完成契约

VAOForce 提供 goal templates，用于跨轮持续任务，例如 vLLM serving sweep、operator signature extraction、TraceLens profiling analysis、kernelLab candidate loop、commLab collective analysis 和 model similarity comparison。

每个模板都包含 outcome、verification、constraints、boundaries 和 stop_when。这个设计让 agent 不只是“继续做”，而是按可验证完成条件推进，并在缺少关键信息或遇到危险边界时停下来询问。

## 6. 阶段性成果

VAOForce 当前已经完成以下阶段性成果。

第一，建立了本地 Hermes-backed 工作台。`start.py` 同时管理 LiteLLM proxy、Hermes gateway 和 chat server，并将日志统一输出。Hermes config 启用 VAOForce 插件集，形成可扩展工具面。

第二，建立了项目级 artifact 和经验闭环。ProjectMgr 将 workspace、progress、tool events、final report 和 experience 组织在一起，使长任务具备持久状态。

第三，实现了容器内 vLLM benchmark 和 sweep。`vllmBench` 负责单次 serve+bench，`vllmSweep` 负责参数组合和调度，底层执行已收敛到 common helper，减少重复逻辑和结果格式漂移。

第四，形成了 scheduler-first serving 优化方法。系统文档和技能明确要求先扫 serving 参数，再进入 profiling 和 kernel，避免过早优化底层 kernel。

第五，建立了从 profiler trace 到源码、签名和 kernel workspace 的证据链。torchProf、traceLens、codeScope 和 kernelLab 分工明确，可以把 runtime hotspot 逐步转化为 replayable candidate 实验。

第六，建立了通信分析分支。commLab 将 collective report、collective benchmark、hardware baseline 和 replay workspace 纳入 VAOForce，而不是把通信问题混入单 kernel 优化。

第七，建立了 modelSim 跨模型调优复用机制。系统能用 static、trace 和 runtime curve 多层证据比较模型 serving 行为，并把 tuning case 结构化存储，提升经验召回精度。

第八，明确了系统能力边界。近期清理了 legacy multi-agent/subagent UI 和相关误导性计划，避免系统展示未实现的多 agent orchestration 能力。

## 7. 局限性

当前报告不包含统一量化评测数据，因此不声称 VAOForce 带来了具体百分比性能提升。系统已经具备 benchmark、sweep、profiling 和 case 记录能力，但正式论文级 evaluation 还需要选择固定模型、固定硬件、固定 workload 和 baseline 方法，系统性收集结果。

当前 modelSim 的 precise comparison 依赖 runtime curve。若历史模型没有 sweep/ramp 数据，系统会要求补采 evidence，而不是直接给高置信分数。这是正确的保守行为，但也意味着首次使用成本较高。

kernelLab 的收益依赖 replay fixture 和 correctness oracle 的质量。对于无法稳定捕获输入或无法复现的 operator，系统应停下来报告 blocker，而不是继续生成不可验证 candidate。

多机多节点通信、正式 dashboard 和自动实验矩阵仍属于未来增强方向。当前 commLab 更偏向单节点 ROCm/RCCL 和明确 artifact 的分析流程。

## 8. 规划中但尚未完全实现的路线

除了当前已经落地的插件能力，VAOForce 还有几条在计划文件中明确提出、但尚未作为完整产品能力实现的后续路线。这些内容不应被描述为已完成成果，而应作为系统 roadmap 的一部分。它们的共同目标是把 VAOForce 从“可执行和可分析”推进到“可生成、可比较、可演进”的优化工作台。

### 8.1 复杂算子 Kernel Co-design 路线

复杂算子计划的目标是为 attention、MoE、KV cache update、sampling/topk 等 vLLM 热点建立从 TraceLens hotspot 到 replay、Triton schedule search、HIP 实现和性能验证的闭环。该路线明确不把 `rms_norm` 或 `silu_and_mul` 这类简单算子作为主要优化目标；简单算子只用于验证 workspace、candidate generation、container validation、benchmark 和 rocProf plumbing。

这条路线的设计原因是：真正有系统性优化空间的热点通常不是孤立 elementwise op，而是包含复杂 shape、复杂 memory layout、graph replay、attention/MoE dispatch、数据搬运和调度边界的组合问题。Triton 更适合作为 schedule/config 快速搜索层，HIP 则适合在找到稳定有效策略后转成更可控的底层实现。

计划中的关键能力包括：

- Attention hotspot decomposition：从 `unified_attention_with_output` 等 TraceLens hotspot 出发，用 `codeScope` 解析 wrapper、backend、自定义 op 和 sub-op，区分完整 wrapper 优化与局部 sub-op 优化。
- Complex replay fixture：扩展现有 replay fixture/workspace 流程，支持复杂 wrapper、module-level function、class method、真实 args/kwargs、tensor shape/dtype/stride/device 和 scalar 参数。
- Triton schedule search：在 `kernelLab` 中增加 `sweep_triton_configs`，对同一 replay fixture 运行多个 Triton config，持久化 `triton_configs.jsonl`、`triton_results.csv` 和 `best_triton_config.json`。
- Candidate comparison：增加 `compare_kernel_candidates`，统一比较 baseline、best Triton 和 HIP candidate。
- HIP translation：增加 `generate_hip_from_triton_config`，把已验证的 Triton best config 转成 HIP/C++ extension、Python wrapper、translation notes 和 validation/benchmark commands。
- MoE path：在 attention 路径稳定后扩展到 MoE routing、dispatch/combine、expert grouping、grouped GEMM adjacency、activation fusion 和 quantization prep。
- Profiling feedback：在 correctness 和 benchmark 证据之后，再使用 `rocProf` 和 `isaEncyclopedia` 解释 candidate 为什么赢、输或持平。

这条路线的验收标准应包括：至少一个 attention hotspot 能解析到源码并用真实 fixture replay；Triton schedule search 能产出 best config 和持久化结果；HIP translation 能生成正确 candidate；baseline、best Triton 和 HIP 能在同一 payload 下比较；rocProf/ISA 证据能解释结果。

### 8.2 commLab 后续扩展与 CUCo-inspired 通信优化

commLab 的基础方向已经在当前系统中成型，但历史计划中还包含更完整的通信优化路线。它的目标是把 TraceLens multi-rank report 中暴露的 collective 和 rank skew 转化为可 benchmark、可 replay、可优化的通信 workspace，并进一步探索 compute-communication fusion。

这条路线与 kernelLab 的边界必须保持清晰。kernelLab 面向单算子或单 GPU compute kernel；commLab 面向多 rank、多 GPU communication 和 compute-communication co-design。通信 workload 有自己的 launch、validation、rank mapping、collective semantics 和 failure mode，不能简单塞进 kernel candidate workspace。

计划中的后续能力包括：

- Read-only collective analysis：增加或完善 `summarize_collective_report`、`resolve_collective_hotspot`、`compare_rank_collectives`，识别 top collectives、exposed communication、effective bandwidth、rank skew 和 outlier rank。
- Communication benchmark：扩展 all-reduce、all-gather、reduce-scatter、all-to-all 的 latency/bandwidth benchmark，并支持 p50/p95/max rank delay 和 rank skew 报告。
- Hardware/topology benchmark：通过 topology inspection、peer-to-peer bandwidth matrix 和 collective baseline 形成 communication hardware baseline，先排除硬件拓扑限制，再讨论算法优化。
- Collective replay workspace：生成包含 `comm_spec.json`、`launch.py`、`reference.py`、`candidate.py`、`validate.py`、`benchmark.py`、`results/`、`profile/` 和 `candidates.jsonl` 的多 rank replay workspace。
- Compute-communication fusion：参考 CUCo 的方法论，而不是照搬 CUDA/NCCL 实现，把 design-space spec、mutable candidate region、candidate database 和 evaluation-first loop 映射到 ROCm/RCCL 与 vLLM 场景。

CUCo-inspired 阶段的潜在目标包括 GEMM + all-gather、attention + all-gather、MoE dispatch-compute-combine 和 KV cache transfer。初版应采用 template-driven 的可验证实验，而不是直接实现 fully general device-initiated communication。

### 8.3 桌面式 Workspace MVP

桌面式 workspace 计划面向 VAOForce 前端体验。当前系统已经有 chat UI、Project History 和 project card，但 artifact 仍主要以列表和路径形式呈现。Desktop Workspace MVP 的目标是把 VAOForce 升级为轻量桌面工作区：聊天可以窗口化/最大化，项目 artifact 可以作为独立窗口打开，布局可以持久化。

该计划的设计原因是 VAOForce 的 artifact 类型越来越多：benchmark log、Markdown report、JSON/JSONL result、TraceLens report、图片、trace-like 文件、kernelLab workspace metadata 等。如果所有内容都只能在聊天和路径中来回跳转，用户很难同时对照多个证据。桌面式 workspace 可以让用户同时查看聊天、项目历史、报告、日志和 JSON 结果。

计划中的 MVP 能力包括：

- 安全 artifact API：在后端增加 `/api/artifact/read?path=...`，只允许读取 active project workspace 下的文件，返回 kind、path、name、size、mtime、content、mime 等元信息。
- 桌面布局状态：在前端维护 `desktopMode` 和 `desktopWindows`，并用 `localStorage` 持久化窗口位置、大小、z-index 和状态。
- Chat window mode：提供 `Window Mode` 和 `Maximize Chat` 控件，让聊天在全屏主界面和可拖动窗口之间切换。
- Draggable window UI：支持窗口 title bar、focus、close、maximize/restore 和基础 z-index 管理。
- Artifact windows：Project History 中每个 artifact 增加 Open 操作，按 markdown、json/jsonl、text、image、trace/binary metadata 等类型渲染。
- UX polish：增加空桌面状态、暗色模式适配、读取失败 toast 和 unsafe path 拦截提示。

该计划明确不包含完整 trace viewer、多显示器支持、artifact 内编辑或任意文件系统浏览。Trace-like 文件在 MVP 中只显示元信息和推荐打开方式，不内嵌渲染。

## 9. 未来工作

后续可以从七个方向增强 VAOForce。

第一，补充正式 evaluation。选择代表性模型和 workload，例如 dense decoder、MoE、FP8、长上下文、decode-heavy 和 prefill-heavy，比较手工调优、无经验复用调优和 modelSim seed 调优的成本差异。

第二，建立 benchmark dashboard。将 vllmSweep results、TraceLens reports、kernelLab benchmark 和 modelSim case 连接成可浏览的项目视图，降低从 JSON/JSONL 中读取结果的成本。

第三，增强自动实验矩阵。将 goal templates、ProjectMgr 和 vllmSweep 更紧密结合，让 agent 可以在用户确认边界内持续推进多阶段 sweep、profile 和 case 记录。

第四，完善经验检索指标。ProjectMgr 的自然语言经验和 modelSim 的结构化 case 可以结合使用，未来可评估 recall precision、helpful feedback 改进和跨模型 seed 成功率。

第五，推进复杂算子 co-design。按照 attention decomposition、complex replay、Triton schedule search、HIP translation、candidate comparison 和 rocProf/ISA feedback 的顺序，把 kernelLab 从简单 smoke op 扩展到真正有优化价值的 attention-adjacent 和 MoE 路线。

第六，推进通信优化路线。继续完善 commLab 的 collective analysis、communication benchmark、hardware baseline、collective replay 和 CUCo-inspired compute-communication fusion，保持它与 kernelLab 的职责边界。

第七，推进桌面式 workspace。用安全 artifact API 和窗口化前端降低多 artifact 对照成本，为 benchmark dashboard 和项目证据浏览打基础。

## 10. 结论

VAOForce 的价值不在于单个工具，而在于它把 LLM serving 优化所需的多类证据组织成一个本地 agent 工作台。它用 ProjectMgr 维护长期上下文，用容器内执行保证环境一致，用 vllmBench/vllmSweep 形成 serving 实验基础，用 torchProf/traceLens/codeScope/kernelLab 建立从 trace 到 kernel 的证据链，用 commLab 和 rocProf 扩展到通信和底层硬件解释，并用 modelSim 把经验转化为可查询、可验证的复用资产。

这种设计使 agent 不再只是给出建议，而是能够围绕项目、artifact、证据和验证结果推进复杂优化任务。对于 vLLM/ROCm 场景，VAOForce 提供了一条从 serving 参数到 operator、kernel、通信和经验复用的系统化路径。

## 参考资料

- `README.md`
- `AGENTS.md`
- `.hermes/plugins/README.md`
- `.hermes/plugins/*/plugin.yaml`
- `.hermes/plugins/modelSim/WORKFLOW.md`
- `skills/vllm-serving-optimization/SKILL.md`
- `skills/vllm_model_analysis/SKILL.md`
- `goal_templates/README.md`
- `goal_templates/vaoforce_goal_templates.json`
- `.cursor/plans/complex_op_kernels_5255452e.plan.md`
- `.cursor/plans/communication_lab_1ae1565a.plan.md`
- `.cursor/plans/desktop_workspace_6497e914.plan.md`
- `start.py`
- `~/.hermes/config.yaml`
