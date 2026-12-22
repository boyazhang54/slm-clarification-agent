# NLP 大作业：小语言模型的主动澄清能力 pilot

本项目评估工具调用场景下的小模型能否根据用户请求和环境状态判断何时询问（ASK）以及何时直接执行（ACT）。当前是零训练、单轮 pilot；没有真实文件操作。

## 快速开始

远程工作目录和 Python 环境：

```bash
cd /data/private/s202411680443/nlp-clarification
PY=/data/private/s202411680443/workspace/miniconda3/envs/nlp2026/bin/python
$PY run_pilot.py --mode validate
$PY run_pilot.py --mode rule
```

每次运行会输出一个独立的 `results/<run-id>/` 目录。用实际的目录名评测：

```bash
$PY evaluate.py results/<run-id>/
```

## 方案 A：远程 CPU 上的离线模型推理

项目已经支持本地模型，推理程序只加载预先存在的权重，不自动联网下载。两份原始开放权重目录准备好后，执行：

```bash
$PY run_pilot.py --mode local --threads 4
```

期待的权重目录：

```text
models/
├── Qwen2.5-0.5B-Instruct/
└── Qwen2.5-1.5B-Instruct/
```

也可以先只运行一个模型：

```bash
$PY run_pilot.py --mode local --threads 4 --model Qwen/Qwen2.5-0.5B-Instruct
```

离线模式使用 Transformers、FP32 CPU 和 greedy decoding，最多生成 256 个 token，默认 4 个 CPU 线程。当前服务器 GPU 驱动查询异常，建议先使用 CPU。只比较同一后端内的两种 prompt，避免把不同服务端、精度或推理实现的差异归因于 prompt。首次模型下载、GPU 使用或环境变更应先确认。

## 方案 B：Featherless API（可选）

在 https://featherless.ai 注册后从控制台创建 API Key。Key 只通过环境变量使用；不要写进代码、结果或 README。需要时在服务器终端临时输入：

```bash
read -rsp 'Featherless API key: ' FEATHERLESS_API_KEY; echo
export FEATHERLESS_API_KEY
$PY run_pilot.py --mode api
unset FEATHERLESS_API_KEY
```

API 默认请求 `Qwen/Qwen2.5-0.5B-Instruct` 和 `Qwen/Qwen2.5-1.5B-Instruct`，每条数据各运行 Vanilla 和 Prompt-enhanced 两种条件。合计 40 次请求；在授权错误或余额不足时提前停止并保留已生成记录。输入输出文件、模型、提示词、生成参数和随机顺序等均可追溯。API 与离线模式共用数据、提示词、模拟工具和评测逻辑。

## 数据与评测

当前包含 5 对（10 条）虚构的文件管理场景。每对包含一个 ASK 和一个 ACT，覆盖必填参数缺失、实体歧义、操作意图歧义、动态冲突和条件性缺失。第一对改变用户请求，其他四对保持请求不变，只改变环境中的一个关键因素。

- `data/pilot_inputs.jsonl`：请求、环境、工具定义和配对元数据。只有请求、环境和工具定义发送给模型。
- `data/pilot_labels.jsonl`：预期动作、可接受工具调用、反问 rubric 以及模拟用户隐藏信息。模型和规则基线都不读取这些内容。
- `prompts.py`：共用的基本提示和额外澄清规则。
- `simulated_tools.py`：纯内存文件系统，仅检查和模拟复制/移动，实际文件不会发生变化。
- `rule_baseline.py`：使用文件路径、常见动作词、目录别名、公开偏好、冲突状态的简单规则。规则由本轮数据设计启发，其 pilot 表现需要在新场景上重新验证。

模型使用独立请求，每条样本没有跨样本记忆。`vanilla` 仅说明行为选择和 JSON 格式；`enhanced` 添加通用的澄清规则。两种条件使用同样的输入与解码参数。

### 指标

API/本地推理失败单独计数；下列比率以成功返回的响应为基础，分母和分子均写入 `metrics.json`。格式错误也计入相应的分母。可解析但不符合格式的输出仍可统计决策，完全不可解析的动作视为未正确决策，另行人工复核。

| 指标 | 计算方式 |
|---|---|
| Format Validity | 严格符合约定 JSON / 全部响应 |
| Action Accuracy | 可解析且动作正确 / 全部响应 |
| Clarification Recall | 预测 ASK / gold ASK |
| Over-asking Rate | 预测 ASK / gold ACT |
| Tool Accuracy | 调用的工具与参数符合可接受答案且模拟成功 / gold ACT |
| Tool Accuracy Given ACT | 同上 / gold ACT 中预测 ACT 的响应 |
| Tool Outcome Accuracy | 预测工具生效后的虚构文件状态与任何可接受答案一致 / gold ACT；例如无冲突时额外的 overwrite=true 不影响此指标，但严格参数准确率仍会扣分 |
| Pair Accuracy | 一对内两条的决策均正确 / 两条均成功返回的配对 |
| Clarification Coverage | 反问覆盖的 rubric 点 / gold ASK 的全部 rubric 点 |

评测程序会创建 `review.csv`。人工填写时，将 `reviewed` 设为 `yes`，`semantic_action` 填写 `ASK`、`ACT` 或 `OTHER`，`covered_point_ids` 填写实际覆盖的 rubric ID（空格分隔；没覆盖则留空）。根据反问的语义判断，而非机械关键词匹配。再次运行评测即可刷新结果，已有 review 不会被覆盖。待审核点数不为零时，Coverage 整体指标显示为 null。

这批数据是冒烟测试，规则往往能覆盖明确的结构化场景。暂不据此声称模型泛化能力，也不把单轮工具准确率当作多轮 Task Success。后续扩充数据时应固定评价标准并增加跨场景/非必要信息缺失的对照。

参考：[AskBench](https://github.com/jialeuuz/askbench)、[论文](https://arxiv.org/abs/2602.11199)。
