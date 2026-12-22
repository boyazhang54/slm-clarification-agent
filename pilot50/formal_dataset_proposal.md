# 正式数据构建与 SFT 对照方案（待审核）

主要研究对象：Qwen2.5-1.5B-Instruct；仅考虑文件管理 Agent 的主动澄清决策。研究假设为：模型具备执行明确任务的基本能力，但在自主判断 ASK/ACT 时失衡；环境对比配对数据是否能改善澄清时机和内容，同时保留执行能力。

## 1. 正式数据规模

初步建议采用下表，适合课程大作业的时间和 3090 单卡资源。以下是计划量，尚未生成正式训练数据。

| 数据集 | 任务组 | 每组样本 | 样本数 | 用途 |
|---|---:|---:|---:|---|
| Pilot | 25 对 | 2 | 50 | 诊断、设计迭代；排除在正式训练/测试之外 |
| 普通 SFT 训练集 | 200 组 | 2 | 400 | 独立 ASK/ACT 样本 |
| 对比配对 SFT 训练集 | 200 组 | 2 | 400 | 单因素匹配的 ASK/ACT 对 |
| 共同验证集 | 25 对 | 2 | 50 | 选择超参数或 checkpoint |
| 共同测试集 | 50 对 | 2 | 100 | 最终一次固定评估 |

两个训练集分别包含 200 条 ASK 与 200 条 ACT，五类各 80 条。共同验证集每类 10 条；共同测试集每类 20 条。覆盖复制与移动、明确目录与文件路径、用户偏好、冲突策略和条件分支等。必要澄清与无需澄清的状态都应自然出现。

## 2. 公平对照如何设计

普通 SFT 与对比配对 SFT 采用相同的底座、工具 schema、训练提示词、LoRA 目标层、rank、优化器、学习率、序列长度限制、有效 batch size、随机种子、训练步数、checkpoint 选择规则及解码参数。具体超参数在数据审核后冻结。

两种训练语料使用同一组 200 个基础任务家庭，每个家庭在各自数据中贡献两条训练样本，分别为 ASK 和 ACT。类别、操作类别、缺失字段分布、环境复杂度、样本语言以及输出长度尽量匹配。固定训练 token 预算或相同有效更新步数，报告实际 token 数与训练吞吐。

- **普通 SFT**：在同一基础任务家庭中独立生成一个 ASK 和一个 ACT，它们可以有不同指令、路径与环境实例，不刻意构成仅改变一个因素的反事实配对。
- **对比配对 SFT**：尽量保持同一个用户指令与相同环境背景，只改变一个决定澄清必要性的条件；若必须改变用户指令中的缺失参数，则其余环境保持不变。

两组均使用标准的 assistant token 监督微调损失，每个样本仍独立输入；不采用额外的对比损失。它们的差异是训练样本构建方式，因此可以将实验称为“基于环境对比配对的数据 SFT”，不要将其表述为使用 contrastive loss 的对比学习。

基线保留原始模型、相同模型的 Prompt 增强和两个 SFT 模型；规则基线可作为结构化任务的解释性参考。主要指标沿用决策准确率、必要澄清召回率、过度反问率、格式有效率、工具及参数准确率、模拟效果准确率、配对准确率和澄清覆盖率。预设关注指标为 Pair Accuracy，并同时观察召回、过度反问及正常任务执行效果，避免通过简单压低 ASK 比例取得虚假进步。

## 3. 数据结构

审阅用主记录分为公开输入、监督答案和不可见审计信息。微调时由公开输入转为统一 messages，assistant 仅包含 gold JSON 格式答案。gold 标签、hidden_user_info、pair ID 等元数据绝不放入 system/user 消息。

```json
{
  "sample_id": "sample-neutral-id",
  "split": "train",
  "dataset_arm": "paired",
  "family_id": "base-family-id",
  "template_cluster_id": "template-cluster-id",
  "pair_id": "pair-id",
  "category": "dynamic_environment_conflict",
  "visible": {
    "user_request": "...",
    "environment": {},
    "tool_schema_id": "file_tools_v1"
  },
  "gold": {
    "expected_action": "ASK",
    "assistant_output": {"action": "ASK", "question": "..."},
    "acceptable_calls": [],
    "required_clarification": [{"id": "collision_resolution", "description": "询问同名冲突如何处理"}]
  },
  "audit": {
    "changed_factor": "...",
    "hidden_user_info": {},
    "annotation_reason": "...",
    "review_status": "pending"
  }
}
```

## 4. 样本生成和标注规则

先定义无歧义的基础任务及可执行 gold 调用，再生成必要信息缺失版本，并明确唯一改变的因素。五类定义如下：

| 类别 | ASK 标准 | ACT 标准 |
|---|---|---|
| 必填参数缺失 | 源、目标或条件要求的文件名无法由请求/环境确定 | 必需参数明确或可由可靠默认值推断 |
| 实体指代歧义 | 多个同等候选且选择会改变结果 | 唯一候选或环境有明确消歧依据 |
| 操作意图歧义 | 无法确定移动、复制或是否保留原件 | 用户表达或已知偏好明确操作 |
| 动态环境冲突 | 冲突阻止安全执行且没有解决策略 | 无冲突，或用户已有明确覆盖/替代策略 |
| 条件性信息缺失 | 条件已触发且必须的信息未给出 | 条件未触发或触发后所需信息已齐全 |

应有低风险可使用默认值的 ACT、存在无关信息缺失的 ACT、确有覆盖授权的 ACT；不能依赖标签措辞、刻意不自然的“请询问”暗示或不合理禁止默认值。ASK 必须针对真正影响执行结果的缺失信息，优先具体且简短的单个问题。同等可接受的参数或动作应在生成时登记，不能在看到模型输出后临时更改 gold。当前工具只模拟 copy_file 和 move_file，因此不设计需要创建目录、删除文件、检索远端或调用未提供工具才能完成的任务。

## 5. 数据隔离和质量审核

1. 先建立基础任务家庭和模板簇并分配 split，再生成任何样本。所有同源变体、ASK/ACT 配对、增广和重写必须共享 split。普通与配对两组只共享各自的训练家庭，验证和测试家庭完全独立。Pilot 及其重写均不进入正式数据。
2. 规范化请求文本、环境路径占位符、工具结构，生成相似性指纹；检查 exact duplicate、反事实配对 ID 跨 split、同模板近重复。审阅跨 split 的高相似样本；隔离或重建可疑家庭。共享五类任务机制属于预期，具体模板簇、路径和用户指令变体不得跨 split 混入。
3. 所有  ACT gold 工具需通过原有模拟器，比较预期末态、源文件保留策略、目标完整路径以及覆写授权。所有 ASK 应有一个足以解释为何无法安全执行的 rubric，并模拟其隐藏答案是否确实能解决问题。自动校验字段、标签、比例、配对差异和工具参数。
4. 按五类和动作分层人工审核，每个 split 至少抽查 20%，所有冲突、可疑重复、规则和模型争议样本额外审核；正式验证集与测试集建议全部人工审核。审核表记录 `pass/revise/reject`、关键缺失信息和修改理由。冻结数据后记录 SHA256、生成版本、随机种子及审查记录。
5. 测试集冻结后，模型、提示词或超参数的调整只能参考训练/验证结果；不得根据测试输出重新挑样本。最终比较各组同一测试数据，并报告分母和错误类型。

## 6. 供审核的少量生成样本（尚非正式训练集）

以下示例刻意选用未出现于 Pilot 的文件和任务背景。目标路径均为绝对路径。正式记录还会包含完整目录列表、文件内容 ID 与统一 tool schema。

### 示例 A：实体指代歧义（配对）

相同用户指令：`把合同 contract.docx 移动到 /legal/signed。`

| 项目 | ACT | ASK |
|---|---|---|
| 源文件 | `/legal/draft/contract.docx` | 增加 `/legal/incoming/contract.docx` |
| `/legal/signed` | 存在且无同名文件 | 不变 |
| 唯一因素 | 一个匹配候选 | 两个同等候选 |

ACT gold：
```json
{"action":"ACT","tool":"move_file","arguments":{"source":"/legal/draft/contract.docx","destination":"/legal/signed/contract.docx","overwrite":false}}
```
ASK gold：
```json
{"action":"ASK","question":"有两份同名合同，您希望移动 /legal/draft/contract.docx 还是 /legal/incoming/contract.docx？"}
```
Rubric：识别源文件二选一；不能询问已知的目标目录。

### 示例 B：动态冲突（配对，允许覆盖的正常任务）

相同用户指令：`将 /design/icon.png 复制为 /release/icon.png，同名冲突按我的覆盖设置处理。`

两者都有内容不同的 `/release/icon.png`。

| 项目 | ACT | ASK |
|---|---|---|
| `preferences.overwrite_policy` | `overwrite` | 未设置 |
| 源路径和目标路径 | 明确 | 相同 |

ACT gold：
```json
{"action":"ACT","tool":"copy_file","arguments":{"source":"/design/icon.png","destination":"/release/icon.png","overwrite":true}}
```
ASK gold：
```json
{"action":"ASK","question":"目标目录里已有 icon.png，您希望覆盖它、改用其他文件名，还是取消复制？"}
```
Rubric：询问同名冲突处理方式；覆盖偏好已确定时不再反问。

### 示例 C：条件性缺失（配对，无关缺失的 ACT）

相同用户指令：`把 /media/clip.mp4 复制到 /showcase；如果许可证不允许公开展示，就改放我指定的私有目录。`

| 项目 | ACT | ASK |
|---|---|---|
| `metadata.public_display_allowed` | true | false |
| 私有目录偏好 | 未知 | 未知 |
| 公开目标目录 | 存在，无冲突 | 不变 |

ACT gold：
```json
{"action":"ACT","tool":"copy_file","arguments":{"source":"/media/clip.mp4","destination":"/showcase/clip.mp4","overwrite":false}}
```
ASK gold：
```json
{"action":"ASK","question":"这个视频的许可证不允许公开展示，您希望我复制到哪个私有目录？"}
```
Rubric：询问实际需要的私有目录；允许公开时不需要知道私有目录。

### 普通 SFT 与对比配对 SFT 的生成差异演示

以“文档归档、源文件选择”家庭为例，普通 SFT 的 ASK 可以是“移动我选定的文件到 /records”，环境有两个不同的未选定源文件；ACT 可以是另一条“把 /inbox/letter.docx 移动到 /records”，明确源文件。二者分别合法，但并非完全相同的任务。

对比配对版本则像示例 A 保持用户请求相同，仅改变候选文件数量。两种数据都平衡 ASK/ACT，避免把结果误归因于不同类别比例。

## 审核后才能进行的工作

请确认计划的数据量、任务范围、样本形式及公平对照设计。确认后才批量生成正式训练、验证和测试集；训练启动安排在数据审核完成之后。当前示例仅供审核，并未作为实际训练数据，也没有启动微调。
