# Agentic Memory 使用指南

Agentic Memory（A-MEM）是一个可嵌入 LLM Agent 的 Python 记忆库。它把对话片段、用户偏好或任务记录保存为结构化笔记，通过 BM25 找回相关笔记，供应用组装到后续提示词中。它不是独立的 Agent，也不需要启动 HTTP 服务或外部数据库。

**从其他项目接入？** 请从 [外部项目接入教程](integration-guide.md) 开始，了解安装、真实 LLM 配置、跨进程恢复及工具接口封装。

## 项目功能

- **笔记管理**：新增、按 ID 读取、更新和删除笔记。正文之外可保存关键词、上下文、标签、时间和结构化链接。
- **元数据生成**：新增笔记时，LLM 可补全缺少的关键词、上下文和标签。也可以手动提供这些字段。
- **中英文元数据检索**：LLM 先提取查询的上下文、关键词、标签和分类，再使用进程内 BM25 索引按字段匹配。提取失败或没有可用字段时回退到原文检索，无需嵌入模型或向量数据库。
- **记忆演化**：新增笔记与历史笔记有词项重合时，LLM 可以为新笔记建立 `related` 链接，或更新相关历史笔记的标签和上下文。检索时可选择沿链接补充结果。
- **多种 LLM 后端**：支持 OpenAI、DeepSeek、OpenRouter、Ollama 和 SGLang。

**笔记和结构化链接保存在 SQLite，BM25 索引留在内存。** 默认数据库为当前工作目录下的 `memory.db`。重启后打开同一个文件即可恢复笔记、链接和检索；可用 `db_path` 或环境变量 `AGENTIC_MEMORY_DB_PATH` 指定路径。当前实现不迁移旧数据库 schema。

## 安装与快速开始

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，然后在项目根目录执行：

```bash
uv sync --locked
```

uv 按 `uv.lock` 同步项目环境，无需手动激活。项目依赖声明在 `pyproject.toml` 中；修改依赖时用 `uv add` 或 `uv remove`，并一并提交 `uv.lock`。

### 交互式命令行

先按 [LLM 后端配置](llm-configuration.md) 配置可用的模型，再执行 `uv run --locked agentic-memory --db-path ./project-memory.db`。启动时会发送一条不包含记忆内容的探测请求；如果模型无法正常响应，CLI 不会进入交互界面。使用自定义配置文件时加上 `--config ./config/llm_config.json`。

不传 `--db-path` 时，优先使用 `AGENTIC_MEMORY_DB_PATH`，否则使用当前目录的 `memory.db`。写入立即保存，重启时打开同一文件即可继续操作。

进入 `memory>` 提示符后，可执行以下命令（将示例中的 `ID` 替换为 `add`、`list` 或 `search` 返回的实际 ID）：

```text
help
add "用户喜欢用 Python 生成月度报表" --tags "用户偏好,报表"
list --limit 10 --offset 0
search "月度报表" -k 3
link SOURCE_ID TARGET_ID --relation related --both
links SOURCE_ID
unlink SOURCE_ID TARGET_ID --both
show ID
update ID --content "用户喜欢用 Pandas 生成月度报表" --tags "报表"
delete ID
exit
```

用 `help update` 等命令查看参数；含空格的正文或检索词请加引号。`add` 和 `update` 均接受 `--keywords`、`--tags`、`--context` 和 `--category`；列表字段用英文逗号分隔，`update ID --tags ""` 可以清空标签。`link` 支持 `related` 和 `conflict`，`--both` 同时维护反向链接。删除时需输入 `y` 或 `yes` 确认，直接回车会取消。用 `search --agentic "月度报表"` 可以用已保存的关联笔记补充 BM25 结果。

在交互终端中，按 ↑ 调出较早的命令，按 ↓ 返回较新的命令；可编辑后再按回车执行。历史只保留在本次会话的内存中，不会写入磁盘。新增时，新笔记及匹配的历史笔记可能发送给所配置的 LLM 后端。

### 合并记忆库

合并是独立于交互式命令的非交互式子命令。它读取两个现有 SQLite
数据库，识别相同、相关和冲突的笔记，并把结果写入新的数据库：

```bash
# 先审阅候选，不修改 C.db；把候选决策保存到 plan.json
uv run --locked agentic-memory merge A.db B.db --output C.db \
  --dry-run --decisions plan.json

# 编辑 plan.json 后应用同一份计划
uv run --locked agentic-memory merge A.db B.db --output C.db \
  --decisions plan.json
```

`--decisions` 是可选的；dry-run 默认写入 `C.db.decisions.json`，不带决策文件
正式运行则重新分类。`--top-k`（默认 5）限制每条笔记从另一库召回的候选数。
`--config FILE` 用于指定 LLM 配置；使用远程模型时，候选笔记和相关上下文会
发送给该服务。**源库必须使用当前 schema，旧库不迁移。** 源库不会被修改，
目标库和 dry-run 决策文件都应使用未占用的路径。

可将 `relation` 改为 `duplicate`（重生成一条）、`related`（建立双向链接）、
`conflict`（建立双向链接并分别重写，保留各自 `category`）或 `none`（不建立链接）。
人工改判时将 `status` 设为 `resolved`、`decision_source` 设为 `manual`；
`pending` 只用于尚未分类的 `none`。只有 `duplicate` 可用 `canonical_side` 指定
`left` 或 `right`，否则留 `null`。不要修改候选 ID、笔记引用或源库指纹。
正式运行会复用分类，仍调用 LLM 生成新正文；生成失败会保留原文或代表笔记并
标记待处理。源数据发生变化时，请用新路径重新 dry-run。

计划中的单个候选示例（字段名和形状固定）如下：

```json
{
  "candidate_id": "cand-0001",
  "left": {"side": "a", "id": "left-note-id"},
  "right": {"side": "b", "id": "right-note-id"},
  "relation": "conflict",
  "confidence": 0.87,
  "reason": "两条笔记描述同一设置但值不同",
  "status": "resolved",
  "decision_source": "llm",
  "canonical_side": null
}
```

也可以不经过 CLI，在 Python 中直接调用 `merge_memory_libraries`；完整参数
和返回值见 [API 参考](api.md#记忆库合并)。

### 使用模拟模型运行测试

```bash
uv run --locked python -m unittest tests.test_cli tests.test_retrievers tests.test_memory_system tests.test_merge -v
```

这些测试用测试替身代替 LLM，使用真实 BM25 验证排序、中文检索、元数据命中、更新和删除，不需要 API Key 或模型服务。

### 接入应用：增删改查

先按 [LLM 后端配置](llm-configuration.md) 选择模型。未使用配置文件时，默认后端为 OpenAI，模型为 `gpt-4o-mini`，需在环境中提供 `OPENAI_API_KEY`。然后在同一个实例上写入和查询：

```python
from agentic_memory.memory_system import AgenticMemorySystem

memory = AgenticMemorySystem(db_path="./memory.db")
note_id = memory.add_note(
    "用户偏好用 Python 编写月度数据分析脚本。",
    keywords=["Python", "数据分析"],
    context="用户的工作习惯",
    tags=["报表自动化"],
)

note = memory.read(note_id)
if note is not None:
    print(note.content, note.tags)

for hit in memory.search("Python 数据分析", k=3):
    print(hit["score"], hit["content"])

memory.update(note_id, tags=["月度汇总"])
assert memory.search("月度汇总")[0]["id"] == note_id
assert memory.delete(note_id)
assert memory.read(note_id) is None
memory.close()  # 也可使用 with AgenticMemorySystem(...) as memory:
```

构造实例时会验证所选 LLM 后端。若数据库为空且首条笔记提供了完整元数据，这次新增不会额外请求模型。若省略元数据，例如 `memory.add_note("用户喜欢用 Pandas 生成汇总表。")`，系统会调用 LLM 补全。即使填写完整，新增笔记只要命中历史笔记，也仍可能因演化而调用 LLM。

配置好真实后端后，可按 [LLM 配置说明](../config/README.md#验证真实-llm) 验证首条笔记的元数据提取。

## 开发与验证

```bash
uv run --locked python -m unittest discover -v
```

测试覆盖交互式命令行、笔记增删改查、BM25 排序与中文检索、演化后的索引更新，以及部分后端行为。外部请求使用模拟，不需要真实凭据或运行中的 SGLang 服务。

| 位置 | 内容 |
| --- | --- |
| [`agentic_memory/memory_system.py`](../agentic_memory/memory_system.py) | 笔记对象、增删改查、检索结果组装、LLM 元数据提取与演化 |
| [`agentic_memory/retrievers.py`](../agentic_memory/retrievers.py) | 分词、内存索引与 BM25 排序 |
| [`agentic_memory/llm_controller.py`](../agentic_memory/llm_controller.py) | 配置加载、后端选择与调用适配 |
| [`tests/`](../tests/) | 单元测试及 [SGLang 测试说明](../tests/SGLANG_TESTS.md) |

下一步：[LLM 后端配置与排错](llm-configuration.md) · [API 与运行机制](api.md)。研究背景参见 [A-MEM 论文](https://arxiv.org/abs/2502.12110)；论文结果复现请使用[对应的实验仓库](https://github.com/WujiangXu/AgenticMemory)。
