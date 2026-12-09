# Agentic Memory 使用指南

Agentic Memory（A-MEM）是一个可嵌入 LLM Agent 的 Python 记忆库。它把对话片段、用户偏好或任务记录保存为结构化笔记，通过 BM25 找回相关笔记，供应用组装到后续提示词中。它不是独立的 Agent，也不需要启动 HTTP 服务或外部数据库。

**从其他项目接入？** 请从 [外部项目接入教程](integration-guide.md) 开始，了解安装、真实 LLM 配置、跨进程恢复及工具接口封装。

## 项目功能

- **笔记管理**：新增、按 ID 读取、更新和删除笔记。正文之外可保存关键词、上下文、标签、时间和指向其他笔记的链接。
- **元数据生成**：新增笔记时，LLM 可补全缺少的关键词、上下文和标签。也可以手动提供这些字段。
- **中英文元数据检索**：LLM 先提取查询的上下文、关键词、标签和分类，再使用进程内 BM25 索引按字段匹配。提取失败或没有可用字段时回退到原文检索，无需嵌入模型或向量数据库。
- **记忆演化**：新增笔记与历史笔记有词项重合时，LLM 可以为新笔记建立链接，或更新相关历史笔记的标签和上下文。检索时可选择沿链接补充结果。
- **两库合并**：将两个 SQLite 记忆库合并到新文件，支持预览、审核决策以及自定义跨库建链条件。
- **多种 LLM 后端**：支持 OpenAI、DeepSeek、OpenRouter、Ollama 和 SGLang。

**笔记保存在 SQLite，BM25 索引留在内存。** 默认数据库为当前工作目录下的 `memory.db`。重启后打开同一个文件即可恢复笔记和检索；可用 `db_path` 或环境变量 `AGENTIC_MEMORY_DB_PATH` 指定路径。旧版本仅在内存中且未导出的笔记无法恢复。

## 安装与快速开始

先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，然后在项目根目录执行：

```bash
uv sync --locked
```

uv 按 `uv.lock` 同步项目环境，无需手动激活。项目依赖声明在 `pyproject.toml` 中；修改依赖时用 `uv add` 或 `uv remove`，并一并提交 `uv.lock`。

### 交互式命令行

先按 [LLM 后端配置](llm-configuration.md) 配置可用的模型，再执行 `uv run --locked agentic-memory --db-path ./project-memory.db`。启动时会发送一条不包含记忆内容的探测请求；如果模型无法正常响应，CLI 不会进入交互界面。使用自定义配置文件时加上 `--config ./config/llm_config.json`。如果希望为本次会话设置默认建链规则，可使用 `--link-condition`。

不传 `--db-path` 时，优先使用 `AGENTIC_MEMORY_DB_PATH`，否则使用当前目录的 `memory.db`。写入立即保存，重启时打开同一文件即可继续操作。

进入 `memory>` 提示符后，可执行以下命令（将示例中的 `ID` 替换为 `add`、`list` 或 `search` 返回的实际 ID）：

```text
help
add "用户喜欢用 Python 生成月度报表" --tags "用户偏好,报表" --link-condition "仅当历史记忆也讨论报表自动化时才建立链接"
list --limit 10 --offset 0
search "月度报表" -k 3
show ID
update ID --content "用户喜欢用 Pandas 生成月度报表" --tags "报表"
update ID --links OTHER_ID
update ID --links ""
delete ID
help merge
exit
```

用 `help update` 等命令查看参数；含空格的正文或检索词请加引号。`add` 和 `update` 均接受 `--keywords`、`--tags`、`--context`、`--category` 和 `--links`；`add` 额外接受 `--link-condition`，用于覆盖本次新增的建链条件。列表字段用英文逗号分隔。`update` 不带 `--links` 时保留原出链；带 `--links` 时替换全部出链，部分无效时记录警告并保留有效目标，全部无效时拒绝本次更新，只有 `--links ""` 才显式清空。删除时需输入 `y` 或 `yes` 确认。用 `search --agentic "月度报表"` 可以沿已有链接补充 BM25 结果。

在交互终端中，按 ↑ 调出较早的命令，按 ↓ 返回较新的命令；可编辑后再按回车执行。历史只保留在本次会话的内存中，不会写入磁盘。新增时，新笔记及匹配的历史笔记可能发送给所配置的 LLM 后端。

### 使用模拟模型运行测试

```bash
uv run --locked python -m unittest tests.test_cli tests.test_retrievers tests.test_memory_system -v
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
    link_condition_prompt="仅当历史记忆也讨论报表自动化时才建立链接。",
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

`link_condition_prompt` 是传给记忆演化模型的额外建链规则。它只约束是否执行 `strengthen`，不改变候选召回范围，也不影响手工传入的 `links`。构造函数中的默认规则可被单次 `add_note` 参数覆盖；未设置时使用系统原有的通用关系判断。`memory_links` 是链接主表，`memories.links` 是同步缓存；非法目标会被忽略并写入 warning。

配置好真实后端后，可按 [LLM 配置说明](../config/README.md#验证真实-llm) 验证首条笔记的元数据提取。

## 库级背景

`background` 随 SQLite 文件保存，默认为空。交互会话可使用 `background show`、`background set --file ./background.md`（UTF-8）和 `background clear`。Python 可用 `get_background()` 读取、`set_background(text)` 修改、`set_background("")` 清空。修改只影响之后的 LLM 请求，不回写旧笔记或链接。远程模型会收到背景，请勿写入密钥或不宜外发的信息。

## 合并两个 SQLite 记忆库

合并将两个源库写入一个新数据库，不修改源库。`--link-condition` 让模型只在满足指定条件时为 `related` 或 `conflict` 的跨库候选对新建双向链接；它不改变候选召回、去重、冲突改写或源库已有链接。

在 `memory>` 提示符下，可用 `help merge` 查看参数，也可用 `help add` / `help update` 查看 `--links`。合并沿用当前会话的 LLM 配置，不会切换当前打开的数据库：

```text
merge a.db b.db --output merged.db --background-file ./background.md --link-condition "仅当两条记忆属于同一项目时才建立链接。"
```

省略 `--link-condition` 时继承启动会话时设置的默认规则；用 `--link-condition ""` 可对本次合并禁用该规则。若没有设置默认规则，则按原有方式建链。
合并输出会报告 `imported_legacy_links`、`skipped_orphan_links` 和 `skipped_self_links`。合并产生的 `related` / `conflict` 链接为双向关系；普通 `--links` 和 API links 保持单向。

也可以不进入交互会话，直接运行：

```bash
uv run --locked agentic-memory --merge a.db b.db --output merged.db \
  --background-file ./background.md \
  --link-condition '仅当两条记忆属于同一项目时才建立链接。'
```

非交互模式可用 `--config ./memory-llm.json` 指定 LLM 配置。两种模式都必须显式提供 `--background-file`，文件内容不得为空；不会从源库或当前会话继承。可加 `--dry-run --decisions review.json` 先生成决策。审核后，去掉 `--dry-run`，提供同一背景和同一个 `--decisions review.json` 执行合并。背景变更或决策来自不含背景摘要的旧版本时，必须重新预审。复用的决策不会因传入新的建链条件而重新判断；如需更换规则，请重新运行 `--dry-run`。详见 [合并 API](api.md#合并两个记忆库)。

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
