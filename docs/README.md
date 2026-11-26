# Agentic Memory 使用指南

Agentic Memory（A-MEM）是一个可嵌入 LLM Agent 的 Python 记忆库。它把对话片段、用户偏好或任务记录保存为结构化笔记，通过 BM25 找回相关笔记，供应用组装到后续提示词中。它不是独立的 Agent，也不需要启动 HTTP 服务或外部数据库。

**从其他项目接入？** 请从 [外部项目接入教程](integration-guide.md) 开始，了解安装、真实 LLM 配置、跨进程恢复及工具接口封装。

## 项目功能

- **笔记管理**：新增、按 ID 读取、更新和删除笔记。正文之外可保存关键词、上下文、标签、时间和指向其他笔记的链接。
- **元数据生成**：新增笔记时，LLM 可补全缺少的关键词、上下文和标签。也可以手动提供这些字段。
- **中英文元数据检索**：LLM 先提取查询的上下文、关键词、标签和分类，再使用进程内 BM25 索引按字段匹配。提取失败或没有可用字段时回退到原文检索，无需嵌入模型或向量数据库。
- **记忆演化**：新增笔记与历史笔记有词项重合时，LLM 可以为新笔记建立链接，或更新相关历史笔记的标签和上下文。检索时可选择沿链接补充结果。
- **多种 LLM 后端**：支持 OpenAI、DeepSeek、OpenRouter、Ollama 和 SGLang。

**笔记保存在 SQLite，BM25 索引留在内存。** 默认数据库为当前工作目录下的 `memory.db`。重启后打开同一个文件即可恢复笔记和检索；可用 `db_path` 或环境变量 `AGENTIC_MEMORY_DB_PATH` 指定路径。旧版本仅在内存中且未导出的笔记无法恢复。

## 安装与快速开始

在项目根目录执行。包元数据声明 Python `>=3.8`；实际可用的依赖版本由包管理器按 Python 版本解析。

```bash
python -m venv .venv
source .venv/bin/activate  # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -e .
```

不需要可编辑安装时可用 `python -m pip install .`。如果使用 uv，可执行 `uv sync`，再用 `uv run python ...` 运行下列脚本。

### 不配置模型：验证检索

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True python -m unittest tests.test_retrievers tests.test_memory_system -v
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

如果数据库为空，上例的首条笔记提供了完整元数据，因此不会发出 LLM 请求，但构造实例时仍会初始化所选后端。若省略元数据，例如 `memory.add_note("用户喜欢用 Pandas 生成汇总表。")`，系统会尝试调用 LLM 补全。即使填写完整，新增笔记只要命中历史笔记，也仍可能因演化而调用 LLM。

配置好真实后端后，可按 [LLM 配置说明](../config/README.md#验证真实-llm) 验证首条笔记的元数据提取。

## 开发与验证

```bash
LITELLM_LOCAL_MODEL_COST_MAP=True python -m unittest discover -v
```

环境变量设置用于让 LiteLLM 使用本地模型价目表；在 PowerShell 中，可先运行 `$env:LITELLM_LOCAL_MODEL_COST_MAP = 'True'`，再运行测试命令。测试覆盖笔记增删改查、BM25 排序与中文检索、演化后的索引更新，以及部分后端行为。外部请求使用模拟，不需要真实凭据或运行中的 SGLang 服务。

| 位置 | 内容 |
| --- | --- |
| [`agentic_memory/memory_system.py`](../agentic_memory/memory_system.py) | 笔记对象、增删改查、检索结果组装、LLM 元数据提取与演化 |
| [`agentic_memory/retrievers.py`](../agentic_memory/retrievers.py) | 分词、内存索引与 BM25 排序 |
| [`agentic_memory/llm_controller.py`](../agentic_memory/llm_controller.py) | 配置加载、后端选择与调用适配 |
| [`tests/`](../tests/) | 单元测试及 [SGLang 测试说明](../tests/SGLANG_TESTS.md) |

下一步：[LLM 后端配置与排错](llm-configuration.md) · [API 与运行机制](api.md)。研究背景参见 [A-MEM 论文](https://arxiv.org/abs/2502.12110)；论文结果复现请使用[对应的实验仓库](https://github.com/WujiangXu/AgenticMemory)。
