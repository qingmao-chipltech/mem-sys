# LLM 配置

复制 `llm_config.json.example` 为 `llm_config.json`，填写 API Key，并通过
`backend` 选择 `openai` 或 `deepseek`。两者都支持自定义 `base_url`、模型和
API Key，使用 OpenAI 兼容的 Chat Completions 接口。

如果接口报 `400: This response_format type is unavailable now`，且支持
JSON Object 模式，在当前 `providers.<backend>` 下设置
`"response_format": "json_object"`。这会用于元数据提取和记忆演化；
不设置时保留原来的 `json_schema` 请求格式。

```bash
cp config/llm_config.json.example config/llm_config.json
```

## 验证真实 LLM

配置完成后，将以下示例保存为 `verify_llm.py`，在项目根目录运行 `uv run --locked python verify_llm.py`。首条笔记未提供元数据，因此会调用配置中的 LLM；这只验证元数据提取，不测试演化。

```python
from agentic_memory.memory_system import AgenticMemorySystem

memory = AgenticMemorySystem(config_path="config/llm_config.json")
note_id = memory.add_note("用户喜欢用 Python 生成月度汇总表。")
note = memory.read(note_id)
print(note.keywords, note.context, note.tags)

if not (note.keywords or note.tags or note.context not in ("", "General")):
    raise RuntimeError("未生成元数据，请检查后端配置和服务日志。")
```

示例中的配置路径相对于当前目录，请从项目根目录运行，或改用绝对路径。
