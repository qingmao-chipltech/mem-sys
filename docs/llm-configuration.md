# LLM 后端配置与排错

[返回使用指南](README.md)

LLM 用于新增笔记、查询预处理时的元数据提取以及记忆演化，BM25 打分在本地执行。模型需要支持所选后端的结构化 JSON 输出。使用远程服务时，查询原文和新笔记正文会在元数据提取时发送给该服务；演化请求还会发送命中的历史笔记正文及其部分元数据。非空库背景也会随这些业务请求发送，合并请求则发送指定的目标库背景。不要在背景、笔记或查询中包含不宜发送给模型服务的敏感数据。

## 选择后端

| `llm_backend` | 模型示例 | 凭据或服务要求 |
| --- | --- | --- |
| `openai` | `gpt-4o-mini` | 使用 `api_key` 或 `OPENAI_API_KEY`；可在配置文件中指定兼容接口的 `base_url` |
| `deepseek` | `deepseek-chat` | 使用 `api_key` 或 `DEEPSEEK_API_KEY`，未获得密钥时 OpenAI 兼容客户端还会查找 `OPENAI_API_KEY`；默认地址 `https://api.deepseek.com/v1` |
| `openrouter` | `openai/gpt-4o-mini` | 使用 `api_key` 或 `OPENROUTER_API_KEY`；LiteLLM 模型名前缀 `openrouter/` 会自动补齐；显式或文件传入的密钥也会写入当前进程的 `OPENROUTER_API_KEY` |
| `ollama` | `llama2` | 需安装 Python 包 `ollama`，并启动 Ollama 服务、拉取所选模型。通过 LiteLLM 的 `ollama_chat/` 路由调用 |
| `sglang` | `meta-llama/Llama-3.1-8B-Instruct` | 需先启动 SGLang 模型服务。客户端请求 `http://localhost:30000/generate`，用 `sglang_host` 和 `sglang_port` 可修改地址；`llm_model` 不会控制服务器加载哪个模型 |

可通过代码选择后端（每个例子独立运行，先设置相应环境变量或启动服务）：

```python
from agentic_memory.memory_system import AgenticMemorySystem

deepseek = AgenticMemorySystem(llm_backend="deepseek", llm_model="deepseek-chat")
router = AgenticMemorySystem(llm_backend="openrouter", llm_model="openai/gpt-4o-mini")
```

DeepSeek 示例如果需要 `json_object`，请按下节使用 JSON 配置。对本地 Ollama，启动 Ollama 服务并执行 `ollama pull llama2`，然后用 `uv run --locked --with ollama python your_script.py` 运行使用 `AgenticMemorySystem(llm_backend="ollama", llm_model="llama2")` 的脚本。使用 CLI 时同样可在 `uv run` 中加上 `--with ollama`。

用 uv 单独启动 SGLang 服务，不将服务端依赖加入记忆项目；具体硬件及下载权限由选用的模型决定：

```bash
uv run --no-project --with 'sglang[all]' python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --host 127.0.0.1 --port 30000
```

```python
from agentic_memory.memory_system import AgenticMemorySystem

memory = AgenticMemorySystem(
    llm_backend="sglang",
    llm_model="meta-llama/Llama-3.1-8B-Instruct",
    sglang_host="http://127.0.0.1",
    sglang_port=30000,
)
```

## 使用 JSON 配置文件

源码检出或可编辑安装时，系统默认尝试读取项目下的 `config/llm_config.json`，路径是相对已导入的源码模块解析的，不是相对运行命令的目录。普通安装时，仓库配置模板不随 Python 包一起安装，建议用 `config_path` 指定应用自己的配置文件。

以 DeepSeek 为例，可参考 [`config/llm_config.json.example`](../config/llm_config.json.example)，在 `config/llm_config.json` 中保存：

```json
{
  "backend": "deepseek",
  "providers": {
    "deepseek": {
      "model": "deepseek-chat",
      "base_url": "https://api.deepseek.com/v1",
      "response_format": "json_object"
    }
  }
}
```

设置 `DEEPSEEK_API_KEY` 后，源码检出环境中可直接调用 `AgenticMemorySystem()`。使用自定义文件时调用 `AgenticMemorySystem(config_path="/path/to/llm_config.json")`。如果改用 OpenAI，把 `backend` 改为 `openai`，并在 `providers.openai` 下填写对应字段。不要把含真实密钥的文件提交到版本库。若使用环境变量提供密钥，请从文件中删除模板的 `api_key` 占位字段。

实际配置优先级：

1. 传入的 `llm_backend` 为 `openai`（包括省略参数）时，文件中的 `backend` 可以覆盖它；传入其他后端时，按传入值选择。已有默认配置文件但需要强制使用 OpenAI 时，可显式传入另一份 OpenAI 配置文件。
2. 选定后端后，`providers.<backend>.model` 和 `providers.<backend>.api_key`（若存在）分别覆盖构造参数，控制器再按上表查找环境变量。指定非默认后端时，建议同时明确指定对应模型，不要依赖记忆系统的 `gpt-4o-mini` 默认值。
3. `base_url` 和 `response_format` 仅由 OpenAI/DeepSeek 适配器读取。SGLang 地址由构造参数 `sglang_host` 和 `sglang_port` 控制。
4. 未找到指定文件时（包括传入不存在的 `config_path`），系统按无文件配置继续；JSON 语法错误或顶层不是对象则会在初始化时报错。

## 常见问题

- **初始化时提示缺少 API Key**：检查最终选择的后端、环境变量名及 JSON 中是否留有占位值。手动提供笔记元数据不会跳过后端初始化。若只想验证检索，请运行[使用模拟模型的测试](README.md#使用模拟模型运行测试)。
- **服务返回 400，提示不支持 `response_format`**：OpenAI/DeepSeek 默认发送 `json_schema`；若接口支持 JSON Object 模式，在 `providers.<backend>` 中设为 `"response_format": "json_object"`。此设置同时作用于元数据提取和演化；它要求模型返回 JSON 对象，不会替你验证字段是否齐全。
- **笔记写入成功，但没有生成元数据或链接**：元数据提取遇到调用异常或无效 JSON 时会使用默认值；部分后端调用失败时会返回字段为空的对象，此时 `context` 可能是空字符串。请检查模型名、服务地址、凭据和结构化输出支持。演化还要求新笔记正文能命中已有笔记；没有命中时不发起演化请求。
- **新增笔记时报 `AttributeError`，提示没有 `.get()`**：检查模型是否返回了能解析但不是对象的 JSON（例如 `[]`）。当前实现不会对此回退，笔记也不会写入。请改用能返回预期 JSON 对象的模型或端点。
- **SGLang 连不上或返回错误**：确认服务正常启动、主机和端口正确，且 `/generate` 支持请求中的 JSON Schema。`sglang_host` 要带协议，不要再附加端口或 `/generate` 路径。
