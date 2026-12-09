# Agentic Memory 🧠

A novel agentic memory system for LLM agents that can dynamically organize memories in an agentic way.

[命令行使用指南](docs/README.md#交互式命令行) · [外部项目接入教程](docs/integration-guide.md) · [API 参考](docs/api.md)

## Introduction 🌟

Large Language Model (LLM) agents have demonstrated remarkable capabilities in handling complex real-world tasks through external tool usage. However, to effectively leverage historical experiences, they require sophisticated memory systems. Traditional memory systems, while providing basic storage and retrieval functionality, often lack advanced memory organization capabilities.

Our project introduces an innovative **Agentic Memory** system that revolutionizes how LLM agents manage and utilize their memories:

<div align="center">
  <img src="Figure/intro-a.jpg" alt="Traditional Memory System" width="600"/>
  <img src="Figure/intro-b.jpg" alt="Our Proposed Agentic Memory" width="600"/>
  <br>
  <em>Comparison between traditional memory system (top) and our proposed agentic memory (bottom). Our system enables dynamic memory operations and flexible agent-memory interactions.</em>
</div>

> **Note:** This repository provides a memory system to facilitate agent construction. If you want to reproduce the results presented in our paper, please refer to: [https://github.com/WujiangXu/AgenticMemory](https://github.com/WujiangXu/AgenticMemory)

For more details, please refer to our paper: [A-MEM: Agentic Memory for LLM Agents](https://arxiv.org/pdf/2502.12110)


## Key Features ✨

- 🔄 Dynamic memory organization based on Zettelkasten principles
- 🔍 SQLite-persisted memories with an in-memory BM25 search index
- 📝 Comprehensive note generation with structured attributes
- 🌐 Interconnected knowledge networks
- 🧬 Continuous memory evolution and refinement
- 🤖 Agent-driven decision making for adaptive memory management
- 🎛️ Custom link-condition prompts for application-specific auto-linking policies

## Framework 🏗️

<div align="center">
  <img src="Figure/framework.jpg" alt="Agentic Memory Framework" width="800"/>
  <br>
  <em>The framework of our Agentic Memory system showing the dynamic interaction between LLM agents and memory components.</em>
</div>

## How It Works 🛠️

When a new memory is added to the system:
1. **LLM Analysis**: Extracts keywords, context, tags, and category from queries. For new notes, fills missing keywords, context, and tags; category is set manually or left blank.
2. **BM25 Retrieval**: Ranks notes by matching corresponding metadata fields; falls back to lexical search over content and metadata when query extraction yields no usable fields
3. **Persistent Storage**: Stores notes and metadata in SQLite; only the BM25 search index is kept in process
4. **Relationship Analysis**: Analyzes historical memories for relevant connections using BM25 scores
5. **Dynamic Linking**: Establishes meaningful links based on content and metadata similarities
6. **Memory Evolution**: Enables continuous memory evolution and updates through intelligent analysis

## Results 📊

Empirical experiments conducted on six foundation models demonstrate superior performance compared to existing SOTA baselines.

## Getting Started 🚀

1. Clone the repository:
```bash
git clone https://github.com/agiresearch/A-mem.git
cd A-mem
```

2. Install the project and its locked dependencies with [uv](https://docs.astral.sh/uv/getting-started/installation/):
```bash
uv sync --locked
```

3. Configure an [LLM backend](docs/llm-configuration.md), then open the interactive CLI. The CLI checks that the model responds before opening the session:

```bash
uv run --locked agentic-memory --db-path ./memory.db
```

Run `help` at the `memory>` prompt. Use ↑ / ↓ to recall commands from the current session. See the [CLI guide](docs/README.md#交互式命令行) for examples.

To merge two SQLite memory libraries, run `help merge` in the interactive shell or use `from agentic_memory import merge_memory_libraries` in Python. Both interfaces require an explicit nonempty target library background (`--background-file` or `target_background`), including for dry runs, and support a [custom condition for new cross-library links](docs/README.md#合并两个-sqlite-记忆库). `AgenticMemorySystem`, `MemoryNote`, and `merge_memory_libraries` are public imports. Links are stored authoritatively in `memory_links` and mirrored to `memories.links`; invalid targets are dropped with a warning.

### Python Usage Examples 💡

Here's how to use the Agentic Memory system for basic operations:

```python
from agentic_memory.memory_system import AgenticMemorySystem

# Initialize the memory system with OpenAI 🚀
# `model_name` is accepted for backward compatibility but is deprecated and ignored.
memory_system = AgenticMemorySystem(
    llm_backend="openai",           # LLM backend (openai/ollama/sglang/openrouter)
    llm_model="gpt-4o-mini",        # LLM model name
    link_condition_prompt="仅当两个记忆属于同一个项目时才建立链接。"
)

# OR initialize with SGLang for faster local inference 🚀
memory_system = AgenticMemorySystem(
    llm_backend="sglang",           # Use SGLang backend
    llm_model="meta-llama/Llama-3.1-8B-Instruct",  # Your local model
    sglang_host="http://localhost", # SGLang server host
    sglang_port=30000               # SGLang server port
)

# OR initialize with OpenRouter for multi-provider access 🚀
memory_system = AgenticMemorySystem(
    llm_backend="openrouter",       # Use OpenRouter backend
    llm_model="openai/gpt-4o-mini", # OpenRouter model identifier
    api_key="your-openrouter-key"   # Or set OPENROUTER_API_KEY env variable
)

# OR initialize with Ollama 🚀
memory_system = AgenticMemorySystem(
    llm_backend="ollama",
    llm_model="llama2"
)

# Add Memories with Automatic LLM Analysis ✨
# Simple addition - LLM generates keywords, context, and tags; category is left blank
memory_id1 = memory_system.add_note(
    "Machine learning algorithms use neural networks to process complex datasets and identify patterns.",
    link_condition_prompt="仅当历史记忆讨论同一个数据集或模型时才建立链接。"
)

# Check the automatically generated metadata
memory = memory_system.read(memory_id1)
print(f"Content: {memory.content}")
print(f"Auto-generated Keywords: {memory.keywords}")  # e.g., ['machine learning', 'neural networks', 'datasets']
print(f"Auto-generated Context: {memory.context}")    # e.g., "Discussion about ML algorithms and data processing"
print(f"Auto-generated Tags: {memory.tags}")          # e.g., ['artificial intelligence', 'data science', 'technology']

# Partial metadata provision - LLM fills in missing attributes
memory_id2 = memory_system.add_note(
    content="Python is excellent for data science applications",
    keywords=["Python", "programming"]  # LLM fills in context and tags
)

# Manual metadata provision - skips LLM metadata extraction for this note
memory_id3 = memory_system.add_note(
    content="Project meeting notes for Q1 review",
    keywords=["meeting", "project", "review"],
    context="Business project management discussion",
    tags=["business", "project", "meeting"],
    category="project management",
    timestamp="202503021500"  # YYYYMMDDHHmm format
)

# BM25 Retrieval with Metadata 🔍
# The LLM extracts query metadata; BM25 matches it against the corresponding note fields.
results = memory_system.search("artificial intelligence data processing", k=3)
for result in results:
    print(f"ID: {result['id']}")
    print(f"Content: {result['content']}")
    print(f"Keywords: {result['keywords']}")
    print(f"Tags: {result['tags']}")
    print(f"Category: {result['category']}")
    print(f"Relevance Score: {result.get('score', 'N/A')}")
    print("---")

# Alternative search methods
results = memory_system.search_agentic("neural networks", k=5)
for result in results:
    print(f"ID: {result['id']}")
    print(f"Content: {result['content'][:100]}...")
    print(f"Tags: {result['tags']}")
    print("---")

# Update Memories 🔄
memory_system.update(memory_id1, content="Updated: Deep learning neural networks for pattern recognition")

# Delete Memories ❌
memory_system.delete(memory_id3)

# Memory Evolution 🧬
# The system automatically evolves memories by:
# 1. Using LLM to analyze content and generate semantic metadata
# 2. Finding relationships using BM25 retrieval over content + metadata
# 3. Updating tags, context, and connections based on related memories
# 4. Creating semantic links between memories
# Evolution is considered when adding a note whose content matches existing notes.
# link_condition_prompt can constrain the automatic strengthen/link decision.
# update() only changes fields and refreshes the index.
```

### Advanced Features 🌟

#### Persistent storage

By default, notes are saved in `memory.db` in the current working directory.
Set `AGENTIC_MEMORY_DB_PATH` or pass `db_path` explicitly to control the location.
Use the same file when reopening the system; SQLite stores all note fields and
the in-memory BM25 index is rebuilt locally after the startup LLM check.

```python
with AgenticMemorySystem(db_path="./project-memory.db") as memory:
    results = memory.search("project notes")
```

Use `update()` to save edits; changing an object returned by `read()` does not
write to SQLite. Close the instance when finished, or use a `with` block as shown.
Each instance has its own search index; if another instance writes to the same
file, call `consolidate_memories()` to refresh it. Use one writer per file.

Use `memory.set_background(text)` to store library-wide terminology and scope for model-assisted metadata extraction and evolution. `memory.get_background()` returns an empty string when unset; `memory.set_background("")` clears it. This does not re-index or rewrite existing notes. Nonempty background is sent to the configured model, so do not store secrets in it.

#### File-based LLM configuration

LLM credentials and endpoints can be kept in `config/llm_config.json` instead
of passing them in application code. Copy the example configuration and fill
in your values:

```bash
cp config/llm_config.json.example config/llm_config.json
```

The configuration supports OpenAI and DeepSeek (both use the OpenAI-compatible
API), including custom `base_url`, `model`, and `api_key` values:

```json
{
  "backend": "deepseek",
  "providers": {
    "deepseek": {
      "model": "deepseek-chat",
      "response_format": "json_object",
      "base_url": "https://api.deepseek.com/v1",
      "api_key": "your-key"
    }
  }
}
```

Then initialize normally; the file is loaded automatically:

```python
memory_system = AgenticMemorySystem()
```

For another location, pass `config_path="/path/to/llm_config.json"`.
For OpenAI-compatible endpoints that support JSON mode but reject `json_schema`,
set the provider's `response_format` to `json_object`. Otherwise leave it unset
to keep the default structured-response format.

1. **Intelligent LLM Analysis** 🧠
   - Automatic keyword extraction from content
   - Context generation based on semantic understanding
   - Smart tag assignment for categorization
   - Seamless integration with OpenAI, Ollama, and OpenRouter backends

2. **SQLite + In-Memory BM25 Retrieval** 📦
   - Indexes content, keywords, context, tags, and category without an embedding model
   - Returns higher scores for more relevant lexical matches
   - Returns an empty result when no indexed terms match
    - Notes survive process restarts in `memory.db` by default
    - Search state is rebuilt from SQLite when the memory system starts
    - Configure the database with `db_path="/path/to/memory.db"` or `AGENTIC_MEMORY_DB_PATH`

3. **Memory Evolution** 🧬
   - Automatically analyzes content relationships using LLM-generated metadata
   - Updates tags and context based on related memories
   - Creates semantic connections between memories
   - Dynamic memory organization with improved accuracy

4. **Flexible Metadata Management** 📋
   - Auto-generation when not provided (keywords, context, tags)
   - Manual override support for custom metadata
   - Partial metadata completion (LLM fills missing attributes)
   - Creation and last-access timestamps default to note creation time; reads and searches do not automatically update the last-access timestamp or retrieval count

5. **Multiple LLM Backends** 🤖
   - **OpenAI** (GPT-4, GPT-4o-mini, GPT-3.5) - Cloud-based, high quality
   - **Ollama** - Local deployment for privacy
   - **SGLang** - Fast local inference with RadixAttention for efficient KV cache reuse
   - **OpenRouter** - Access to 100+ models from multiple providers through unified API
   - Configurable model selection for analysis and evolution

#### Setting up SGLang Backend

SGLang provides ultra-fast local inference. Run the server separately from the memory project's dependencies:
```bash
uv run --no-project --with 'sglang[all]' python -m sglang.launch_server \
    --model-path meta-llama/Llama-3.1-8B-Instruct \
    --host 0.0.0.0 \
    --port 30000
```

Then connect from your code:
```python
memory_system = AgenticMemorySystem(
    llm_backend="sglang",
    llm_model="meta-llama/Llama-3.1-8B-Instruct",
    sglang_host="http://localhost",
    sglang_port=30000
)
```

#### Setting up OpenRouter Backend

OpenRouter provides access to 100+ models from multiple providers. To use it:

1. Get an API key from [OpenRouter](https://openrouter.ai/)

2. Set the environment variable:
```bash
export OPENROUTER_API_KEY="your-key-here"
```

3. Use in your code:
```python
memory_system = AgenticMemorySystem(
    llm_backend="openrouter",
    llm_model="openai/gpt-4o-mini",  # or "anthropic/claude-3.5-sonnet", etc.
    api_key="your-key"  # Optional if OPENROUTER_API_KEY is set
)
```

Available models: `openai/gpt-4o-mini`, `anthropic/claude-3.5-sonnet`, `google/gemini-2.0-flash-001:free`, and many more!

### Best Practices 💪

1. **Memory Creation** ✨:
   - Provide clear, descriptive content for better LLM analysis
   - Let the system auto-generate metadata for optimal semantic richness
   - Use partial metadata provision when you want to control specific attributes
   - Provide manual metadata only when you need precise control

2. **Memory Retrieval** 🔍:
   - Include distinctive keywords in natural language queries; BM25 does not infer synonyms
   - Use specific domain terminology that matches generated keywords
   - Adjust 'k' parameter based on needed results (typically 3-10)
   - Take advantage of enhanced retrieval using both content and metadata

3. **Memory Evolution** 🧬:
   - Allow automatic evolution to maximize memory organization
   - Review LLM-generated metadata periodically for accuracy
   - Use consistent domain-specific terminology for better clustering
   - Monitor memory connections to understand knowledge relationships

4. **LLM Integration** 🤖:
   - Ensure API keys are properly configured for your chosen backend
   - OpenAI: Use gpt-4o-mini for cost-effective analysis or gpt-4 for higher quality
   - OpenRouter: Try free models as well as premium models from a vast catalog
   - Ollama: Consider for local deployment and privacy requirements
   - Monitor LLM usage for cost management

5. **Error Handling** ⚠️:
   - Always check return values and handle None responses
   - For an unknown memory ID, `read()` returns `None`, while `update()` and `delete()` return `False`
   - Use try-except blocks for LLM operations (network/API failures)
   - Implement fallback behavior when LLM analysis fails

## Citation 📚

If you use this code in your research, please cite our work:

```bibtex
@article{xu2025mem,
  title={A-mem: Agentic memory for llm agents},
  author={Xu, Wujiang and Liang, Zujie and Mei, Kai and Gao, Hang and Tan, Juntao and Zhang, Yongfeng},
  journal={arXiv preprint arXiv:2502.12110},
  year={2025}
}
```

## License 📄

This project is licensed under the MIT License. See LICENSE for details.
