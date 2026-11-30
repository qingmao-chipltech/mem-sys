# API 与运行机制

[返回使用指南](README.md) · [外部项目接入教程](integration-guide.md) · [LLM 后端配置](llm-configuration.md)

## 记忆库合并

```python
from agentic_memory.merge import merge_memory_libraries

report = merge_memory_libraries(
    "A.db", "B.db", "C.db",
    dry_run=True,
    decisions_path="plan.json",
    config_path="config/llm_config.json",
    top_k=5,
)
```

`merge_memory_libraries(source_a, source_b, target, *, dry_run=False,
decisions_path=None, config_path=None, top_k=5, llm=None)` 返回可 JSON 序列化的
字典。`llm` 可用于应用内注入远程模型适配器；CLI 则通过 `--config` 配置远程
LLM。`dry_run=True` 只分析并生成报告，不写目标库；省略 `decisions_path` 时
仍可直接执行合并。传入决策文件后，只有已解决的决策会影响输出，未决候选会
保持 `pending`，方便分阶段审阅。dry-run 生成的决策文件必须完整包含候选；人工
修改后将 `status` 设为 `resolved` 才会应用该候选。

合并仅支持当前 SQLite schema，不支持迁移旧版数据库。输入
库不会被修改；目标库应是新路径。报告和决策使用输入笔记的指纹，若输入在
计划生成后改变，应用计划会失败并提示重新生成，以避免静默使用过期判断。

候选关系包括 `duplicate`、`related`、`conflict` 和 `none`。候选 JSON
条目包含以下字段：

```json
{
  "candidate_id": "cand-0001",
  "left": {"side": "a", "id": "left-note-id"},
  "right": {"side": "b", "id": "right-note-id"},
  "relation": "related",
  "confidence": 0.74,
  "reason": "主题和正文高度相近",
  "status": "resolved",
  "decision_source": "llm",
  "canonical_side": null
}
```

人工编辑时可修改 `relation` 和 `canonical_side`；`status` 为 `pending` 只适用于
尚未分类的 `none`，改判时设为 `resolved`。只有 `duplicate` 可将 `canonical_side`
设为 `left` 或 `right`，其他关系应为 `null`。若编辑了 LLM 的关系或理由，请显式设置
`decision_source: "manual"`，工具会识别并保留这个人工决定，而不会把它误当
作 LLM 原始结果。

## 初始化

从 `agentic_memory.memory_system` 导入 `AgenticMemorySystem` 和 `MemoryNote`。通常只需实例化 `AgenticMemorySystem`，由 `add_note` 创建笔记。

| 构造参数 | 默认值 | 作用 |
| --- | --- | --- |
| `llm_backend` / `llm_model` | `openai` / `gpt-4o-mini` | 选择元数据提取和演化所用的后端及模型，可被配置文件覆盖 |
| `api_key` / `config_path` | `None` / `None` | 提供服务凭据或指定 JSON 配置路径 |
| `sglang_host` / `sglang_port` | `http://localhost` / `30000` | SGLang 服务地址 |
| `evo_threshold` | `100` | 当前实例累计每发生这么多次 `should_evolve` 为真的演化，就从 SQLite 重建一次检索索引；不是开始演化所需的笔记数，应传正整数 |
| `model_name` | `None` | 旧版嵌入模型参数，已弃用，传值会触发弃用警告且不影响检索 |
| `db_path` | `AGENTIC_MEMORY_DB_PATH` 或 `memory.db` | SQLite 文件路径，显式传参优先。父目录需已存在；不支持空路径、`:memory:` 或 SQLite URI |

CLI 和 Python API 都会在打开 SQLite 前验证配置的 LLM 能否返回预期的 JSON；探测请求不包含笔记内容。从 SQLite 恢复 BM25 语料本身不调用模型。用完后调用 `close()`，或用 `with AgenticMemorySystem(db_path="./memory.db") as memory:` 自动关闭连接。重启时使用相同文件路径即可恢复数据。

## 写入与管理

| 方法 | 返回值与行为 |
| --- | --- |
| `add_note(content, time=None, **kwargs)` | 返回笔记 ID。`kwargs` 接受 `MemoryNote` 的其他构造字段；`time` 非 `None` 时覆盖 `timestamp`。使用已有 ID 会替换该 ID 对应的笔记，局部修改应使用 `update` |
| `read(memory_id)` | 从 SQLite 返回一个 `MemoryNote` 对象，找不到时返回 `None`。直接修改返回的对象不会写入，请使用 `update` |
| `list_notes(limit=20, offset=0)` | 按写入顺序从新到旧分页返回 `MemoryNote` 对象；同一笔记的修改不改变排序。要求 `limit >= 1`、`offset >= 0` |
| `update(memory_id, **kwargs)` | 找不到返回 `False`；否则更新已有字段并刷新索引，返回 `True`。忽略 `id` 和未知字段。不会重新提取元数据或运行演化；修改正文时可按需一并更新关联元数据 |
| `delete(memory_id)` | 从存储和索引中删除该笔记，并清理指向或来自该笔记的活动链接。成功为 `True`，不存在为 `False` |
| `consolidate_memories()` | 从 SQLite 重建当前实例的检索索引，不调用 LLM，也不合并或删除笔记 |
| `add_link(source_id, target_id, ...)` | 创建 `related` 或 `conflict` 结构化链接；可用 `bidirectional=True` 同时创建反向链接 |
| `remove_link(source_id, target_id, ...)` | 删除指定关系；可选同时删除反向链接 |
| `list_links(memory_id, relation=None)` | 返回当前记忆的结构化出链 |

`MemoryNote` 字段：

- `content` 是正文；`id` 未提供时自动生成 UUID。
- `keywords`、`tags` 是字符串列表，初始为 `[]`；`context` 默认为 `"General"`。新增时，模型只补全这三个字段，不覆盖已提供的非默认值。`category` 由调用者手动设置，未设置时为空字符串。
- `links` 是结构化链接对象列表。每个对象至少包含 `target_id`，并可包含 `relation`（`related` 或 `conflict`）、`confidence`、`reason`、`created_by`、`created_at`、`model`。关系统一持久化在 `memory_links` 表中；融合结果默认建立双向关系。
- `timestamp`、`last_accessed` 默认是创建对象时的本地时间字符串（`YYYYMMDDHHMM`，精确到分钟）。
- `retrieval_count` 默认为 `0`，`evolution_history` 默认为 `[]`。当前实现不会在读取或检索时自动维护 `retrieval_count`、`last_accessed`，也不会自动记录演化历史。

## 查询接口

| 方法（默认 `k=5`） | 返回值与行为 |
| --- | --- |
| `search(query, k=5)` | 提取查询元数据后，返回至多 `k` 条直接命中，按 BM25 分数降序排列。每条结果包含 `id`、`content`、`context`、`keywords`、`tags`、`category`、`score` |
| `search_agentic(query, k=5)` | 先放入直接命中；不足 `k` 条时，从直接命中的笔记沿链接补充一跳结果，按 ID 去重。额外返回 `timestamp`、`is_neighbor`；`is_neighbor=True` 的链接结果包含 `relation`，不含 `score` |
| `find_related_memories(query, k=5)` | 返回 `(格式化文本, 笔记 ID 列表)`；每条格式化笔记以 `memory_id:` 开头，按直接命中顺序排列。正文中的换行会保留。无匹配时返回 `("", [])` |
| `find_related_memories_raw(query, k=5)` | 返回格式化文本，每条直接命中后可附最多 `k` 条链接笔记。不做全局去重，包含的笔记条目数可能超过 `k`；无匹配时返回空字符串 |

链接扩展示例（前提：`memory` 已初始化且没有其他笔记）：

```python
plan_id = memory.add_note(
    "月度汇总采用固定模板。",
    keywords=["汇总"], context="报表规范", tags=["模板"],
)
job_id = memory.add_note(
    "Schedule batch jobs with Python.",
    keywords=["Python"], context="作业调度", tags=["批处理"],
    links=[{"target_id": plan_id, "relation": "related", "created_by": "manual"}],
)

for hit in memory.search_agentic("Python", k=2):
    print(hit["id"], hit["is_neighbor"], hit.get("score"))
# 先返回 job_id（直接命中，有分数），再返回 plan_id（沿链接补充，无分数）。
```

## BM25 匹配规则

有效查询会先调用 LLM 提取 `context`、`keywords`、`tags`、`category`，然后按对应字段进行 BM25 打分。例如查询的 `category` 只与笔记的 `category` 匹配；分类不一致的笔记仍可通过其他字段命中。空分类、旧版默认分类 `"Uncategorized"` 和默认上下文 `"General"` 不计分。如果模型调用失败或没有可用的元数据，改用原始查询词搜索正文和元数据。若提取到了可用元数据但没有命中，不自动回退。

分词基于 Unicode NFKC 规范化和大小写折叠。连续汉字在笔记中同时索引单字和相邻双字；多字查询片段按相邻双字匹配，例如“数据分析”使用“数据”“据分”“分析”。分数衡量词项相关性，不是概率或向量语义相似度。没有词项重合、查询为空或仅含标点、索引为空或者 `k <= 0` 时，列表查询返回 `[]`。

每次成功提交写入后，实例会更新内存语料；下一次有效查询会按需重建 BM25 对象。不同实例的索引不实时同步：其他实例写入后，调用 `consolidate_memories()` 或重新打开实例以刷新索引。同一文件建议只使用一个写入实例；大量笔记或频繁交替读写时，应评估内存和延迟。

## 记忆演化何时发生

1. `add_note` 创建笔记并按需调用 `analyze_content` 补全元数据。
2. 在新笔记写入前，用**新笔记的正文**在已有笔记的索引上查找至多 5 条候选。首条笔记或没有命中时跳过演化。
3. 有候选时才询问 LLM。若返回 `should_evolve=true`，`strengthen` 动作会把建议 ID 添加到新笔记的链接，并替换其标签；`update_neighbor` 动作可以按候选顺序更新历史笔记的上下文和标签，并刷新对应索引。
4. 在同一个 SQLite 事务中保存新笔记和被修改的历史笔记，提交成功后更新索引。模型演化异常会记录日志，通常不阻止写入；数据库写入失败则回滚并抛出异常。正常返回 ID 不代表模型成功生成了元数据，也不代表一定产生了链接。

演化发生在新增路径中；`update` 只修改字段和索引。演化候选仍使用新笔记正文查找，不额外调用 LLM 提取查询元数据。

笔记元数据提取失败时，保留调用者提供的字段；缺省的关键词、标签和上下文分别使用空列表、空列表和 `"General"`。
