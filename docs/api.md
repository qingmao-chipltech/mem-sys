# API 与运行机制

[返回使用指南](README.md) · [外部项目接入教程](integration-guide.md) · [LLM 后端配置](llm-configuration.md)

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

启动时从 SQLite 恢复 BM25 语料，不调用 LLM。用完后调用 `close()`，或用 `with AgenticMemorySystem(db_path="./memory.db") as memory:` 自动关闭连接。重启时使用相同文件路径即可恢复数据。

## 写入与管理

| 方法 | 返回值与行为 |
| --- | --- |
| `add_note(content, time=None, **kwargs)` | 返回笔记 ID。`kwargs` 接受 `MemoryNote` 的其他构造字段；`time` 非 `None` 时覆盖 `timestamp`。使用已有 ID 会替换该 ID 对应的笔记，局部修改应使用 `update` |
| `read(memory_id)` | 从 SQLite 返回一个 `MemoryNote` 对象，找不到时返回 `None`。直接修改返回的对象不会写入，请使用 `update` |
| `update(memory_id, **kwargs)` | 找不到返回 `False`；否则更新已有字段并刷新索引，返回 `True`。忽略 `id` 和未知字段。不会重新提取元数据或运行演化；修改正文时可按需一并更新关联元数据 |
| `delete(memory_id)` | 从存储和索引中删除该笔记，成功为 `True`，不存在为 `False`。不会清理其他笔记中的旧链接，扩展查询会跳过不存在的目标 |
| `consolidate_memories()` | 从 SQLite 重建当前实例的检索索引，不调用 LLM，也不合并或删除笔记 |

`MemoryNote` 字段：

- `content` 是正文；`id` 未提供时自动生成 UUID。
- `keywords`、`tags` 是字符串列表，初始为 `[]`；`context` 初始为 `"General"`。新增时，如果关键词或标签为空，或上下文为 `"General"`，会请求模型补全缺少的字段。即使调用者主动传入上述默认值，也会触发补全。
- `links` 推荐使用笔记 ID 列表，表示从当前笔记出发的链接。不会自动建立反向链接。可以在新增时用 `links=[existing_id]` 手工指定，也可以用 `update` 修改。
- `timestamp`、`last_accessed` 默认是创建对象时的本地时间字符串（`YYYYMMDDHHMM`，精确到分钟）。`category` 默认为 `"Uncategorized"`，不是模型自动生成的标签，也不参与搜索。
- `retrieval_count` 默认为 `0`，`evolution_history` 默认为 `[]`。当前实现不会在读取或检索时自动维护 `retrieval_count`、`last_accessed`，也不会自动记录演化历史。

## 查询接口

| 方法（默认 `k=5`） | 返回值与行为 |
| --- | --- |
| `search(query, k=5)` | 至多 `k` 条直接命中，按 BM25 分数降序排列。每条结果包含 `id`、`content`、`context`、`keywords`、`tags`、`score` |
| `search_agentic(query, k=5)` | 先放入直接命中；不足 `k` 条时，从直接命中的笔记沿链接补充一跳结果，按 ID 去重。额外返回 `timestamp`、`category`、`is_neighbor`；`is_neighbor=True` 的链接结果没有 `score`，读取时可用 `hit.get("score")` |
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
    links=[plan_id],
)

for hit in memory.search_agentic("Python", k=2):
    print(hit["id"], hit["is_neighbor"], hit.get("score"))
# 先返回 job_id（直接命中，有分数），再返回 plan_id（沿链接补充，无分数）。
```

## BM25 匹配规则

索引将正文、关键词、标签和非默认上下文合在一起。分词先对文本做 Unicode NFKC 规范化及大小写折叠；非汉字按词项索引，连续汉字同时索引单字和相邻双字。查询中的单字按单字查找，连续多字片段按相邻双字匹配。例如“数据分析”会查询“数据”“据分”“分析”。因此，命中并不要求完整短语或所有查询词都出现；带“数据库”标签的笔记也可能只因共享“数据”而被召回。

分数是当前索引内的相对词项相关性，不是概率或语义相似度。没有词项重合、查询为空或仅含标点、索引为空或者 `k <= 0` 时，列表查询返回 `[]`。如果想找却搜不到，优先尝试使用正文或标签中确实出现的词；BM25 不推断同义词。全文没有有效词项且元数据也不可索引的笔记，仍可按 ID 读取。

每次成功提交写入后，实例会更新内存语料；下一次有效查询会按需重建 BM25 对象。不同实例的索引不实时同步：其他实例写入后，调用 `consolidate_memories()` 或重新打开实例以刷新索引。同一文件建议只使用一个写入实例；大量笔记或频繁交替读写时，应评估内存和延迟。

## 记忆演化何时发生

1. `add_note` 创建笔记并按需调用 `analyze_content` 补全元数据。
2. 在新笔记写入前，用**新笔记的正文**在已有笔记的索引上查找至多 5 条候选。首条笔记或没有命中时跳过演化。
3. 有候选时才询问 LLM。若返回 `should_evolve=true`，`strengthen` 动作会把建议 ID 添加到新笔记的链接，并替换其标签；`update_neighbor` 动作可以按候选顺序更新历史笔记的上下文和标签，并刷新对应索引。
4. 在同一个 SQLite 事务中保存新笔记和被修改的历史笔记，提交成功后更新索引。模型演化异常会记录日志，通常不阻止写入；数据库写入失败则回滚并抛出异常。正常返回 ID 不代表模型成功生成了元数据，也不代表一定产生了链接。

演化发生在新增路径中；`update` 只修改字段和索引，查询只读取索引，不调用模型。

元数据提取遇到调用异常或无效 JSON 时，会回退到空关键词、空标签和 `"General"` 上下文。如果后端直接返回结构合法但字段为空的对象，空字符串上下文也可能被保存。当前实现不验证解析结果一定是对象；例如返回 `[]` 时，`add_note()` 会在读取元数据字段时抛出 `AttributeError`，不会保存该笔记。
