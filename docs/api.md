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
| `link_condition_prompt` | `None` | 自定义建链条件提示词。设置后，新增记忆的 LLM 演化判断只有在满足该条件时才应执行 `strengthen` 建链 |

CLI 和 Python API 都会在打开 SQLite 前验证配置的 LLM 能否返回预期的 JSON；探测请求不包含笔记内容。从 SQLite 恢复 BM25 语料本身不调用模型。用完后调用 `close()`，或用 `with AgenticMemorySystem(db_path="./memory.db") as memory:` 自动关闭连接。重启时使用相同文件路径即可恢复数据。

## 写入与管理

| 方法 | 返回值与行为 |
| --- | --- |
| `add_note(content, time=None, link_condition_prompt=None, **kwargs)` | 返回笔记 ID。`link_condition_prompt` 是本次调用的自定义建链条件，优先于构造函数默认值；`kwargs` 接受 `MemoryNote` 的其他构造字段；`time` 非 `None` 时覆盖 `timestamp`。使用已有 ID 会替换该 ID 对应的笔记，局部修改应使用 `update` |
| `read(memory_id)` | 从 SQLite 返回一个 `MemoryNote` 对象，找不到时返回 `None`。直接修改返回的对象不会写入，请使用 `update` |
| `list_notes(limit=20, offset=0)` | 按写入顺序从新到旧分页返回 `MemoryNote` 对象；同一笔记的修改不改变排序。要求 `limit >= 1`、`offset >= 0` |
| `update(memory_id, **kwargs)` | 找不到返回 `False`；否则更新已有字段并刷新索引，返回 `True`。忽略 `id` 和未知字段。不会重新提取元数据或运行演化；修改正文时可按需一并更新关联元数据 |
| `delete(memory_id)` | 从存储和索引中删除该笔记，成功为 `True`，不存在为 `False`。会清理关系表及同步缓存中的相关链接 |
| `consolidate_memories()` | 从 SQLite 重建当前实例的检索索引，不调用 LLM，也不合并或删除笔记 |

### 自定义建链条件

`link_condition_prompt` 用于把业务侧的建链规则传给记忆演化模型。它不是正则表达式或本地过滤器，而是会被放入演化提示词，由模型据此决定是否选择 `strengthen` 动作。

```python
with AgenticMemorySystem(
    db_path="./memory.db",
    link_condition_prompt="仅当两个记忆属于同一个项目，并且存在直接依赖关系时才建立链接。",
) as memory:
    memory.add_note("项目 Alpha 的数据库迁移方案")

    # 单次规则优先于构造函数中的默认规则
    memory.add_note(
        "项目 Beta 的缓存方案",
        link_condition_prompt="只有讨论同一个项目的相同组件时才建立链接。",
    )
```

也可以在处理已有 `MemoryNote` 时传入单次规则：

```python
should_evolve, processed = memory.process_memory(
    note,
    link_condition_prompt="仅当新旧记忆存在明确因果关系时才建立链接。",
)
```

该规则只影响自动 `strengthen` 建链，不改变 BM25 候选范围，不删除已有链接，也不影响 `update_neighbor` 对历史笔记元数据的更新。没有候选笔记时不会调用演化模型。

`MemoryNote` 字段：

- `content` 是正文；`id` 未提供时自动生成 UUID。
- `keywords`、`tags` 是字符串列表，初始为 `[]`；`context` 默认为 `"General"`。新增时，模型只补全这三个字段，不覆盖已提供的非默认值。`category` 由调用者手动设置，未设置时为空字符串。
- `links` 推荐使用笔记 ID 列表，表示从当前笔记出发的单向链接。不存在的目标、自链接和不支持的关系会被跳过并记录警告。`update(id, links=[...])` 替换全部出链；省略 `links` 保持原样，传 `links=[]` 显式清空。非空列表中若没有任何有效链接，抛出 `ValueError`，本次更新不会写入。
- `memory_links` 是持久化链接的权威关系表；`memories.links` 只是同步 JSON 缓存。读取笔记时返回的 `links` 由关系表生成。首次升级旧数据库时，可从兼容 JSON 导入缺少关系记录的笔记的有效链接；升级后不再从缓存恢复链接。
- `link_condition_prompt` 不会保存到笔记内容中，只影响本次新增（或 `process_memory`）的 LLM 建链判断；它是补充规则，不会改变候选笔记召回范围，也不会删除手工指定的链接。
- `timestamp`、`last_accessed` 默认是创建对象时的本地时间字符串（`YYYYMMDDHHMM`，精确到分钟）。
- `retrieval_count` 默认为 `0`，`evolution_history` 默认为 `[]`。当前实现不会在读取或检索时自动维护 `retrieval_count`、`last_accessed`，也不会自动记录演化历史。

## 库级背景

`get_background()` 返回 SQLite 中的背景，未设置时返回 `""`。`set_background(text)` 只接受字符串，去除首尾空白、保留内部换行，最多 4,000 字符。传入 `""` 或纯空白可清空。修改从下一次操作生效，不请求模型、不刷新索引、不重写历史笔记或链接。

非空背景会作为解释材料进入笔记与查询的元数据提取、记忆演化及自动建链判断；不进入健康检查、BM25 索引或原始检索查询，也不代替 `link_condition_prompt`。同一次新增的提取和演化使用同一份背景。

## 合并两个记忆库

```python
from agentic_memory import merge_memory_libraries

result = merge_memory_libraries(
    "a.db", "b.db", "merged.db",
    target_background="本库汇总 VLIW 排布优化经验。slot 指指令发射槽。",
    link_condition_prompt="仅当两条记忆属于同一项目时才建立链接。",
)
```

这是独立的同步 API，不需要创建 `AgenticMemorySystem`。原导入路径 `agentic_memory.merge` 仍可用。可通过 `llm_kwargs={"config_path": "./memory-llm.json"}` 指定模型配置，或用 `llm` 传入已初始化的 `LLMController`（优先于 `llm_kwargs`）。源库不会被修改，目标路径必须尚不存在；目标数据库写完后才会出现在该路径。`imported_legacy_links` 统计从旧 JSON 成功导入的链接，`skipped_orphan_links` 统计因目标不存在而跳过的源链接，`skipped_self_links` 统计跳过的源自链接，以及去重后两端相同的建链决策（每个决策计一次）。

`link_condition_prompt` 默认为 `None`；空白字符串等同于不传。设置后，模型在判断关系类型的同时返回布尔值 `create_link`。只有关系为 `related` 或 `conflict` 且 `create_link` 为 `true` 时才会创建跨库双向链接。该提示词由模型判断，不是本地过滤器；结果中的 `related` 和 `conflict` 计数仍表示关系判定数，而非链接数。

`target_background` 是必填关键字参数，预审及正式合并都要求非空且最多 4,000 字符，不继承源库或当前会话的背景。它用于关系分类、去重和冲突改写，并保存到新库。既有合并调用必须补传该参数。

用 `dry_run=True` 生成决策 JSON，可用 `decisions_path` 指定文件路径（默认是 `<目标路径>.decisions.json`）。文件记录规范化后背景的 SHA-256，不直接写入背景原文。正式合并会核对该摘要、源库指纹、库名、候选 ID 和对应的笔记对；审核时不要更改候选 ID 或笔记对。`create_link: false` 会阻止建链；缺少 `create_link` 时仍按默认行为处理。背景摘要缺失或不匹配时拒绝复用。若背景、候选范围或建链条件有变化，请重新运行 `dry_run=True`。

## 查询接口

| 方法（默认 `k=5`） | 返回值与行为 |
| --- | --- |
| `search(query, k=5)` | 提取查询元数据后，返回至多 `k` 条直接命中，按 BM25 分数降序排列。每条结果包含 `id`、`content`、`context`、`keywords`、`tags`、`category`、`score` |
| `search_agentic(query, k=5)` | 先放入直接命中；不足 `k` 条时，从直接命中的笔记沿链接补充一跳结果，按 ID 去重。额外返回 `timestamp`、`is_neighbor`；`is_neighbor=True` 的链接结果没有 `score`，读取时可用 `hit.get("score")` |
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

有效查询会先调用 LLM 提取 `context`、`keywords`、`tags`、`category`，然后按对应字段进行 BM25 打分。例如查询的 `category` 只与笔记的 `category` 匹配；分类不一致的笔记仍可通过其他字段命中。空分类、旧版默认分类 `"Uncategorized"` 和默认上下文 `"General"` 不计分。如果模型调用失败或没有可用的元数据，改用原始查询词搜索正文和元数据。若提取到了可用元数据但没有命中，不自动回退。

分词基于 Unicode NFKC 规范化和大小写折叠。连续汉字在笔记中同时索引单字和相邻双字；多字查询片段按相邻双字匹配，例如“数据分析”使用“数据”“据分”“分析”。分数衡量词项相关性，不是概率或向量语义相似度。没有词项重合、查询为空或仅含标点、索引为空或者 `k <= 0` 时，列表查询返回 `[]`。

每次成功提交写入后，实例会更新内存语料；下一次有效查询会按需重建 BM25 对象。不同实例的索引不实时同步：其他实例写入后，调用 `consolidate_memories()` 或重新打开实例以刷新索引。同一文件建议只使用一个写入实例；大量笔记或频繁交替读写时，应评估内存和延迟。

## 记忆演化何时发生

1. `add_note` 创建笔记并按需分析正文以补全元数据。
2. 在新笔记写入前，用**新笔记的正文**在已有笔记的索引上查找至多 5 条候选。首条笔记或没有命中时跳过演化。
3. 有候选时才询问 LLM。若返回 `should_evolve=true`，`strengthen` 动作会把建议 ID 添加到新笔记的链接，并替换其标签；`update_neighbor` 动作可以按候选顺序更新历史笔记的上下文和标签，并刷新对应索引。
4. 在同一个 SQLite 事务中保存新笔记和被修改的历史笔记，提交成功后更新索引。模型演化异常会记录日志，通常不阻止写入；数据库写入失败则回滚并抛出异常。正常返回 ID 不代表模型成功生成了元数据，也不代表一定产生了链接。

演化发生在新增路径中；`update` 只修改字段和索引。演化候选仍使用新笔记正文查找，不额外调用 LLM 提取查询元数据。

笔记元数据提取失败时，保留调用者提供的字段；缺省的关键词、标签和上下文分别使用空列表、空列表和 `"General"`。
