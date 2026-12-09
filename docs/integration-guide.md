# 外部项目接入教程

[使用指南](README.md) · [API 参考](api.md) · [LLM 后端配置](llm-configuration.md)

Agentic Memory 是一个可嵌入的 **Python 库**，不自带 HTTP 或 MCP 服务。Python 项目可以直接调用 `AgenticMemorySystem`；其他语言或进程外工具可以由宿主项目封装一层 Python 服务，再按自己的协议调用。笔记保存在 SQLite；LLM 从笔记和查询中提取元数据，检索排序由进程内 BM25 完成。

## 1. 安装到宿主项目的环境

在使用 uv 管理的宿主项目目录中执行。将路径替换为本项目的源码目录（生产环境建议固定已验证的 Git 提交或使用由该提交构建的 wheel）。

```bash
uv add /path/to/mem-sys
```

示例不依赖本仓库的 `tmp/` 目录，也不要求在本仓库根目录运行。

## 2. 配置真实 LLM 和数据库路径

在宿主项目中创建 `memory-llm.json`。下面以 DeepSeek 为例；其他后端见 [LLM 后端配置](llm-configuration.md)。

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

通过宿主项目的环境或密钥管理系统注入 `DEEPSEEK_API_KEY`，不要将密钥写入示例或提交到 Git。应用应显式传入 `config_path`，并自行检查文件是否存在：库在找不到配置文件时会按无文件配置继续初始化，而不是报文件不存在。

显式传入固定的 `db_path`，并提前创建其父目录。未传入时，库依次使用 `AGENTIC_MEMORY_DB_PATH` 和当前工作目录下的 `memory.db`。部署到容器时，应把数据库放到可写的持久卷；重启后必须使用同一个文件路径。

## 3. 写入、重启、查询和清理

将下列代码保存为宿主项目里的 `memory_example.py`，与 `memory-llm.json` 放在一起。示例使用单独的数据库和固定的演示 ID，不要指向生产数据库。

```python
import argparse
from pathlib import Path

from agentic_memory.memory_system import AgenticMemorySystem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("write", "recall", "delete"))
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    config_path = root / "memory-llm.json"
    if not config_path.is_file():
        parser.error(f"缺少 LLM 配置文件：{config_path}")

    data_dir = root / "data"
    data_dir.mkdir(exist_ok=True)
    note_id = "demo-report-preference"
    marker = "monthlyreportdemo"

    with AgenticMemorySystem(
        config_path=config_path, db_path=data_dir / "integration-demo.db"
    ) as memory:
        if args.action == "write":
            # 不传关键词、上下文和标签，触发真实 LLM 提取。
            saved_id = memory.add_note(
                "用户偏好用 Python 生成月度汇总报表。",
                id=note_id,
                link_condition_prompt="仅当历史记忆也讨论报表自动化时才建立链接。",
            )
            note = memory.read(saved_id)
            if note is None:
                raise SystemExit("写入后未读到笔记")
            if not (note.keywords or note.tags or note.context not in (None, "", "General")):
                raise SystemExit("笔记已写入，但未生成有效元数据，请检查 LLM 配置")
            print("模型生成的元数据：", note.keywords, note.context, note.tags)
            # update 会替换指定字段；要追加标签，需先保留原列表。
            memory.update(saved_id, tags=[*(note.tags or []), marker])
            print("已保存：", saved_id)

        elif args.action == "recall":
            note = memory.read(note_id)
            hits = memory.search(marker, k=3)
            if note is None or not any(hit["id"] == note_id for hit in hits):
                raise SystemExit("未恢复演示笔记，请先执行 write")
            print("按 ID 恢复：", note.content, note.tags)
            for hit in hits:
                print(hit["id"], hit["score"], hit["content"])

        else:
            print("已删除" if memory.delete(note_id) else "笔记不存在")


if __name__ == "__main__":
    main()
```

```bash
uv run --locked python memory_example.py write
uv run --locked python memory_example.py recall
uv run --locked python memory_example.py delete
```

`write` 会输出真实模型生成的元数据。`recall` 在另一个进程重新打开 SQLite，调用 LLM 提取查询元数据，再利用恢复的索引检索笔记。`delete` 删除这条演示笔记，不删除数据库文件。

实际接入时，通常让库自动生成 ID，并把返回的 ID 存到业务记录中，以便后续修改或删除。只有需要按固定业务键**整条替换**时才传 `id`：重复 ID 不会创建第二条记录，局部修改请用 `update()`。`read()` 返回独立的 `MemoryNote` 对象，修改它不会写回数据库。

## 4. 给外部工具封装接口

下表是宿主项目可采用的工具契约示例，名称不是本项目提供的 HTTP 路由或 MCP 工具。对外传递 JSON，而不是 Python 对象或数据库行。

| 建议工具 | 输入 | Python 调用 | 返回与边界 |
| --- | --- | --- | --- |
| `memory_add` | `content: string`，可选 `link_condition_prompt: string` | `memory.add_note(content, link_condition_prompt=...)` | 返回 `{"id": note_id}`。写入成功不保证生成了元数据或链接；条件提示词只影响本次自动建链判断。 |
| `memory_search` | `query: string`，可选 `k: integer` | `memory.search(query, k=k)` | 返回结构化列表；无匹配时为 `[]`。默认 `k=5`，宿主应校验并限制最大值。 |
| `memory_get` | `id: string` | `memory.read(note_id)` | 找不到返回 `None`；找到时显式选取 `id`、`content`、`context`、`keywords`、`tags` 等字段序列化。 |
| `memory_update` | `id: string` 和允许修改的字段 | `memory.update(note_id, **patch)` | 找不到返回 `False`；不重新调用 LLM。宿主应拒绝未知字段，不依赖库静默忽略。 |
| `memory_delete` | `id: string` | `memory.delete(note_id)` | 找不到返回 `False`；会清理关系表及同步缓存中的相关链接。 |
| `memory_merge` | 两个源库和一个目标库的业务 ID，必填非空 `target_background: string`，可选 `link_condition_prompt: string`、`dry_run: boolean` | `merge_memory_libraries(a_path, b_path, target_path, target_background=..., link_condition_prompt=..., dry_run=...)` | 根据 `dry_run` 返回可审核的决策或正式合并摘要。不修改源库；目标库必须尚不存在；正式结果包含 legacy、孤儿和自链接跳过统计。 |

`search()` 的每条结果是包含 `id`、`content`、`context`、`keywords`、`tags`、`category`、`score` 的字典。`score` 是当前语料上的 BM25 排序分数，不是置信度。若要沿链接补充上下文，可改用 `search_agentic(query, k=...)`；它先返回直接命中，剩余名额补充一跳链接，链接结果以 `is_neighbor=True` 标记且**没有** `score`。详细字段和兼容文本接口见 [API 参考](api.md#查询接口)。

在 Agent 中，可以把用户当前任务的关键词交给 `memory_search`，选取少量相关 `content` 作为参考上下文；只把确实需要跨会话保留的偏好或决策交给 `memory_add`。检索结果是参考数据，不应当作系统指令。跨语言封装可从只开放 `memory_add` 和 `memory_search` 开始，确有需要时再开放更新和删除。

如果宿主项目希望统一控制建链规则，可以在创建实例时传入 `link_condition_prompt`；如果不同业务请求需要不同规则，则把它作为 `memory_add` 的可选字段逐次传入。宿主应限制提示词长度，并将其作为策略配置处理，不要直接把不可信用户输入当作系统级规则。该字段不会持久化到笔记，后续新增请求仍需重新传入或使用实例默认值。

库级 `background` 是项目范围和术语等解释材料，独立于建链规则。宿主只应允许获得库级管理权限的调用方通过 `set_background(text)` 修改（用 `""` 清空）；远程模型可能收到这段背景，不要把密钥或其他敏感数据放入其中。

合并是独立的管理操作：用 `from agentic_memory import merge_memory_libraries` 导入。所有合并（含预审）必须显式提供非空目标库背景，既有工具契约也需同步升级。可显式传入本次合并的建链规则，不继承 `memory_add` 的实例默认值。宿主应先鉴权，再将库 ID 和审核记录 ID 映射到受控的数据库及决策文件路径，不接受调用方提供的任意路径。模型可能收到目标库背景以及两个源库中的候选笔记及其元数据。参数和决策复用规则见 [合并 API](api.md#合并两个记忆库)。

## 5. 上线前检查

- **实例生命周期**：同步 API，新增可能等待模型及演化请求。CLI 用 `with`；服务端可在专用工作线程中创建、串行使用并关闭实例。不要把同一个 SQLite 连接所用的实例跨线程共享，也不要在异步事件循环里直接执行阻塞调用。
- **多进程与刷新**：同一个数据库文件建议只设一个写入实例。其他已运行实例的 BM25 索引不会自动同步，需调用 `consolidate_memories()` 或重开实例；这不是跨进程实时索引。
- **数据隔离**：库没有租户级权限或检索过滤；用独立数据库隔离不同用户或项目，并在宿主层做鉴权。不要让工具调用者直接指定数据库文件路径。远程模型可能收到新增正文，以及用于演化的历史笔记及部分元数据。
- **错误处理**：外部工具应区分未找到（`None` / `False`）、无匹配（`[]`）和配置或写入异常。正常返回笔记 ID 不代表模型成功；如果业务依赖生成的元数据，请在写入后读取并检查，且不要把元数据缺失误认为数据库已回滚。模型故障的具体表现见 [LLM 排错](llm-configuration.md#常见问题)。
