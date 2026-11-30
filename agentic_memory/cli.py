"""Interactive terminal interface for Agentic Memory."""

import argparse
import json
import shlex
import sqlite3
import sys
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory

from .memory_system import AgenticMemorySystem


class CommandParser(argparse.ArgumentParser):
    def error(self, message):
        raise ValueError(message)


def _nonnegative(value):
    number = int(value)
    if not 0 <= number <= 2**63 - 1:
        raise argparse.ArgumentTypeError("请输入 0 到 2^63-1 之间的整数")
    return number


def _positive(value):
    number = _nonnegative(value)
    if number == 0:
        raise argparse.ArgumentTypeError("请输入正整数")
    return number


def _text(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("正文和检索词不能为空")
    return value


def _csv(value):
    return [item.strip() for item in value.split(",") if item.strip()]


def _command_parser():
    parser = CommandParser(prog="memory", description="记忆操作：用引号包住含空格的参数。")
    commands = parser.add_subparsers(dest="command", required=True, metavar="命令")

    add = commands.add_parser("add", help="新增记忆")
    add.add_argument("content", type=_text, help="记忆正文")
    update = commands.add_parser("update", help="修改记忆（未指定的字段保持不变）")
    update.add_argument("id")
    update.add_argument("--content", type=_text, help="新正文")
    for command in (add, update):
        command.add_argument("--tags", type=_csv, help="标签，以英文逗号分隔")
        command.add_argument("--keywords", type=_csv, help="关键词，以英文逗号分隔")
        command.add_argument("--context", help="上下文")
        command.add_argument("--category", help="手动设置分类（新增时不填则留空）")

    link = commands.add_parser("link", help="创建结构化链接")
    link.add_argument("source_id")
    link.add_argument("target_id")
    link.add_argument("--relation", choices=("related", "conflict"), default="related")
    link.add_argument("--confidence", type=float)
    link.add_argument("--reason")
    link.add_argument("--both", action="store_true", help="同时创建反向链接")
    unlink = commands.add_parser("unlink", help="删除结构化链接")
    unlink.add_argument("source_id")
    unlink.add_argument("target_id")
    unlink.add_argument("--relation", choices=("related", "conflict"))
    unlink.add_argument("--both", action="store_true", help="同时删除反向链接")
    links = commands.add_parser("links", help="列出结构化链接")
    links.add_argument("id")
    links.add_argument("--relation", choices=("related", "conflict"))

    listing = commands.add_parser("list", help="按写入顺序从新到旧列出记忆")
    listing.add_argument("--limit", type=_positive, default=20, help="每页条数（默认 20）")
    listing.add_argument("--offset", type=_nonnegative, default=0, help="跳过的条数（默认 0）")
    search = commands.add_parser("search", help="提取查询元数据并按 BM25 相似度检索")
    search.add_argument("query", type=_text, help="检索词")
    search.add_argument("-k", type=_positive, default=5, help="最多返回条数（默认 5）")
    search.add_argument("--agentic", action="store_true", help="用关联笔记补充结果")

    commands.add_parser("show", help="按 ID 查看完整记忆").add_argument("id")
    commands.add_parser("delete", help="按 ID 删除记忆（需确认）").add_argument("id")
    return parser


def _preview(content):
    line = " ".join(content.split())
    preview = line if len(line) <= 80 else line[:80] + "…"
    return repr(preview)


def _run_command(memory, args):
    command = args.command
    if command in ("add", "update"):
        fields = {key: value for key, value in vars(args).items()
                  if key not in ("command", "id") and value is not None}
        if command == "add":
            print(f"已新增：{memory.add_note(**fields)}")
        elif not fields:
            raise ValueError("请至少指定一个要修改的字段；用 help update 查看参数。")
        elif memory.update(args.id, **fields):
            print(f"已更新：{args.id}")
        else:
            print(f"未找到记忆：{args.id!r}")
    elif command == "link":
        if memory.add_link(args.source_id, args.target_id, relation=args.relation,
                           confidence=args.confidence, reason=args.reason,
                           bidirectional=args.both):
            print("已创建链接。")
        else:
            print("源记忆或目标记忆不存在。")
    elif command == "unlink":
        print("已删除链接。" if memory.remove_link(
            args.source_id, args.target_id, relation=args.relation,
            bidirectional=args.both) else "未找到链接。")
    elif command == "links":
        print(json.dumps(memory.list_links(args.id, relation=args.relation),
                         ensure_ascii=False, indent=2))
    elif command == "list":
        notes = memory.list_notes(limit=args.limit, offset=args.offset)
        if not notes:
            print("当前页没有记忆。")
        for note in notes:
            print(f"{note.id!r}  {_preview(note.content)}")
    elif command == "search":
        search = memory.search_agentic if args.agentic else memory.search
        hits = search(args.query, k=args.k)
        if not hits:
            print("没有找到匹配的记忆。")
        for hit in hits:
            label = "关联笔记" if hit.get("is_neighbor") else f"BM25={hit['score']:.3f}"
            print(f"{hit['id']!r}  [{label}]  {_preview(hit['content'])}")
    elif command in ("show", "delete"):
        note = memory.read(args.id)
        if note is None:
            print(f"未找到记忆：{args.id!r}")
        elif command == "show":
            print(json.dumps(vars(note), ensure_ascii=False, indent=2))
        elif input(f"确定删除 {args.id!r}？[y/N] ").strip().lower() not in ("y", "yes"):
            print("已取消删除。")
        elif memory.delete(args.id):
            print(f"已删除：{args.id}")
        else:
            print(f"未找到记忆：{args.id!r}")


def _shell(memory):
    parser = _command_parser()
    interactive = sys.stdin.isatty() and sys.stdout.isatty()
    # Only the main prompt records history; confirmations still use input().
    prompt = PromptSession(history=InMemoryHistory()).prompt if interactive else input
    print(f"记忆数据库：{memory.db_path}")
    print("输入 help 查看命令，exit 退出。")
    if interactive:
        print("按 ↑ / ↓ 浏览本次会话的命令历史。")
    while True:
        try:
            line = prompt("memory> ")
        except EOFError:
            print()
            return 0
        except KeyboardInterrupt:
            print()
            return 130

        try:
            tokens = shlex.split(line)
            if not tokens:
                continue
            if tokens in (["exit"], ["quit"]):
                return 0
            if tokens[0] == "help":
                tokens = tokens[1:] + ["--help"]
            _run_command(memory, parser.parse_args(tokens))
        except SystemExit as exc:
            if exc.code != 0:
                raise
        except EOFError:
            print("\n输入已结束，未确认的操作已取消。")
            return 0
        except KeyboardInterrupt:
            print("\n操作已中断。")
        except (ValueError, TypeError, sqlite3.Error) as exc:
            print(f"操作失败：{exc}", file=sys.stderr)


def _merge_parser():
    """Build the non-interactive database merge parser.

    This is deliberately separate from the interactive parser: adding a
    subcommand must not change the long-standing ``agentic-memory --db-path``
    invocation.
    """
    parser = argparse.ArgumentParser(
        prog="agentic-memory merge",
        description="合并两个 Agentic Memory SQLite 数据库，并输出合并报告。",
    )
    parser.add_argument("source_a", metavar="A", help="左侧 SQLite 数据库")
    parser.add_argument("source_b", metavar="B", help="右侧 SQLite 数据库")
    parser.add_argument("--output", "-o", metavar="C", required=True,
                        help="目标 SQLite 数据库（dry-run 时仍用于校验目标路径）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只生成候选和决策，不写入目标数据库")
    parser.add_argument("--decisions", dest="decisions_path", metavar="FILE",
                        help="决策 JSON 文件；可编辑后再次执行以应用决策")
    parser.add_argument("--config", dest="config_path", metavar="FILE",
                        help="远程 LLM 配置 JSON 文件")
    parser.add_argument("--top-k", type=_positive, default=5,
                        help="每条笔记从另一库召回的候选数（默认 5）")
    return parser


def _run_merge(argv):
    parser = _merge_parser()
    args = parser.parse_args(argv)
    if args.config_path is not None and not Path(args.config_path).is_file():
        parser.error(f"找不到 LLM 配置文件：{args.config_path}")
    from .merge import merge_memory_libraries

    result = merge_memory_libraries(
        args.source_a,
        args.source_b,
        args.output,
        dry_run=args.dry_run,
        decisions_path=args.decisions_path,
        config_path=args.config_path,
        top_k=args.top_k,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


def main(argv=None):
    # Keep the original interactive CLI intact while providing a conventional
    # non-interactive subcommand for database operations.
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "merge":
        try:
            return _run_merge(argv[1:])
        except KeyboardInterrupt:
            return 130
        except (ValueError, ImportError, OSError, sqlite3.Error, RuntimeError) as exc:
            print(f"合并失败：{exc}", file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(description="启动 Agentic Memory 交互式命令行。")
    parser.add_argument("--db-path", help="SQLite 文件（默认读取 AGENTIC_MEMORY_DB_PATH，否则使用 memory.db）")
    parser.add_argument("--config", type=Path, help="LLM JSON 配置文件（启动时必须验证 LLM 可用）")
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error(f"找不到 LLM 配置文件：{args.config}")
    try:
        with AgenticMemorySystem(db_path=args.db_path, config_path=args.config) as memory:
            return _shell(memory)
    except (ValueError, ImportError, OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"无法启动记忆系统：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
