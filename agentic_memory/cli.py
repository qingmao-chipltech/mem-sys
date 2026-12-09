"""Interactive terminal interface for Agentic Memory."""

import argparse
import json
import shlex
import sqlite3
import sys
from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.history import InMemoryHistory

from . import merge_memory_libraries
from .library_settings import normalize_background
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


def _link_ids(value):
    ids = _csv(value)
    if not ids and value != "":
        raise argparse.ArgumentTypeError('请输入目标 ID；只有 --links "" 表示清空')
    return ids


def _merge_options(parser, *, required=False):
    parser.add_argument("--output", required=required, help="融合目标数据库路径")
    parser.add_argument("--dry-run", action="store_true", help="只生成可编辑融合决策")
    parser.add_argument("--decisions", help="融合决策 JSON 文件路径")
    parser.add_argument("--background-file", type=Path, required=required,
                        help="目标记忆库背景文件（UTF-8，融合时必需）")


def _read_background_file(path, *, nonempty=False):
    try:
        background = path.read_bytes().decode("utf-8")
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"无法读取 UTF-8 背景文件：{path}: {exc}") from exc
    background = normalize_background(background)
    if nonempty and not background:
        raise ValueError("--background-file 指定的背景不能为空")
    return background


def _command_parser():
    parser = CommandParser(prog="memory", description="记忆操作：用引号包住含空格的参数。")
    commands = parser.add_subparsers(dest="command", required=True, metavar="命令")

    add = commands.add_parser("add", help="新增记忆")
    add.add_argument("content", type=_text, help="记忆正文")
    add.add_argument("--link-condition", dest="link_condition_prompt",
                     help="本次新增的自定义建链条件提示词")
    update = commands.add_parser("update", help="修改记忆（未指定的字段保持不变）")
    update.add_argument("id")
    update.add_argument("--content", type=_text, help="新正文")
    for command in (add, update):
        command.add_argument("--tags", type=_csv, help="标签，以英文逗号分隔")
        command.add_argument("--keywords", type=_csv, help="关键词，以英文逗号分隔")
        command.add_argument("--context", help="上下文")
        command.add_argument("--category", help="手动设置分类（新增时不填则留空）")
    add.add_argument("--links", type=_link_ids, help="单向链接的目标 ID，以英文逗号分隔；忽略无效 ID")
    update.add_argument("--links", type=_link_ids,
                        help='替换全部出链，以英文逗号分隔；全无效则拒绝更新，用 --links "" 清空')

    listing = commands.add_parser("list", help="按写入顺序从新到旧列出记忆")
    listing.add_argument("--limit", type=_positive, default=20, help="每页条数（默认 20）")
    listing.add_argument("--offset", type=_nonnegative, default=0, help="跳过的条数（默认 0）")
    search = commands.add_parser("search", help="提取查询元数据并按 BM25 相似度检索")
    search.add_argument("query", type=_text, help="检索词")
    search.add_argument("-k", type=_positive, default=5, help="最多返回条数（默认 5）")
    search.add_argument("--agentic", action="store_true", help="用关联笔记补充结果")

    commands.add_parser("show", help="按 ID 查看完整记忆").add_argument("id")
    commands.add_parser("delete", help="按 ID 删除记忆（需确认）").add_argument("id")
    background = commands.add_parser("background", help="查看或设置记忆库背景")
    background_commands = background.add_subparsers(dest="background_command", required=True,
                                                     metavar="操作")
    background_commands.add_parser("show", help="查看当前记忆库背景")
    set_background = background_commands.add_parser("set", help="从 UTF-8 文件设置背景")
    set_background.add_argument("--file", type=Path, required=True, help="UTF-8 背景文件")
    background_commands.add_parser("clear", help="清除当前记忆库背景")
    merge = commands.add_parser("merge", help="将两个 SQLite 记忆库合并到一个新文件")
    merge.add_argument("source_a", metavar="SOURCE_A", help="第一个源数据库")
    merge.add_argument("source_b", metavar="SOURCE_B", help="第二个源数据库")
    _merge_options(merge, required=True)
    merge.add_argument("--link-condition", dest="link_condition_prompt",
                       help="本次合并的跨库建链条件；不传时使用会话默认值")
    return parser


def _preview(content):
    line = " ".join(content.split())
    preview = line if len(line) <= 80 else line[:80] + "…"
    return repr(preview)


def _run_command(memory, args):
    command = args.command
    if command == "merge":
        background = _read_background_file(args.background_file, nonempty=True)
        rule = args.link_condition_prompt
        if rule is None:
            rule = memory.link_condition_prompt
        result = merge_memory_libraries(
            args.source_a, args.source_b, args.output, dry_run=args.dry_run,
            decisions_path=args.decisions, llm=memory.llm_controller,
            link_condition_prompt=rule,
            target_background=background,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif command == "background":
        if args.background_command == "show":
            print(memory.get_background())
        elif args.background_command == "set":
            memory.set_background(_read_background_file(args.file))
            print("已设置记忆库背景。")
        else:
            memory.set_background("")
            print("已清除记忆库背景。")
    elif command in ("add", "update"):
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
        except (ValueError, TypeError, OSError, RuntimeError, sqlite3.Error) as exc:
            print(f"操作失败：{exc}", file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description="启动 Agentic Memory 交互式命令行。")
    parser.add_argument("--merge", nargs=2, metavar=("SOURCE_A", "SOURCE_B"),
                        help="融合两个 SQLite 记忆库，而不是启动交互会话")
    _merge_options(parser)
    parser.add_argument("--db-path", help="SQLite 文件（默认读取 AGENTIC_MEMORY_DB_PATH，否则使用 memory.db）")
    parser.add_argument("--config", type=Path, help="LLM JSON 配置文件（启动时必须验证 LLM 可用）")
    parser.add_argument("--link-condition", dest="link_condition_prompt",
                        help="自定义建链条件提示词（交互会话默认规则，或融合时的新跨库链接规则）")
    args = parser.parse_args(argv)
    if args.config is not None and not args.config.is_file():
        parser.error(f"找不到 LLM 配置文件：{args.config}")
    if args.merge:
        if not args.output:
            parser.error("--merge 必须同时指定 --output")
        if args.background_file is None:
            parser.error("--merge 必须同时指定 --background-file")
        try:
            background = _read_background_file(args.background_file, nonempty=True)
            result = merge_memory_libraries(
                *args.merge, args.output, dry_run=args.dry_run, decisions_path=args.decisions,
                link_condition_prompt=args.link_condition_prompt,
                target_background=background,
                llm_kwargs={"config_path": args.config} if args.config is not None else None,
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        except (ValueError, ImportError, OSError, sqlite3.Error, RuntimeError) as exc:
            print(f"融合失败：{exc}", file=sys.stderr)
            return 1
    try:
        with AgenticMemorySystem(db_path=args.db_path, config_path=args.config,
                                 link_condition_prompt=args.link_condition_prompt) as memory:
            return _shell(memory)
    except (ValueError, ImportError, OSError, sqlite3.Error, RuntimeError) as exc:
        print(f"无法启动记忆系统：{exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print()
        return 130


if __name__ == "__main__":
    sys.exit(main())
