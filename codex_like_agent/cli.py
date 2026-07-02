"""Command-line runner for the Codex-like self-loop agent."""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time
from pathlib import Path

from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.tools.mcp_client import MCPStdioToolClient
from codex_like_agent.agent import DEFAULT_SYSTEM_PROMPT, CodexLikeAgent
from codex_like_agent.tools import ALLOW_DANGEROUS_ENV, build_builtin_tools


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a Codex-like self-loop coding agent using agent-mfem LLM/logging."
    )
    parser.add_argument("task", nargs="*", help="Task text. If omitted, stdin is used.")
    parser.add_argument("--task-file", help="Read task text from a file.")
    parser.add_argument("--workspace", default=".", help="Workspace root. Default: current directory.")
    parser.add_argument("--max-iters", type=int, default=30, help="Maximum LLM loop iterations.")
    parser.add_argument("--model", default=None, help="Override ECNU_MODEL/OPENAI_MODEL.")
    parser.add_argument("--temperature", type=float, default=0.1, help="LLM temperature.")
    parser.add_argument("--log", default=None, help="Log base path. Writes .jsonl and .log.")
    parser.add_argument("--use-mcp", action="store_true", help="Load tools through an MCP stdio server.")
    parser.add_argument(
        "--mcp-command",
        default=sys.executable,
        help="MCP server command when --use-mcp is set.",
    )
    parser.add_argument(
        "--mcp-arg",
        action="append",
        default=None,
        help="One MCP server argv item. Repeat to pass multiple args.",
    )
    parser.add_argument(
        "--system-prompt-file",
        help="Replace the default Codex-like system prompt with this file.",
    )
    parser.add_argument(
        "--dangerous",
        action="store_true",
        help=f"Allow commands blocked by the bash safety guard by setting {ALLOW_DANGEROUS_ENV}=1.",
    )
    return parser


async def async_main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    workspace = Path(args.workspace).expanduser().resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    task = _read_task(args)
    system_prompt = _read_system_prompt(args.system_prompt_file)

    if args.dangerous:
        os.environ[ALLOW_DANGEROUS_ENV] = "1"

    log_path = Path(args.log) if args.log else Path("logs") / f"codex_like_{time.strftime('%Y%m%d_%H%M%S')}"
    llm = LLMClient(model=args.model, temperature=args.temperature)

    print(f"workspace: {workspace}")
    print(f"log: {log_path.with_suffix('.log')}")

    with RunLogger(log_path) as log:
        if args.use_mcp:
            mcp_args = args.mcp_arg or ["-m", "codex_like_agent.mcp_server"]
            env = os.environ.copy()
            env["CODEX_AGENT_WORKSPACE"] = str(workspace)
            async with MCPStdioToolClient(
                args.mcp_command,
                mcp_args,
                cwd=str(Path.cwd()),
                env=env,
            ) as mcp_client:
                print("tools:", ", ".join(tool.name for tool in mcp_client.tools))
                agent = CodexLikeAgent(
                    llm,
                    mcp_client.tools,
                    system_prompt=system_prompt,
                    max_iters=args.max_iters,
                    logger=log,
                )
                result = await agent.run(task)
        else:
            tools = build_builtin_tools(workspace)
            print("tools:", ", ".join(tool.name for tool in tools))
            agent = CodexLikeAgent(
                llm,
                tools,
                system_prompt=system_prompt,
                max_iters=args.max_iters,
                logger=log,
            )
            result = await agent.run(task)

        print("\n=== answer ===")
        print(result.answer)
        print("\n=== run summary ===")
        for key, value in log.summary().items():
            print(f"  {key}: {value}")
    return 0


def main() -> None:
    raise SystemExit(asyncio.run(async_main()))


def _read_task(args: argparse.Namespace) -> str:
    if args.task_file:
        return Path(args.task_file).read_text(encoding="utf-8")
    joined = " ".join(args.task).strip()
    if joined:
        return joined
    if not sys.stdin.isatty():
        return sys.stdin.read().strip()
    raise SystemExit("missing task: pass text, --task-file, or stdin")


def _read_system_prompt(path: str | None) -> str:
    if not path:
        return DEFAULT_SYSTEM_PROMPT
    return Path(path).read_text(encoding="utf-8")


if __name__ == "__main__":
    main()
