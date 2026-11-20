"""闭环 Flow demo: NL / DSL → SANITY_CHECK → (RUN → DIAGNOSE → REPAIR → CONFIRM)* → DONE/HALT。

给一份自然语言需求或 DSL,跑运行前数值检查 + 编译运行 + 失败自愈闭环;终端可确认修改,
直到收敛或触发 HALT。

Run:
    # 自然语言需求: NL → DSL → 闭环(全链, 需 LLM)
    python demo/flow_demo.py "二维 0.1m 见方钢板,左 200℃ 右 0℃,其余绝热"
    # 从 UTF-8 文本文件读取自然语言需求
    python demo/flow_demo.py --prompt case/case101/prompt.txt
    # 给一份现成 DSL: 直接进闭环
    python demo/flow_demo.py examples/steady_heat_multimat_2d.json
    # 只做 VALIDATE + SANITY_CHECK 并打印报告(仅 DSL 输入, 不需 LLM/MFEM) —— 验证 L1 规则最省事
    python demo/flow_demo.py --sanity-only examples/steady_heat_multimat_2d.json
    # 消融: 关闭运行前 SANITY_CHECK
    python demo/flow_demo.py --no-sanity examples/steady_heat_2d.json
    # 消融: 只用确定性 D/H 档修复, 且诊断不调 LLM —— 全程零 LLM 自愈
    python demo/flow_demo.py --yes --repair-policy deterministic_only --no-llm-diagnose
    # 消融: 绕过 D/H 档, 全部交给 LLM(对照组)
    python demo/flow_demo.py --yes --repair-policy llm_only
    # 非交互(自动采纳修复), 便于脚本复现
    python demo/flow_demo.py --yes examples/steady_heat_2d.json
    # 不给参数: 用 steady_heat_2d 注入 max_iter=2 演示「不收敛→自愈」
    python demo/flow_demo.py

环境: NL 解析(PARSE)与修复(REPAIR)需 .env 里的 ECNU 凭据; RUN 需本机 MFEM
(路径由 runner.mfem_dir() 统一解析: MFEM_DIR 优先, 否则探测 ~/Desktop/mfem-4.8
与本仓库上级目录的 mfem-4.8)。
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from agent_mfem.agent.console_input import read_line
from agent_mfem.accuracy import AccuracyPolicy, constrain_input_dsl, locked_paths
from agent_mfem.dsl import HeatDSL
from agent_mfem.dsl.sanity import sanity_check
from agent_mfem.flow.pipeline import run_from_intent, run_repair_loop
from agent_mfem.llm import LLMClient
from agent_mfem.observability import RunLogger
from agent_mfem.runner import is_built, mfem_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _read_prompt_file(filename: str) -> str:
    """读取 UTF-8 需求文件(兼容 BOM), 保留多行内容。"""
    try:
        text = Path(filename).read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as exc:
        raise argparse.ArgumentTypeError(f"无法读取需求文件 {filename}: {exc}") from exc
    if not text.strip():
        raise argparse.ArgumentTypeError(f"需求文件不能为空: {filename}")
    return text


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="flow_demo.py",
        description=(
            "MFEM 热仿真强流程 Agent 闭环 demo: "
            "NL/DSL → SANITY_CHECK → RUN → DIAGNOSE → REPAIR → DONE/HALT"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            '  python demo/flow_demo.py "二维0.1m钢板,左200℃右0℃,其余绝热"\n'
            "  python demo/flow_demo.py --prompt case/case101/prompt.txt\n"
            "  python demo/flow_demo.py examples/steady_heat_multimat_2d.json\n"
            "  python demo/flow_demo.py --sanity-only examples/steady_heat_2d.json\n"
            "  python demo/flow_demo.py --yes --repair-policy deterministic_only "
            "--no-llm-diagnose   # 零 LLM 自愈\n"
            "  python demo/flow_demo.py            # 内置自愈演示\n"
        ),
    )
    p.add_argument(
        "input",
        nargs="*",
        help="自然语言需求(多词请加引号), 或 DSL JSON 文件路径; 省略 = 内置自愈演示",
    )
    p.add_argument(
        "--prompt", type=_read_prompt_file, metavar="FILE",
        help="从 UTF-8 文本文件(.txt)读取热仿真需求; 不可与位置参数或 --sanity-only 同用",
    )
    p.add_argument("--no-sanity", action="store_true", help="关闭运行前 SANITY_CHECK(消融)")
    p.add_argument(
        "--repair-policy",
        choices=("full", "deterministic_only", "llm_only"),
        default="full",
        help=(
            "修复策略(消融): full=确定性 D/H 优先, LLM 兜底(默认); "
            "deterministic_only=只用 D/H, 修不了就交给用户; llm_only=绕过 D/H, 全交给 LLM"
        ),
    )
    p.add_argument(
        "--no-llm-diagnose",
        action="store_true",
        help="DIAGNOSE 只用规则, 不做 LLM 增强; 与 --repair-policy deterministic_only 合用即全程零 LLM",
    )
    p.add_argument(
        "--dump-solution",
        action="store_true",
        help="额外写出 <output.name>.mesh/.gf(MFEM 格式, 全精度), 供 probe_field 逐点取值与评分",
    )
    p.add_argument(
        "--sanity-only",
        action="store_true",
        help="只做 VALIDATE + SANITY_CHECK 并打印报告后退出(仅限 DSL 输入, 不需 LLM/MFEM)",
    )
    p.add_argument(
        "-y", "--yes", action="store_true", help="自动采纳 Agent 修复建议(非交互, 便于脚本复现)"
    )
    p.add_argument(
        "--max-attempts", type=int, default=5, metavar="N", help="修复循环预算(默认 5)"
    )
    p.add_argument("--no-state-snapshot", action="store_true", help="解析阶段不附加已填写 DSL 快照（消融实验）")
    p.add_argument("--no-accuracy-check", action="store_true", help="关闭无参考解 ZZ 精度检查（消融）")
    p.add_argument("--accuracy-mode", choices=("report", "adaptive"), default="adaptive",
                   help="report 仅记录 ZZ 风险；adaptive 未达标尝试改进（默认）")
    p.add_argument("--accuracy-strategy", choices=("llm", "p_first", "h_first"),
                   help="独立精度策略；固定策略每轮优先升阶/加密，不可用时换另一动作。省略保持旧行为")
    p.add_argument("--accuracy-target", type=float, default=0.02, help="相对 ZZ 指标目标，默认 0.02；不是温度 RMS")
    p.add_argument("--max-accuracy-attempts", type=int, default=2, help="精度改进次数，默认 2，与错误修复预算独立")
    p.add_argument("--accuracy-max-order", type=int, default=4, help="精度改进允许的最高阶次，默认 4")
    p.add_argument("--accuracy-max-dofs", type=int, default=200000, help="ZZ 检查路径求解前的自由度上限")
    p.add_argument("--temporal-target-k", type=float, help="瞬态时间步减半检查容差（K），默认关闭")
    p.add_argument("--temporal-adapt", action=argparse.BooleanOptionalAction, default=None,
                   help="开启时间检查后，默认允许调整未指定或标为初始值的步长；--no-temporal-adapt 仅诊断")
    p.add_argument("--initial-parameter", action="append", choices=("mesh", "order", "dt", "solver_tol", "max_iter"),
                   default=[], help="将给出的数值标记为可调整初值，可重复；明确固定或禁止修改时优先锁定")
    p.add_argument("--accuracy-lock-dt", action="store_true", help="锁住正式解的时间步长，适用于所有修复阶段")
    p.add_argument("--temporal-strategy", choices=("halve", "llm"),
                   help="超差且允许改步长时，由规则或 LLM 提议采用已复算的半步解")
    p.add_argument("--temporal-max-pairs", type=int, default=3, help="半步复算总次数上限（1 至 5）")
    p.add_argument("--accuracy-lock-order", action="store_true", help="锁住正式解的有限元阶数")
    p.add_argument("--accuracy-lock-mesh", action="store_true", help="锁住正式解的网格划分参数")
    p.add_argument("--confirm-numerics", action="store_true", help="对允许变更的数值参数也逐次确认")
    p.add_argument("-q", "--quiet", action="store_true", help="降低日志噪音(只显示 WARNING+)")
    args = p.parse_args(argv)
    if (args.temporal_adapt or args.temporal_strategy == "llm") and args.temporal_target_k is None:
        p.error("时间步自适应或 LLM 时间步策略需要 --temporal-target-k")
    try:
        args.accuracy_policy = AccuracyPolicy(
            enabled=not args.no_accuracy_check, relative_target=args.accuracy_target,
            mode=args.accuracy_mode, strategy=args.accuracy_strategy,
            max_attempts=args.max_accuracy_attempts, max_order=args.accuracy_max_order,
            max_dofs=args.accuracy_max_dofs,
            initial_parameters=tuple(args.initial_parameter), temporal_target_k=args.temporal_target_k,
            temporal_strategy=args.temporal_strategy or ("llm" if args.accuracy_strategy == "llm" else "halve"),
            temporal_adapt=args.temporal_target_k is not None and args.temporal_adapt is not False and not args.accuracy_lock_dt,
            allow_time_step_change=not args.accuracy_lock_dt,
            temporal_max_pairs=args.temporal_max_pairs,
            allow_order_increase=not args.accuracy_lock_order,
            allow_mesh_refinement=not args.accuracy_lock_mesh,
        )
    except ValueError as exc:
        p.error(str(exc))
    if args.prompt is not None:
        if args.input:
            p.error("--prompt 不能与位置参数同时使用，请选择一种输入方式")
        if args.sanity_only:
            p.error("--sanity-only 仅支持 DSL JSON 输入，不能与 --prompt 同时使用")
    return args


def _resolve_input(tokens: list[str]) -> tuple[str, object]:
    """把位置参数解析为 (mode, value): ('intent', text) | ('dsl', Path) | ('demo', None)。"""
    arg = " ".join(tokens).strip()
    if not arg:
        return "demo", None
    if Path(arg).is_file():
        return "dsl", Path(arg)
    return "intent", arg


# ---------------------------------------------------------------------------
# environment
# ---------------------------------------------------------------------------


def _load_env() -> None:
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


def _detect_llm() -> str | None:
    """已配置的 LLM 模型名, 或 None。"""
    if os.environ.get("ECNU_API_KEY"):
        return os.environ.get("ECNU_MODEL") or "ecnu"
    if os.environ.get("OPENAI_API_KEY"):
        return os.environ.get("OPENAI_MODEL") or "openai"
    return None


def _detect_mfem() -> str | None:
    """已编译好的 MFEM 路径, 或 None(RUN 不可用)。探测逻辑在 runner 里, 各入口共用。"""
    d = mfem_dir()
    return str(d) if is_built(d) else None


def _setup_logging(quiet: bool) -> None:
    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
        stream=sys.stdout,
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)


# ---------------------------------------------------------------------------
# output rendering
# ---------------------------------------------------------------------------

_RULE = "─" * 66
_LEVEL_MARK = {"error": "✖ error   ", "warning": "⚠ warning ", "suggestion": "○ suggest "}


def _print_header(mode: str, value: object, args: argparse.Namespace, llm: str | None, mfem: str | None) -> None:
    label = {"intent": "自然语言需求", "dsl": "DSL 文件", "demo": "内置自愈演示"}[mode]
    shown = value if mode != "demo" else "steady_heat_2d + 注入 max_iter=2"
    print("═" * 66)
    print("  agent-mfem 强流程 Agent — 闭环 demo")
    print(_RULE)
    print(f"  输入模式 : {label}")
    print(f"  输入     : {shown}")
    print(
        f"  选项     : sanity={'off' if args.no_sanity else 'on'}  "
        f"confirm={'auto' if args.yes else '交互'}  max_attempts={args.max_attempts}"
    )
    print(
        f"  消融     : repair_policy={args.repair_policy}  "
        f"llm_diagnose={'off' if args.no_llm_diagnose else 'on'}"
    )
    print(
        f"  环境     : LLM={llm or '未配置(NL/修复不可用)'}  "
        f"MFEM={mfem or '未找到(RUN 不可用)'}"
    )
    print("═" * 66)


def _print_sanity(report) -> None:
    print(f"\n{_RULE}\nSANITY_CHECK (运行前数值合理性)")
    if report is None:
        print("  (已跳过 / 未执行)")
        return
    if not report.issues:
        print("  无 issue ✓")
        return
    for i in report.issues:
        print(f"  {_LEVEL_MARK.get(i.level, i.level)} {i.code}  [{i.field}]")
        print(f"      {i.message}")


def _print_trace(trace: list) -> None:
    print(f"\n{_RULE}\n闭环轨迹")
    for i, t in enumerate(trace, 1):
        print(f"  {i:2}. {t}")


def _print_accuracy(state: dict) -> None:
    print(f"\n{_RULE}\nACCURACY_CHECK (无参考解 ZZ 空间指标，不是真实 RMS)")
    if state.get("accuracy_policy"):
        print("  已锁定的数值参数  " + (", ".join(locked_paths(state["accuracy_policy"])) or "无"))
    result = state.get("accuracy")
    if result is None:
        print("  未完成精度检查；不能据此宣称精度达标。")
        return
    print(f"  状态     : {result.status} — {result.reason}")
    if result.relative_indicator is not None:
        print(f"  相对指标 : {result.relative_indicator:.6%}，目标 ≤ {result.target:.4%}")
    print(f"  改进次数 : {state.get('accuracy_attempts', 0)}")
    if state.get("accuracy_warning"):
        print(f"  风险提示 : {state['accuracy_warning']}")
    if result.temporal_status == "not_assessed":
        print(f"  瞬态覆盖 : {result.sample_count} 个求解步；最差指标时刻 {result.worst_time} s；时间误差未评估")
    for i, item in enumerate(state.get("accuracy_history", []), 1):
        fem = item["dsl"]["numerics"]["fem"]["order"]
        print(f"    第 {i} 次: p={fem}, dofs={item['ndofs']}, "
              f"ZZ={item['accuracy']['relative_indicator']}")
    if state.get("accuracy_stop_reason"):
        print(f"  停止原因 : {state['accuracy_stop_reason']}")
    for pair in state.get("temporal_history", []):
        print(f"  时间步复算  {pair['status']}，全场节点最大温差 {pair.get('field_delta_k')} K，"
              f"峰值差 {pair.get('peak_delta_k')} K，目标 {pair['target_k']} K")
    print("  ZZ 衡量空间离散；半步复算衡量时间步敏感性。")


def _console_confirm(changes: list, rationale: str) -> bool:
    """CONFIRM 节点: 把 Agent 提的修改给用户过目再决定是否采纳。"""
    print("\n  ── Agent 建议修改 ──")
    for path, value in changes:
        print(f"    {path} = {value}")
    print(f"  理由: {rationale}")
    return read_line("  采纳? [Y/n] ").strip().lower() in ("", "y", "yes")


def _confirm_unlocked_numerics(changes: list, rationale: str) -> bool:
    numerical = all(path in {"domain.mesh.resolution", "domain.mesh.refine", "numerics.fem.order",
                             "numerics.time.dt", "numerics.solver"} or path.startswith("numerics.solver.")
                    for path, _ in changes)
    return (_auto_confirm if numerical else _console_confirm)(changes, rationale)


def _auto_confirm(changes: list, rationale: str) -> bool:
    """--yes: 自动采纳并打印, 便于脚本复现。"""
    print("\n  ── 自动采纳 Agent 修改 ──")
    for path, value in changes:
        print(f"    {path} = {value}")
    print(f"  理由: {rationale}")
    return True


def _make_viewer(dsl, workdir: Path, *, title: str) -> None:
    """DISPLAY: 把最后一次成功仿真的 ParaView 输出渲染成一个独立 HTML 网页。"""
    result_dir = workdir / dsl.output.name  # 仿真把 ParaView 集合写到 <workdir>/<output.name>/
    html = workdir / "result.html"
    try:
        from display.paraview_to_html import generate_html

        generate_html(result_dir, html, title=title or dsl.output.name, workers = None)
        print(f"  可视化   → {html.relative_to(ROOT)}  (用浏览器打开)")
    except Exception as e:  # noqa: BLE001 — 仿真已成功, 出图失败不该让 demo 崩
        print(f"  可视化   → 生成失败: {e}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def _load_demo_dsl() -> HeatDSL:
    d = json.loads((ROOT / "examples" / "steady_heat_2d.json").read_text())
    d["numerics"].setdefault("solver", {})["max_iter"] = 2  # 故意不收敛, 演示自愈
    return HeatDSL.from_dict(d)


async def main() -> None:
    started = time.monotonic()
    args = _parse_args()
    _load_env()
    _setup_logging(args.quiet)
    mode, value = ("intent", args.prompt) if args.prompt is not None else _resolve_input(args.input)

    # --sanity-only: 轻量路径, 只验证 L1/结构检查, 不碰 LLM / MFEM。
    if args.sanity_only:
        if mode != "dsl":
            print("--sanity-only 仅支持 DSL JSON 输入(自然语言需要 LLM 解析)。", file=sys.stderr)
            raise SystemExit(2)
        dsl = HeatDSL.from_dict(json.loads(Path(value).read_text()))
        print(f"输入 DSL : {value}")
        _print_sanity(sanity_check(dsl))
        return

    llm_model = _detect_llm()
    mfem_path = _detect_mfem()
    _print_header(mode, value, args, llm_model, mfem_path)

    if args.yes:
        confirm = _auto_confirm
    elif args.confirm_numerics:
        confirm = _console_confirm
    else:
        confirm = _confirm_unlocked_numerics
    workdir = ROOT / "workspace" / "flow_out"
    base = ROOT / "logs" / f"flow_{time.strftime('%Y%m%d_%H%M%S')}"
    with RunLogger(path=base) as runlog:
        llm = LLMClient(logger=runlog)
        common = dict(
            ask_confirm=confirm, max_attempts=args.max_attempts, name="flow",
            llm_diagnose=not args.no_llm_diagnose, enable_sanity=not args.no_sanity,
            repair_policy=args.repair_policy, dump_solution=args.dump_solution,
            accuracy_policy=args.accuracy_policy,
        )
        if mode == "intent":
            state = await run_from_intent(str(value), llm, workdir,
                                          include_state_snapshot=not args.no_state_snapshot, **common)
        else:
            if mode == "dsl":
                raw = json.loads(Path(value).read_text())
                dsl = HeatDSL.from_dict(raw)
                common["accuracy_policy"] = constrain_input_dsl(args.accuracy_policy, raw)
            else:
                dsl = _load_demo_dsl()
            state = await run_repair_loop(dsl, llm, workdir, **common)

    # ---- 结果 ----
    _print_sanity(state.get("sanity"))
    _print_trace(state["trace"])
    _print_accuracy(state)

    status = state["status"]
    print(f"\n{_RULE}")
    if status == "done":
        print("最终状态 : DONE ✅")
        out = workdir / "healed.json"
        out.write_text(json.dumps(state["dsl"].normalized(), indent=2, ensure_ascii=False))
        print(f"  最终 DSL → {out.relative_to(ROOT)}")
        print(f"  产物     → {workdir.relative_to(ROOT)}/  (cpp / msh)")
        _make_viewer(state["dsl"], workdir, title=str(value) if mode == "intent" else "")
    else:
        print(f"最终状态 : HALT ⛔ ({state.get('halt_reason')})")
    if (workdir / "accuracy_report.json").is_file():
        print(f"  精度记录 → {workdir / 'accuracy_report.json'}")
    usage = runlog.usage_summary()
    print(f"  总耗时   : {time.monotonic() - started:.2f} 秒")
    print(f"  总 token : {usage.get('total_tokens')} (完整={usage.get('usage_complete')})")
    print(f"  LLM 日志 → {runlog.log_path.relative_to(ROOT)}")


if __name__ == "__main__":
    asyncio.run(main())
