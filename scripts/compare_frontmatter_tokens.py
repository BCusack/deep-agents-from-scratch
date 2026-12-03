# ruff: noqa: T201  (CLI script: prints progress and results)
"""Compare end-to-end token usage: plain file tools vs YAML-frontmatter file tools.

Runs the notebook-4 deep research agent on the same question under two variants:

- baseline:    original ls/read_file/write_file tools and descriptions; search
               results saved without frontmatter.
- frontmatter: ls() shows frontmatter digests, read_file(header_only=True),
               search results saved with YAML frontmatter.

Every run is traced to LangSmith with metadata {experiment, variant, rep}; token
counts are then pulled back from LangSmith and split into main agent / research
subagents / web-page summarizer by the tools bound to each model call.

Each run calls the Anthropic and Tavily APIs (roughly $0.45 per run on the
default question as of Dec 2026).

Usage:
    uv run python scripts/compare_frontmatter_tokens.py --reps 3
    uv run python scripts/compare_frontmatter_tokens.py --analyze <experiment-id>
"""

import argparse
import asyncio
import statistics
import sys
import time
import uuid
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

from langchain.agents import create_agent  # noqa: E402
from langchain.chat_models import init_chat_model  # noqa: E402
from langchain_core.tools import InjectedToolCallId, tool  # noqa: E402
from langchain_core.tracers.langchain import wait_for_all_tracers  # noqa: E402
from langgraph.prebuilt import InjectedState  # noqa: E402
from langsmith import Client  # noqa: E402

from deep_agents_from_scratch import file_tools, research_tools  # noqa: E402
from deep_agents_from_scratch.prompts import (  # noqa: E402
    FILE_USAGE_INSTRUCTIONS,
    RESEARCHER_INSTRUCTIONS,
    SUBAGENT_USAGE_INSTRUCTIONS,
    TODO_USAGE_INSTRUCTIONS,
)
from deep_agents_from_scratch.state import DeepAgentState  # noqa: E402
from deep_agents_from_scratch.task_tool import _create_task_tool  # noqa: E402
from deep_agents_from_scratch.todo_tools import read_todos, write_todos  # noqa: E402

PROJECT = "deep-agents-from-scratch"
MODEL = "anthropic:claude-sonnet-4-6"
DEFAULT_QUESTION = "Give me an overview of Model Context Protocol (MCP)."
VARIANTS = ("baseline", "frontmatter")

# --- Baseline tools: the pre-frontmatter descriptions and behaviour -----------

BASELINE_LS_DESCRIPTION = """List all files in the virtual filesystem stored in agent state.

Shows what files currently exist in agent memory. Use this to orient yourself before other file operations and maintain awareness of your file organization.

No parameters required - simply call ls() to see all available files."""

BASELINE_READ_FILE_DESCRIPTION = """Read content from a file in the virtual filesystem with optional pagination.

This tool returns file content with line numbers (like `cat -n`) and supports reading large files in chunks to avoid context overflow.

Parameters:
- file_path (required): Path to the file you want to read
- offset (optional, default=0): Line number to start reading from
- limit (optional, default=2000): Maximum number of lines to read

Essential before making any edits to understand existing content. Always read a file before editing it."""

BASELINE_WRITE_FILE_DESCRIPTION = """Create a new file or completely overwrite an existing file in the virtual filesystem.

This tool creates new files or replaces entire file contents. Use for initial file creation or complete rewrites. Files are stored persistently in agent state.

Parameters:
- file_path (required): Path where the file should be created/overwritten
- content (required): The complete content to write to the file

Important: This replaces the entire file content."""


@tool("ls", description=BASELINE_LS_DESCRIPTION)
def baseline_ls(state: Annotated[DeepAgentState, InjectedState]) -> list[str]:
    """List file names only."""
    return list(state.get("files", {}).keys())


@tool("read_file", description=BASELINE_READ_FILE_DESCRIPTION)
def baseline_read_file(
    file_path: str,
    state: Annotated[DeepAgentState, InjectedState],
    offset: int = 0,
    limit: int = 2000,
) -> str:
    """Read a file without header_only support."""
    return file_tools.read_file.func(file_path, state, offset=offset, limit=limit)


@tool("write_file", description=BASELINE_WRITE_FILE_DESCRIPTION)
def baseline_write_file(
    file_path: str,
    content: str,
    state: Annotated[DeepAgentState, InjectedState],
    tool_call_id: Annotated[str, InjectedToolCallId],
):
    """Write a file (same behaviour, original description)."""
    return file_tools.write_file.func(file_path, content, state, tool_call_id)


# --- Agent construction (mirrors notebooks/4_full_agent.ipynb) ----------------


def build_agent(variant: str):
    """Build the notebook-4 agent for one variant."""
    research_tools.WRITE_FRONTMATTER = variant == "frontmatter"
    if variant == "frontmatter":
        fs_tools = [file_tools.ls, file_tools.read_file, file_tools.write_file]
    else:
        fs_tools = [baseline_ls, baseline_read_file, baseline_write_file]

    model = init_chat_model(model=MODEL, temperature=0.0)
    sub_agent_tools = [research_tools.tavily_search, research_tools.think_tool]
    built_in_tools = [*fs_tools, write_todos, read_todos, research_tools.think_tool]
    research_sub_agent = {
        "name": "research-agent",
        "description": "Delegate research to the sub-agent researcher. Only give this researcher one topic at a time.",
        "prompt": RESEARCHER_INSTRUCTIONS.format(date=research_tools.get_today_str()),
        "tools": ["tavily_search", "think_tool"],
    }
    task_tool = _create_task_tool(sub_agent_tools, [research_sub_agent], model, DeepAgentState)
    subagent_instructions = SUBAGENT_USAGE_INSTRUCTIONS.format(
        max_concurrent_research_units=3,
        max_researcher_iterations=3,
        date=datetime.now().strftime("%a %b %-d, %Y"),
    )
    sep = "\n\n" + "=" * 80 + "\n\n"
    instructions = (
        "# TODO MANAGEMENT\n" + TODO_USAGE_INSTRUCTIONS + sep
        + "# FILE SYSTEM USAGE\n" + FILE_USAGE_INSTRUCTIONS + sep
        + "# SUB-AGENT DELEGATION\n" + subagent_instructions
    )
    return create_agent(
        model,
        sub_agent_tools + built_in_tools + [task_tool],
        system_prompt=instructions,
        state_schema=DeepAgentState,
    )


def run_experiment(experiment: str, reps: int, question: str) -> None:
    """Run each variant `reps` times, alternating order to spread out drift."""
    for rep in range(reps):
        order = VARIANTS if rep % 2 == 0 else VARIANTS[::-1]
        for variant in order:
            print(f"[rep {rep + 1}/{reps}] {variant} ...", flush=True)
            agent = build_agent(variant)
            start = time.time()
            agent.invoke(
                {"messages": [{"role": "user", "content": question}]},
                config={
                    "run_name": f"frontmatter-compare/{variant}",
                    "tags": ["frontmatter-compare", variant],
                    "metadata": {"experiment": experiment, "variant": variant, "rep": rep},
                    "recursion_limit": 100,
                },
            )
            print(f"    done in {time.time() - start:.0f}s", flush=True)
    wait_for_all_tracers()


# --- Analysis from LangSmith ---------------------------------------------------


def _bucket(run) -> str:
    """Classify a model call by the tools bound to it."""
    params = (run.extra or {}).get("invocation_params", {})
    names = {t.get("name") or t.get("function", {}).get("name") for t in params.get("tools") or []}
    if "Summary" in names:
        return "summarizer"
    if "task" in names:
        return "main"
    return "subagent"


def _experiment_start(experiment: str) -> datetime:
    """Earliest start time to search from, taken from the experiment ID.

    runs.query() only searches the last 24 hours unless min_start_time is set, so
    re-analyzing an older experiment needs an explicit lower bound. Experiment IDs
    look like fm-YYYYMMDD-HHMM-xxxxxx (local time); fall back to 30 days ago.
    """
    try:
        local = datetime.strptime(experiment[3:16], "%Y%m%d-%H%M").astimezone()
        return local.astimezone(UTC) - timedelta(hours=1)
    except ValueError:
        return datetime.now(UTC) - timedelta(days=30)


async def _trace_stats(client: Client, project_id: str, trace_id, since: datetime) -> dict:
    stats = defaultdict(int)
    async for run in client.runs.query(
        project_ids=[project_id],
        trace_id=str(trace_id),
        min_start_time=since,
        selects=["NAME", "RUN_TYPE", "EXTRA", "INPUTS", "PROMPT_TOKENS", "COMPLETION_TOKENS", "TOTAL_COST"],
        page_size=1000,
    ):
        run_type = (run.run_type or "").lower()
        if run_type == "llm":
            b = _bucket(run)
            stats[f"{b}_in"] += run.prompt_tokens or 0
            stats[f"{b}_out"] += run.completion_tokens or 0
            stats[f"{b}_calls"] += 1
            stats["cost_millicents"] += round(float(run.total_cost or 0) * 100_000)
        elif run_type == "tool":
            stats[f"tool_{run.name}"] += 1
            if run.name == "read_file" and (run.inputs or {}).get("header_only"):
                stats["tool_read_file_header_only"] += 1
    stats["total_tokens"] = sum(v for k, v in stats.items() if k.endswith(("_in", "_out")))
    return stats


async def _query_roots(client: Client, project_id: str, flt: str, since: datetime) -> list:
    return [
        run
        async for run in client.runs.query(
            project_ids=[project_id],
            is_root=True,
            filter=flt,
            min_start_time=since,
            selects=["ID", "TRACE_ID", "STATUS", "END_TIME", "METADATA"],
        )
    ]


async def analyze(experiment: str, expected_runs: int | None = None) -> None:
    """Pull the experiment's traces from LangSmith and print a comparison."""
    client = Client()
    project_id = str((await client.aread_project(project_name=PROJECT)).id)
    since = _experiment_start(experiment)
    flt = f'and(eq(metadata_key, "experiment"), eq(metadata_value, "{experiment}"))'
    for _ in range(12):  # LangSmith ingestion is asynchronous
        roots = await _query_roots(client, project_id, flt, since)
        done = [r for r in roots if r.end_time is not None]
        if expected_runs is None or len(done) >= expected_runs:
            break
        await asyncio.sleep(10)
    if not roots:
        sys.exit(f"No runs found in LangSmith for experiment {experiment}")

    per_variant: dict[str, list[dict]] = defaultdict(list)
    for root in roots:
        variant = (root.metadata or {}).get("variant", "?")
        stats = await _trace_stats(client, project_id, root.trace_id, since)
        stats["status_error"] = int((root.status or "").lower() != "success")
        per_variant[variant].append(stats)

    rows = [
        ("total tokens", "total_tokens"),
        ("main agent in", "main_in"),
        ("main agent out", "main_out"),
        ("main agent calls", "main_calls"),
        ("subagent in", "subagent_in"),
        ("subagent out", "subagent_out"),
        ("summarizer in", "summarizer_in"),
        ("summarizer out", "summarizer_out"),
        ("ls calls", "tool_ls"),
        ("read_file calls", "tool_read_file"),
        ("  header_only", "tool_read_file_header_only"),
        ("tavily_search calls", "tool_tavily_search"),
        ("task calls", "tool_task"),
        ("errored runs", "status_error"),
    ]

    def fmt(values: list[int]) -> str:
        mean = statistics.mean(values)
        spread = f"±{statistics.stdev(values):.0f}" if len(values) > 1 else ""
        return f"{mean:,.0f}{spread}"

    variants = [v for v in VARIANTS if v in per_variant]
    print(f"\nExperiment {experiment}  (runs: "
          + ", ".join(f"{v}={len(per_variant[v])}" for v in variants) + ")")
    print(f"{'metric':22}" + "".join(f"{v:>18}" for v in variants))
    for label, key in rows:
        print(f"{label:22}" + "".join(
            f"{fmt([s.get(key, 0) for s in per_variant[v]]):>18}" for v in variants))
    cost = {v: statistics.mean(s["cost_millicents"] for s in per_variant[v]) / 100_000 for v in variants}
    print(f"{'cost per run ($)':22}" + "".join(f"{cost[v]:>18.3f}" for v in variants))
    print("\nValues are mean±stdev per run. LangSmith filter for the traces:\n  " + flt)


def main() -> None:
    """Parse arguments, then run and analyze, or analyze only."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--reps", type=int, default=3, help="runs per variant (default 3)")
    parser.add_argument("--question", default=DEFAULT_QUESTION)
    parser.add_argument("--analyze", metavar="EXPERIMENT_ID", help="only analyze an earlier experiment")
    args = parser.parse_args()

    if args.analyze:
        asyncio.run(analyze(args.analyze))
        return
    experiment = f"fm-{datetime.now():%Y%m%d-%H%M}-{uuid.uuid4().hex[:6]}"
    print(f"Experiment {experiment}: {args.reps} rep(s) x {len(VARIANTS)} variants")
    run_experiment(experiment, args.reps, args.question)
    asyncio.run(analyze(experiment, expected_runs=args.reps * len(VARIANTS)))


if __name__ == "__main__":
    main()
