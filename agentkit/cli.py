"""Command line entry point for the toolkit.

    python -m agentkit                 # run every pattern with a scripted model
    python -m agentkit react           # run one pattern
    python -m agentkit --llm openai    # run against a real model
    python -m agentkit planner --trace /tmp/plan.json

The scripted demos need no API key and no network: they replay a fixed model
transcript so you can watch each pattern work end to end. Point
``--llm openai`` (with ``OPENAI_API_KEY`` set) at a real model to run the same
agents on real reasoning.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any, Callable, Dict, List, Optional, Tuple

from . import __version__
from .demo_tools import demo_tools
from .llm import ChatCompletionsLLM, LLM, ScriptedLLM
from .multi_agent import Orchestrator, Worker
from .planner_executor import PlannerExecutor
from .react import ReActAgent
from .tool_use import ToolCallingAgent
from .tools import ToolRegistry


def _registry(names: Optional[List[str]] = None) -> ToolRegistry:
    registry = ToolRegistry(demo_tools())
    return registry.subset(names) if names else registry


# --------------------------------------------------------------------------- #
# Scripted transcripts: what a well-behaved model would answer at each turn.
# --------------------------------------------------------------------------- #

REACT_SCRIPT = [
    'Thought: I need the order total before converting anything.\n'
    'Action: lookup_order\n'
    'Action Input: {"order_id": "A-1042"}',
    'Thought: The order is 8450 EGP. Convert it to USD.\n'
    'Action: convert_currency\n'
    'Action Input: {"amount": 8450, "source": "EGP", "target": "USD"}',
    'Thought: I have the converted total.\n'
    'Final Answer: Order A-1042 shipped with Aramex and is due 2026-01-04. '
    'Total 8,450 EGP, about 169 USD.',
]

TOOL_USE_SCRIPT = [
    json.dumps(
        {
            "thought": "Count the words in the text first.",
            "tool": "text_stats",
            "args": {
                "text": "We shipped the new billing module. Support tickets dropped by a third. "
                "Next sprint covers reporting."
            },
        }
    ),
    json.dumps(
        {
            "thought": "Now compute 15% of the order total 8450.",
            "tool": "calculator",
            "args": {"expression": "8450 * 0.15"},
        }
    ),
    json.dumps(
        {
            "thought": "Both answers are in.",
            "final": "The text is 16 words in 3 sentences. 15% of 8,450 EGP is 1,267.5 EGP.",
        }
    ),
]

PLAN_SCRIPT = [
    json.dumps(
        {
            "steps": [
                {"goal": "Look up order A-1043", "tool": "lookup_order", "args": {"order_id": "A-1043"}},
                {
                    "goal": "Convert the order total from EGP to USD",
                    "tool": "convert_currency",
                    "args": {"amount": 2390, "source": "EGP", "target": "USD"},
                },
                {"goal": "Decide whether this order needs action", "tool": None, "args": {}},
            ]
        }
    ),
    json.dumps(
        {
            "answer": "The order is awaiting payment, so the customer still has to be chased "
            "before it can ship."
        }
    ),
    "Order A-1043 is awaiting payment: 2,390 EGP, about 48 USD. "
    "Chase the customer for payment before shipping; no carrier is assigned yet.",
]

ROUTER_SCRIPT = [
    json.dumps({"worker": "billing", "task": "Find order A-1044 and convert its total from EGP to USD."}),
    json.dumps({"worker": "writer", "task": "Summarise this release note in one sentence."}),
]

BILLING_SCRIPT = [
    json.dumps({"thought": "Look up the order.", "tool": "lookup_order", "args": {"order_id": "A-1044"}}),
    json.dumps(
        {
            "thought": "Convert 11900 EGP to USD.",
            "tool": "convert_currency",
            "args": {"amount": 11900, "source": "EGP", "target": "USD"},
        }
    ),
    json.dumps(
        {
            "thought": "Done.",
            "final": "A-1044 was delivered by Bosta on 2025-12-27; 11,900 EGP is about 238 USD.",
        }
    ),
]

WRITER_SCRIPT = [
    json.dumps(
        {
            "thought": "Measure the note, then restate it.",
            "tool": "text_stats",
            "args": {"text": "Billing now exports to CSV. Reporting moves to the new warehouse next week."},
        }
    ),
    json.dumps(
        {
            "thought": "I have what I need.",
            "final": "Billing exports to CSV now, and reporting moves to the new warehouse next week.",
        }
    ),
]

MERGE_SCRIPT = [
    "A-1044 was delivered by Bosta on 2025-12-27 for 11,900 EGP (about 238 USD). "
    "On the product side, billing exports to CSV and reporting moves to the new warehouse next week.",
]


def _llm(mode: str, script: Optional[List[str]] = None) -> LLM:
    if mode == "openai":
        return ChatCompletionsLLM()
    if not script:
        raise ValueError("scripted mode needs a script")
    return ScriptedLLM(script)


# --------------------------------------------------------------------------- #
# Demos
# --------------------------------------------------------------------------- #


def run_react(mode: str = "scripted", task: Optional[str] = None) -> Tuple[str, Any]:
    agent = ReActAgent(_llm(mode, REACT_SCRIPT), _registry(), max_steps=6)
    run = agent.run(task or "What is the status and USD value of order A-1042?")
    return run.answer, run.trace


def run_tool_use(mode: str = "scripted", task: Optional[str] = None) -> Tuple[str, Any]:
    agent = ToolCallingAgent(_llm(mode, TOOL_USE_SCRIPT), _registry(), max_steps=6)
    run = agent.run(
        task or "How many words are in our release note, and what is 15% of order A-1042's total?"
    )
    return run.answer, run.trace


def run_planner(mode: str = "scripted", task: Optional[str] = None) -> Tuple[str, Any]:
    llm = _llm(mode, PLAN_SCRIPT)
    engine = PlannerExecutor(planner=llm, executor=llm, tools=_registry())
    run = engine.run(task or "What is happening with order A-1043 and what should I do about it?")
    return run.answer, run.trace


def run_multi(mode: str = "scripted", task: Optional[str] = None) -> Tuple[str, Any]:
    billing = Worker(
        name="billing",
        role="order status, totals and currency conversion",
        llm=_llm(mode, BILLING_SCRIPT),
        tools=_registry(["lookup_order", "convert_currency"]),
    )
    writer = Worker(
        name="writer",
        role="summaries, tone and text statistics",
        llm=_llm(mode, WRITER_SCRIPT),
        tools=_registry(["text_stats"]),
    )
    router = _llm(mode, ROUTER_SCRIPT)
    merge = _llm(mode, MERGE_SCRIPT)
    orchestrator = Orchestrator([billing, writer], router=router)
    run = orchestrator.run_parallel(
        [
            task or "Where is order A-1044 and what is it worth in USD?",
            "Summarise the release note in one sentence.",
        ],
        merge=merge,
    )
    return run.answer, run.trace


DEMOS: Dict[str, Callable[..., Tuple[str, Any]]] = {
    "react": run_react,
    "tool-use": run_tool_use,
    "planner": run_planner,
    "multi": run_multi,
}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agentkit",
        description="Run the agent patterns in this toolkit.",
    )
    parser.add_argument(
        "pattern",
        nargs="?",
        default="all",
        choices=["all", *DEMOS],
        help="which pattern to run (default: all)",
    )
    parser.add_argument(
        "--llm",
        default="scripted",
        choices=["scripted", "openai"],
        help="model backend: 'scripted' replays a fixed transcript offline, "
        "'openai' calls an OpenAI-compatible endpoint",
    )
    parser.add_argument("--task", default=None, help="override the demo task text")
    parser.add_argument("--trace", default=None, help="write the JSON trace to this path")
    parser.add_argument("--version", action="version", version=f"agentkit {__version__}")
    args = parser.parse_args(argv)

    selected = list(DEMOS) if args.pattern == "all" else [args.pattern]
    exit_code = 0

    for name in selected:
        print(f"\n=== {name} ===")
        try:
            answer, trace = DEMOS[name](mode=args.llm, task=args.task)
        except Exception as exc:  # noqa: BLE001 - the CLI reports, it does not crash
            print(f"demo failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        print(trace.render())
        print(f"\nanswer: {answer}")
        if args.trace:
            path = args.trace if len(selected) == 1 else f"{args.trace}.{name}.json"
            trace.save(path)
            print(f"trace written to {path}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
