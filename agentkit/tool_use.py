"""Tool use with a JSON contract.

Instead of parsing prose, this pattern asks the model for one JSON object per
turn. That is the same idea as native function calling, but it works with any
model, including small local ones that have no function-calling API - which
is what you need when the agent has to run on-premise.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List

from .llm import LLM, LLMError, extract_json
from .memory import Trace
from .tools import ToolRegistry

SYSTEM_PROMPT = """You are a tool-using agent. You answer one task at a time.

Tools:
{tools}

Reply with exactly one JSON object per turn, nothing else.

To call a tool:
{{"thought": "<why this call>", "tool": "<tool name>", "args": {{...}}}}

To finish:
{{"thought": "<why you are done>", "final": "<the answer>"}}

Rules:
- One tool call per turn, valid JSON, no markdown fences.
- Use only the tools listed above and only their documented arguments.
- A tool result that starts with ERROR is your problem to fix: adjust and retry.
- Prefer the fewest calls that answer the task.
"""


@dataclass
class ToolUseRun:
    answer: str = ""
    success: bool = False
    stopped_reason: str = "final"
    steps: int = 0
    trace: Trace = None  # type: ignore[assignment]
    tool_calls: List[Dict[str, Any]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.trace is None:
            self.trace = Trace()
        if self.tool_calls is None:
            self.tool_calls = []

    def __str__(self) -> str:
        return self.answer


class ToolCallingAgent:
    """Single agent that speaks the JSON tool protocol."""

    def __init__(
        self,
        llm: LLM,
        tools: ToolRegistry,
        max_steps: int = 6,
        system_prompt: str = SYSTEM_PROMPT,
        name: str = "tool-use",
    ):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.name = name

    def run(self, question: str) -> ToolUseRun:
        trace = Trace(goal=question, agent=self.name)
        run = ToolUseRun(trace=trace)
        history: List[Dict[str, str]] = [
            {"role": "system", "content": self.system_prompt.format(tools=self.tools.catalog())},
            {"role": "user", "content": f"Task: {question}"},
        ]

        for step in range(1, self.max_steps + 1):
            run.steps = step
            try:
                reply = self.llm.complete(history)
            except LLMError as exc:
                trace.add("error", str(exc))
                run.stopped_reason = "llm_error"
                return run

            payload = extract_json(reply.text)
            trace.add("model", reply.text.strip())
            if payload is None:
                trace.add("error", "reply was not a JSON object")
                run.stopped_reason = "unparseable_reply"
                return run

            thought = str(payload.get("thought") or "").strip()
            if thought:
                trace.add("thought", thought)

            if "final" in payload:
                run.answer = str(payload["final"])
                run.success = True
                trace.add("final", run.answer)
                return run

            name = payload.get("tool") or payload.get("name")
            if not name:
                trace.add("error", "JSON object had neither 'tool' nor 'final'")
                run.stopped_reason = "unparseable_reply"
                return run

            arguments = payload.get("args", payload.get("arguments", {}))
            result = self.tools.run(str(name), arguments)
            run.tool_calls.append(result.to_dict())
            trace.add(
                "tool",
                f"{name}({json.dumps(arguments, ensure_ascii=False)}) -> {result.observation()}",
                ok=result.ok,
                duration_ms=round(result.duration_ms, 2),
            )
            history.append({"role": "assistant", "content": reply.text.strip()})
            history.append(
                {
                    "role": "user",
                    "content": "Tool result for "
                    + str(name)
                    + ": "
                    + result.observation()
                    + ("\nFix the error and continue." if not result.ok else ""),
                }
            )

        run.stopped_reason = "step_budget_exhausted"
        trace.add("error", f"stopped after {self.max_steps} steps without a final answer")
        return run
