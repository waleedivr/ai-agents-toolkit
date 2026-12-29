"""ReAct: reason, act, observe, repeat.

The classic loop from *ReAct: Synergizing Reasoning and Acting in Language
Models* (Yao et al., 2022), reduced to the part that matters in practice: a
strict output contract, a hard step budget, and tool errors handed back to
the model as observations instead of crashing the run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .llm import LLM, LLMError, LLMResponse, extract_json
from .memory import Trace
from .tools import ToolRegistry

SYSTEM_PROMPT = """You are a ReAct agent. You solve one task at a time by \
alternating between reasoning and calling tools.

Available tools:
{tools}

Reply with exactly one of these two formats and nothing else:

Thought: <one or two sentences of reasoning>
Action: <tool name>
Action Input: <a JSON object with the tool arguments>

or, once you can answer:

Thought: <why you are done>
Final Answer: <the answer for the user>

Rules:
- Use one tool per turn. Never invent tool names or arguments.
- Action Input must be valid JSON, e.g. {{"expression": "17 * 3"}}.
- If a tool returns an error, read it and correct your next call.
- Stop with Final Answer as soon as the task is answered. Do not repeat a call
  that already succeeded.
"""

_ACTION = re.compile(r"Action\s*:\s*(.+)", re.IGNORECASE)
_ACTION_INPUT = re.compile(r"Action\s*Input\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)
_FINAL = re.compile(r"Final\s*Answer\s*:\s*(.+)", re.IGNORECASE | re.DOTALL)
_THOUGHT = re.compile(r"Thought\s*:\s*([^\n]+)", re.IGNORECASE)


@dataclass
class AgentRun:
    """Result of one agent invocation."""

    answer: str = ""
    success: bool = False
    stopped_reason: str = "final_answer"
    steps: int = 0
    trace: Trace = field(default_factory=Trace)
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)

    def __str__(self) -> str:
        return self.answer


class ReActAgent:
    """A single-agent ReAct loop."""

    def __init__(
        self,
        llm: LLM,
        tools: ToolRegistry,
        max_steps: int = 6,
        system_prompt: str = SYSTEM_PROMPT,
        name: str = "react",
    ):
        self.llm = llm
        self.tools = tools
        self.max_steps = max_steps
        self.system_prompt = system_prompt
        self.name = name

    def _prompt(self, question: str) -> List[Dict[str, str]]:
        return [
            {"role": "system", "content": self.system_prompt.format(tools=self.tools.catalog())},
            {"role": "user", "content": f"Task: {question}"},
        ]

    def run(self, question: str) -> AgentRun:
        trace = Trace(goal=question, agent=self.name)
        run = AgentRun(trace=trace)
        messages = self._prompt(question)

        for step in range(1, self.max_steps + 1):
            run.steps = step
            try:
                reply: LLMResponse = self.llm.complete(messages)
            except LLMError as exc:
                trace.add("error", str(exc))
                run.stopped_reason = "llm_error"
                return run

            text = reply.text.strip()
            trace.add("model", text)

            thought = _match(_THOUGHT, text)
            if thought:
                trace.add("thought", thought)

            final = _match(_FINAL, text)
            if final:
                run.answer = final
                run.success = True
                run.stopped_reason = "final_answer"
                trace.add("final", final)
                return run

            action = _match(_ACTION, text)
            raw_input = _match(_ACTION_INPUT, text)
            if not action:
                # Some models answer in JSON instead of the text protocol.
                payload = extract_json(text)
                if payload and payload.get("final"):
                    run.answer = str(payload["final"])
                    run.success = True
                    run.stopped_reason = "final_answer"
                    trace.add("final", run.answer)
                    return run
                if payload and payload.get("tool"):
                    action, raw_input = str(payload["tool"]), payload.get("args") or payload.get("arguments") or {}

            if not action:
                trace.add("error", "model reply contained neither Action nor Final Answer")
                run.stopped_reason = "unparseable_reply"
                return run

            arguments: Any = raw_input if raw_input else {}
            result = self.tools.run(action, arguments)
            run.tool_calls.append(result.to_dict())
            trace.add(
                "tool",
                f"{action}({raw_input or '{}'}) -> {result.observation()}",
                ok=result.ok,
                duration_ms=round(result.duration_ms, 2),
            )
            messages.append({"role": "assistant", "content": text})
            messages.append({"role": "user", "content": f"Observation: {result.observation()}"})

        run.stopped_reason = "step_budget_exhausted"
        trace.add("error", f"stopped after {self.max_steps} steps without a final answer")
        return run


def _match(pattern: re.Pattern, text: str) -> str:
    found = pattern.search(text)
    return found.group(1).strip() if found else ""
