"""Planner + executor: plan once, execute step by step, replan on failure.

Useful when a task has clear sub-goals and you want the plan visible and
auditable before any tool runs. The planner returns structured JSON, the
executor runs each step against the tool registry, and a failure triggers at
most one replan with the failure in context.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .llm import LLM, LLMError, extract_json
from .memory import Trace
from .tools import ToolRegistry

PLANNER_PROMPT = """You are a planner. Break the task into the smallest number \
of concrete steps that a single executor can carry out in order.

Tools available to the executor:
{tools}

Reply with one JSON object:
{{"steps": [{{"goal": "<what this step achieves>", "tool": "<tool name or null>", "args": {{...}}}}]}}

Rules:
- 1 to 5 steps. Each step must be independently executable.
- When a step is a pure tool call, name the tool and give its exact arguments.
- When a step needs reasoning rather than a tool, set "tool" to null.
- Never invent tools. Use only the tools listed above.
"""

EXECUTOR_PROMPT = """You are the executor of one plan step. You get the step, \
the results of earlier steps, and the tools you may call.

Tools:
{tools}

Reply with one JSON object:
{{"tool": "<tool name>", "args": {{...}}}}
or, when the step needs no tool:
{{"answer": "<the result of this step>"}}
"""

SYNTHESIS_PROMPT = """You are the executor finishing a plan. Summarise the \
results of all steps into one clear answer for the user. Answer in the user's \
language. Do not mention tools or plans; just answer."""


@dataclass
class PlanStep:
    goal: str
    tool: Optional[str] = None
    args: Dict[str, Any] = field(default_factory=dict)
    status: str = "pending"
    result: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {"goal": self.goal, "tool": self.tool, "args": self.args, "status": self.status, "result": self.result}


@dataclass
class PlanRun:
    answer: str = ""
    success: bool = False
    stopped_reason: str = "completed"
    plan: List[PlanStep] = field(default_factory=list)
    replans: int = 0
    trace: Trace = field(default_factory=Trace)

    def __str__(self) -> str:
        return self.answer


class PlannerExecutor:
    """Two-model pattern: one plans, the same or another executes."""

    def __init__(
        self,
        planner: LLM,
        tools: ToolRegistry,
        executor: Optional[LLM] = None,
        max_replans: int = 1,
        name: str = "planner-executor",
    ):
        self.planner = planner
        self.executor = executor or planner
        self.tools = tools
        self.max_replans = max_replans
        self.name = name

    def plan(self, task: str, context: str = "") -> List[PlanStep]:
        prompt = [
            {"role": "system", "content": PLANNER_PROMPT.format(tools=self.tools.catalog())},
            {"role": "user", "content": f"Task: {task}" + (f"\nContext: {context}" if context else "")},
        ]
        reply = self.planner.complete(prompt)
        payload = extract_json(reply.text) or {}
        steps: List[PlanStep] = []
        for raw in payload.get("steps", [])[:5]:
            if not isinstance(raw, dict):
                continue
            steps.append(
                PlanStep(
                    goal=str(raw.get("goal") or "").strip(),
                    tool=raw.get("tool") or None,
                    args=raw.get("args") or {},
                )
            )
        return [step for step in steps if step.goal]

    def _execute_step(self, step: PlanStep, completed: List[PlanStep]) -> str:
        if step.tool:
            result = self.tools.run(step.tool, step.args)
            if result.ok:
                step.status = "done"
                return result.observation()
            step.status = "failed"
            return result.observation()

        history = "\n".join(f"- {item.goal}: {item.result}" for item in completed if item.status == "done")
        prompt = [
            {"role": "system", "content": EXECUTOR_PROMPT.format(tools=self.tools.catalog())},
            {
                "role": "user",
                "content": f"Step: {step.goal}\nEarlier results:\n{history or '(none)'}",
            },
        ]
        reply = self.executor.complete(prompt)
        payload = extract_json(reply.text) or {}
        if payload.get("tool"):
            result = self.tools.run(str(payload["tool"]), payload.get("args") or {})
            step.status = "done" if result.ok else "failed"
            return result.observation()
        step.status = "done"
        return str(payload.get("answer") or reply.text).strip()

    def run(self, task: str) -> PlanRun:
        trace = Trace(goal=task, agent=self.name)
        run = PlanRun(trace=trace)
        try:
            plan = self.plan(task)
        except LLMError as exc:
            trace.add("error", str(exc))
            run.stopped_reason = "llm_error"
            return run

        if not plan:
            trace.add("error", "planner returned no usable steps")
            run.stopped_reason = "empty_plan"
            return run

        trace.add("plan", "\n".join(f"{index}. {step.goal} [{step.tool or 'reasoning'}]" for index, step in enumerate(plan, 1)))

        while True:
            completed: List[PlanStep] = []
            for index, step in enumerate(plan, 1):
                result = self._execute_step(step, completed)
                step.result = result
                completed.append(step)
                trace.add("step", f"{index}. {step.goal} -> {result}", status=step.status, tool=step.tool)
                if step.status == "failed":
                    break

            failed = [step for step in plan if step.status == "failed"]
            if not failed:
                break
            if run.replans >= self.max_replans:
                run.stopped_reason = "step_failed"
                trace.add("error", f"step failed and no replans left: {failed[0].goal}")
                run.plan = plan
                return run

            run.replans += 1
            context = f"Step '{failed[0].goal}' failed with: {failed[0].result}"
            trace.add("replan", context)
            try:
                plan = self.plan(task, context=context)
            except LLMError as exc:
                trace.add("error", str(exc))
                run.stopped_reason = "llm_error"
                run.plan = plan
                return run
            trace.add("plan", "revised: " + " | ".join(step.goal for step in plan))

        run.plan = plan
        try:
            summary = self.executor.complete(
                [
                    {"role": "system", "content": SYNTHESIS_PROMPT},
                    {
                        "role": "user",
                        "content": f"Task: {task}\nStep results:\n"
                        + "\n".join(f"- {step.goal}: {step.result}" for step in plan),
                    },
                ]
            )
            run.answer = summary.text.strip()
        except LLMError as exc:
            trace.add("error", str(exc))
            run.stopped_reason = "llm_error"
            return run

        run.success = True
        trace.add("final", run.answer)
        return run
