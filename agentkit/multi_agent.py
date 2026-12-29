"""Multi-agent orchestration: one router, several specialists.

Each worker is an agent with its own role, its own tool subset and its own
model. The orchestrator decides which worker gets a task, runs workers in
sequence or in parallel, and keeps one trace for the whole run so you can see
who did what.
"""

from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .llm import LLM, LLMError, extract_json
from .memory import Trace
from .tool_use import ToolCallingAgent, ToolUseRun
from .tools import ToolRegistry

ROUTER_PROMPT = """You route tasks to specialist workers.

Workers:
{workers}

Reply with one JSON object:
{{"worker": "<worker name>", "task": "<the task, restated for that worker>"}}

Pick the single best worker. Never invent a worker name.
"""


@dataclass
class Worker:
    """A specialist agent: a role, a tool subset, a model."""

    name: str
    role: str
    llm: LLM
    tools: ToolRegistry
    max_steps: int = 5

    def agent(self) -> ToolCallingAgent:
        return ToolCallingAgent(self.llm, self.tools, max_steps=self.max_steps, name=self.name)


@dataclass
class Delegation:
    task: str
    worker: str
    answer: str
    success: bool
    trace: Optional[Trace] = None

    def to_dict(self) -> Dict[str, Any]:
        return {"task": self.task, "worker": self.worker, "answer": self.answer, "success": self.success}


@dataclass
class OrchestrationRun:
    answer: str = ""
    success: bool = False
    stopped_reason: str = "completed"
    delegations: List[Delegation] = field(default_factory=list)
    trace: Trace = field(default_factory=Trace)

    def __str__(self) -> str:
        return self.answer


class Orchestrator:
    """Routes tasks to workers and merges their answers."""

    def __init__(self, workers: List[Worker], router: LLM, max_parallel: int = 4, name: str = "orchestrator"):
        if not workers:
            raise ValueError("an orchestrator needs at least one worker")
        names = [worker.name for worker in workers]
        if len(set(names)) != len(names):
            raise ValueError(f"worker names must be unique: {names}")
        self.workers = {worker.name: worker for worker in workers}
        self.router = router
        self.max_parallel = max_parallel
        self.name = name

    def _worker_catalog(self) -> str:
        return "\n".join(f"- {worker.name}: {worker.role}" for worker in self.workers.values())

    def route(self, task: str) -> Delegation:
        reply = self.router.complete(
            [
                {"role": "system", "content": ROUTER_PROMPT.format(workers=self._worker_catalog())},
                {"role": "user", "content": f"Task: {task}"},
            ]
        )
        payload = extract_json(reply.text) or {}
        name = str(payload.get("worker") or "").strip()
        if name not in self.workers:
            # Fall back to the first worker instead of failing the whole run.
            name = next(iter(self.workers))
        return Delegation(task=str(payload.get("task") or task), worker=name, answer="", success=False)

    def _run_delegation(self, delegation: Delegation) -> Delegation:
        worker = self.workers[delegation.worker]
        result: ToolUseRun = worker.agent().run(delegation.task)
        delegation.answer = result.answer
        delegation.success = result.success
        delegation.trace = result.trace
        return delegation

    def delegate(self, task: str) -> Delegation:
        return self._run_delegation(self.route(task))

    def run_parallel(self, tasks: List[str], merge: Optional[LLM] = None) -> OrchestrationRun:
        """Route every task, then run the workers concurrently."""
        trace = Trace(goal=" | ".join(tasks), agent=self.name)
        run = OrchestrationRun(trace=trace)
        try:
            delegations = [self.route(task) for task in tasks]
        except LLMError as exc:
            trace.add("error", str(exc))
            run.stopped_reason = "llm_error"
            return run

        for delegation in delegations:
            trace.add("route", f"{delegation.task} -> {delegation.worker}", worker=delegation.worker)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_parallel) as pool:
            futures = [pool.submit(self._run_delegation, delegation) for delegation in delegations]
            results = [future.result() for future in futures]

        for result in results:
            trace.add(
                "delegation",
                f"{result.worker}: {result.answer}",
                worker=result.worker,
                success=result.success,
            )
        run.delegations = results
        run.success = all(result.success for result in results)

        if merge is not None:
            try:
                summary = merge.complete(
                    [
                        {
                            "role": "system",
                            "content": "Combine the specialist answers below into one answer for the user. Keep every fact.",
                        },
                        {
                            "role": "user",
                            "content": "\n\n".join(f"[{item.worker}]\n{item.answer}" for item in results),
                        },
                    ]
                )
                run.answer = summary.text.strip()
            except LLMError as exc:
                trace.add("error", str(exc))
                run.stopped_reason = "merge_failed"
                run.answer = "\n\n".join(f"[{item.worker}] {item.answer}" for item in results)
        else:
            run.answer = "\n\n".join(f"[{item.worker}] {item.answer}" for item in results)

        trace.add("final", run.answer)
        return run

    def run(self, tasks: List[str], merge: Optional[LLM] = None) -> OrchestrationRun:
        """Route and execute tasks one after another, in the order given."""
        if len(tasks) == 1:
            trace = Trace(goal=tasks[0], agent=self.name)
            run = OrchestrationRun(trace=trace)
            try:
                delegation = self.delegate(tasks[0])
            except LLMError as exc:
                trace.add("error", str(exc))
                run.stopped_reason = "llm_error"
                return run
            trace.add("route", f"{delegation.task} -> {delegation.worker}", worker=delegation.worker)
            trace.add("delegation", f"{delegation.worker}: {delegation.answer}", worker=delegation.worker)
            run.delegations = [delegation]
            run.answer = delegation.answer
            run.success = delegation.success
            trace.add("final", run.answer)
            return run
        return self.run_parallel(tasks, merge=merge)
