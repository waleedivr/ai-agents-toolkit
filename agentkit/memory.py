"""Run memory: the trace every pattern writes to.

An agent run is a sequence of steps (thought, tool call, observation, plan,
final answer). ``Trace`` stores them with timestamps, renders them for the
terminal and serialises them to JSON, which is what you actually want when
something goes wrong at 2am.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional


@dataclass
class Step:
    index: int
    kind: str
    content: str
    agent: Optional[str] = None
    data: Dict[str, Any] = field(default_factory=dict)
    at: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "index": self.index,
            "kind": self.kind,
            "agent": self.agent,
            "content": self.content,
            "data": self.data,
            "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(self.at)) + "Z",
        }


class Trace:
    """Append-only record of what an agent did and why."""

    def __init__(self, goal: str = "", agent: str = "agent"):
        self.goal = goal
        self.agent = agent
        self.steps: List[Step] = []
        self.started = time.time()

    def add(self, kind: str, content: str, agent: Optional[str] = None, **data: Any) -> Step:
        step = Step(
            index=len(self.steps) + 1,
            kind=kind,
            content=str(content),
            agent=agent or self.agent,
            data=data,
        )
        self.steps.append(step)
        return step

    def of_kind(self, kind: str) -> List[Step]:
        return [step for step in self.steps if step.kind == kind]

    @property
    def duration_ms(self) -> float:
        return (time.time() - self.started) * 1000

    def render(self, width: int = 88) -> str:
        """Human-readable trace for the terminal."""
        lines = [f"goal: {self.goal}", "-" * min(width, 88)]
        for step in self.steps:
            label = f"{step.index:02d} {step.kind:<12}"
            body = step.content.strip().replace("\n", "\n" + " " * 16)
            lines.append(f"{label} {body}")
        lines.append("-" * min(width, 88))
        lines.append(f"{len(self.steps)} steps in {self.duration_ms:.0f} ms")
        return "\n".join(lines)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "goal": self.goal,
            "agent": self.agent,
            "duration_ms": round(self.duration_ms, 2),
            "steps": [step.to_dict() for step in self.steps],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)

    def save(self, path: str) -> str:
        with open(path, "w", encoding="utf-8") as handle:
            handle.write(self.to_json())
        return path


class Memory:
    """Short-term memory for one conversation.

    Keeps the messages an agent sends to the model, and trims old turns when
    the window gets long. Long-term memory belongs to your vector store or
    database; this class deliberately stays small and explicit.
    """

    def __init__(self, system: str = "", keep_last: int = 12):
        self.system = system
        self.keep_last = keep_last
        self.messages: List[Dict[str, str]] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def extend(self, messages: Iterable[Dict[str, str]]) -> None:
        for message in messages:
            self.add(message["role"], message["content"])

    def build(self) -> List[Dict[str, str]]:
        """Messages to send: system prompt plus the trimmed window."""
        window = self.messages[-self.keep_last :] if self.keep_last else self.messages
        built = [{"role": "system", "content": self.system}] if self.system else []
        built.extend(window)
        return built

    def clear(self) -> None:
        self.messages.clear()

    def __len__(self) -> int:
        return len(self.messages)
