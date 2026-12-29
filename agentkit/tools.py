"""Tool definitions, schema generation and a registry.

A tool is a plain Python function plus a JSON Schema for its arguments. The
``@tool`` decorator derives the schema from the signature and type hints, so
adding a capability is one decorator:

    @tool("Add two numbers")
    def add(a: int, b: int) -> int:
        return a + b

Every pattern in the toolkit consumes tools through ``ToolRegistry``: the
same definitions work with a ReAct prompt, a JSON tool-call protocol or a
native function-calling model.
"""

from __future__ import annotations

import inspect
import json
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

_PY_TO_JSON = {
    str: "string",
    int: "integer",
    float: "number",
    bool: "boolean",
    list: "array",
    dict: "object",
}


@dataclass
class ToolResult:
    """Outcome of one tool call. Errors are values, never exceptions."""

    name: str
    arguments: Dict[str, Any]
    value: Any = None
    error: Optional[str] = None
    duration_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None

    def observation(self) -> str:
        """The string an agent sees after the call."""
        if not self.ok:
            return f"ERROR: {self.error}"
        if isinstance(self.value, (dict, list)):
            return json.dumps(self.value, ensure_ascii=False)
        return str(self.value)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tool": self.name,
            "arguments": self.arguments,
            "ok": self.ok,
            "value": self.value,
            "error": self.error,
            "duration_ms": round(self.duration_ms, 2),
        }


@dataclass
class Tool:
    """A callable capability with a JSON Schema for its arguments."""

    name: str
    description: str
    func: Callable[..., Any]
    parameters: Dict[str, Any] = field(default_factory=dict)

    def schema(self) -> Dict[str, Any]:
        """Function schema in the OpenAI ``tools`` format."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def signature(self) -> str:
        """Human-readable signature used in ReAct prompts."""
        props = self.parameters.get("properties", {})
        required = set(self.parameters.get("required", []))
        args = ", ".join(
            f"{key}: {spec.get('type', 'any')}" + ("" if key in required else " = optional")
            for key, spec in props.items()
        )
        return f"{self.name}({args})"

    def run(self, arguments: Any = None) -> ToolResult:
        """Call the tool. ``arguments`` may be a dict or a JSON string."""
        if arguments is None:
            arguments = {}
        if isinstance(arguments, str):
            text = arguments.strip() or "{}"
            try:
                arguments = json.loads(text)
            except ValueError:
                return ToolResult(self.name, {}, error=f"arguments are not valid JSON: {text[:200]}")
        if not isinstance(arguments, dict):
            return ToolResult(self.name, {}, error="arguments must be a JSON object")

        unexpected = [key for key in arguments if key not in self.parameters.get("properties", {})]
        if unexpected and self.parameters.get("properties"):
            return ToolResult(self.name, arguments, error=f"unknown argument(s): {', '.join(unexpected)}")
        missing = [key for key in self.parameters.get("required", []) if key not in arguments]
        if missing:
            return ToolResult(self.name, arguments, error=f"missing required argument(s): {', '.join(missing)}")

        started = time.perf_counter()
        try:
            value = self.func(**arguments)
        except Exception as exc:  # noqa: BLE001 - tool errors are data for the agent
            return ToolResult(
                self.name,
                arguments,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=(time.perf_counter() - started) * 1000,
            )
        return ToolResult(self.name, arguments, value=value, duration_ms=(time.perf_counter() - started) * 1000)


def _build_parameters(func: Callable[..., Any]) -> Dict[str, Any]:
    signature = inspect.signature(func)
    hints = getattr(func, "__annotations__", {})
    properties: Dict[str, Any] = {}
    required: List[str] = []

    for name, parameter in signature.parameters.items():
        if name in {"self", "cls"}:
            continue
        annotation = hints.get(name, str)
        json_type = _PY_TO_JSON.get(annotation, "string")
        spec: Dict[str, Any] = {"type": json_type}
        doc = _parameter_doc(func, name)
        if doc:
            spec["description"] = doc
        if parameter.default is inspect.Parameter.empty:
            required.append(name)
        else:
            default = parameter.default
            if isinstance(default, (str, int, float, bool)) or default is None:
                spec["default"] = default
        properties[name] = spec

    return {"type": "object", "properties": properties, "required": required}


def _parameter_doc(func: Callable[..., Any], name: str) -> Optional[str]:
    """Pull ``name: description`` lines out of a Google-style docstring."""
    doc = inspect.getdoc(func) or ""
    for line in doc.splitlines():
        line = line.strip()
        if line.startswith(name + ":") or line.startswith(name + " :"):
            return line.split(":", 1)[1].strip()
    return None


def tool(description: str, name: Optional[str] = None) -> Callable[[Callable[..., Any]], Tool]:
    """Turn a function into a ``Tool``.

    The docstring can document arguments one per line as ``arg: description``;
    those lines become JSON Schema descriptions.
    """

    def decorator(func: Callable[..., Any]) -> Tool:
        return Tool(
            name=name or func.__name__,
            description=description or (inspect.getdoc(func) or "").splitlines()[0],
            func=func,
            parameters=_build_parameters(func),
        )

    return decorator


class ToolRegistry:
    """A named set of tools an agent may call."""

    def __init__(self, tools: Optional[List[Tool]] = None):
        self._tools: Dict[str, Tool] = {}
        for item in tools or []:
            self.register(item)

    def register(self, item: Tool) -> Tool:
        if item.name in self._tools:
            raise ValueError(f"duplicate tool name: {item.name}")
        self._tools[item.name] = item
        return item

    def add(self, description: str, name: Optional[str] = None):
        """Decorator form: ``@registry.add("...")`` registers a new tool."""
        decorator = tool(description, name=name)
        original = decorator

        def wrapper(func: Callable[..., Any]) -> Callable[..., Any]:
            self.register(original(func))
            return func

        return wrapper

    def subset(self, names: List[str]) -> "ToolRegistry":
        return ToolRegistry([self._tools[name] for name in names if name in self._tools])

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def names(self) -> List[str]:
        return sorted(self._tools)

    def schemas(self) -> List[Dict[str, Any]]:
        return [self._tools[name].schema() for name in self.names()]

    def catalog(self) -> str:
        """Text catalogue for prompts that cannot use native function calling."""
        if not self._tools:
            return "(no tools available)"
        return "\n".join(
            f"- {item.signature()}: {item.description}" for item in (self._tools[n] for n in self.names())
        )

    def run(self, name: str, arguments: Any = None) -> ToolResult:
        item = self._tools.get(name)
        if item is None:
            return ToolResult(name, {}, error=f"unknown tool '{name}'. Available: {', '.join(self.names())}")
        return item.run(arguments)

    def __len__(self) -> int:
        return len(self._tools)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __iter__(self):
        return iter(self._tools[name] for name in self.names())


def describe_error(exc: BaseException) -> str:
    """Compact one-line error for traces."""
    return "".join(traceback.format_exception_only(type(exc), exc)).strip()
