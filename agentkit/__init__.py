"""agentkit - small, readable building blocks for LLM agents.

Four patterns, one tool layer, one trace format:

    from agentkit import ReActAgent, ToolRegistry, ScriptedLLM, demo_tools

    agent = ReActAgent(ScriptedLLM([...]), ToolRegistry(demo_tools()))
    run = agent.run("Convert 8450 EGP to USD")
    print(run.answer, run.trace.to_json())

Patterns
--------
``react``              reason / act / observe loop with a text contract
``tool_use``           one JSON tool call per turn, works with any model
``planner_executor``   plan once, execute step by step, replan on failure
``multi_agent``        router plus specialist workers, sequential or parallel
"""

from .demo_tools import demo_tools
from .llm import ChatCompletionsLLM, LLM, LLMError, LLMResponse, ScriptedLLM, extract_json
from .memory import Memory, Step, Trace
from .multi_agent import Delegation, OrchestrationRun, Orchestrator, Worker
from .planner_executor import PlanRun, PlanStep, PlannerExecutor
from .react import AgentRun, ReActAgent
from .tool_use import ToolCallingAgent, ToolUseRun
from .tools import Tool, ToolRegistry, ToolResult, tool

__version__ = "1.0.0"

__all__ = [
    "AgentRun",
    "ChatCompletionsLLM",
    "Delegation",
    "LLM",
    "LLMError",
    "LLMResponse",
    "Memory",
    "OrchestrationRun",
    "Orchestrator",
    "PlanRun",
    "PlanStep",
    "PlannerExecutor",
    "ReActAgent",
    "ScriptedLLM",
    "Step",
    "Tool",
    "ToolCallingAgent",
    "ToolRegistry",
    "ToolResult",
    "ToolUseRun",
    "Trace",
    "Worker",
    "demo_tools",
    "extract_json",
    "tool",
    "__version__",
]
