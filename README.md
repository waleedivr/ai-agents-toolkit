# agentkit

Small, readable building blocks for LLM agents: four patterns, one tool layer,
one trace format. No framework, no hidden magic, standard library only.

Most agent frameworks are hard to debug because the loop is buried. This
toolkit does the opposite: each pattern is one file you can read in five
minutes, every run produces a JSON trace you can inspect, and tool failures are
returned to the model as observations instead of crashing the process.

## Patterns

| Pattern | File | Use it when |
| --- | --- | --- |
| **ReAct** | `agentkit/react.py` | You want visible reasoning before every action. Works with any chat model. |
| **Tool use (JSON)** | `agentkit/tool_use.py` | You need reliable structured calls from models without a function-calling API. |
| **Planner + executor** | `agentkit/planner_executor.py` | The task has clear sub-goals you want planned and auditable before anything runs. |
| **Multi-agent** | `agentkit/multi_agent.py` | Different tasks need different tools or prompts, run in sequence or in parallel. |

## Install

```bash
git clone https://github.com/waleedivr/ai-agents-toolkit.git
cd ai-agents-toolkit
python -m venv .venv && source .venv/bin/activate
pip install -e .          # or just: python -m agentkit
```

Python 3.9 or newer. There are no runtime dependencies.

## Quickstart

The toolkit ships with a `ScriptedLLM` that replays a fixed transcript, so
every example runs offline with no API key:

```bash
python -m agentkit react
```

```
=== react ===
goal: What is the status and USD value of order A-1042?
----------------------------------------------------------------------------------------
01 model        Thought: I need the order total before converting anything.
                Action: lookup_order
                Action Input: {"order_id": "A-1042"}
02 thought      I need the order total before converting anything.
03 tool         lookup_order({"order_id": "A-1042"}) -> {"order_id": "A-1042", "status": "shipped",
                "carrier": "Aramex", "eta": "2026-01-04", "total_egp": 8450}
04 model        Thought: The order is 8450 EGP. Convert it to USD.
                Action: convert_currency
                Action Input: {"amount": 8450, "source": "EGP", "target": "USD"}
05 thought      The order is 8450 EGP. Convert it to USD.
06 tool         convert_currency({"amount": 8450, "source": "EGP", "target": "USD"}) ->
                {"amount": 8450, "source": "EGP", "target": "USD", "converted": 169.0}
07 model        Thought: I have the converted total.
                Final Answer: Order A-1042 shipped with Aramex and is due 2026-01-04. Total 8,450 EGP,
                about 169 USD.
08 thought      I have the converted total.
09 final        Order A-1042 shipped with Aramex and is due 2026-01-04. Total 8,450 EGP, about 169 USD.
----------------------------------------------------------------------------------------
9 steps in 0 ms

answer: Order A-1042 shipped with Aramex and is due 2026-01-04. Total 8,450 EGP, about 169 USD.
```

Run all four patterns with `python -m agentkit`, or one at a time with
`react`, `tool-use`, `planner`, `multi`.

## Define a tool

A tool is a function plus a JSON Schema. The decorator writes the schema from
the signature, and docstring lines of the form `argument: description` become
argument descriptions:

```python
from agentkit import ToolRegistry, tool

@tool("Look up a customer order by id.")
def lookup_order(order_id: str) -> dict:
    """order_id: order id such as A-1042"""
    return {"order_id": order_id, "status": "shipped"}

registry = ToolRegistry([lookup_order])
print(registry.run("lookup_order", {"order_id": "A-1042"}).observation())
# {"order_id": "A-1042", "status": "shipped"}
```

Every call returns a `ToolResult`. Errors are values, not exceptions, so the
agent can read them and correct itself:

```python
>>> registry.run("lookup_order", {}).observation()
'ERROR: missing required argument(s): order_id'
>>> registry.run("delete_everything", {}).observation()
"ERROR: unknown tool 'delete_everything'. Available: lookup_order"
```

## ReAct agent

```python
from agentkit import ReActAgent, ToolRegistry, demo_tools
from agentkit.llm import ChatCompletionsLLM

agent = ReActAgent(llm=ChatCompletionsLLM(), tools=ToolRegistry(demo_tools()), max_steps=6)
run = agent.run("What is the status and USD value of order A-1042?")

print(run.answer)
print(run.success, run.stopped_reason)      # True final_answer
print([call["tool"] for call in run.tool_calls])   # ['lookup_order', 'convert_currency']
print(run.trace.to_json())                  # full step-by-step record
```

The loop has a hard step budget (`max_steps`), a strict output contract
(`Thought` / `Action` / `Action Input` / `Final Answer`), and stops with an
explicit reason: `final_answer`, `step_budget_exhausted`, `unparseable_reply`
or `llm_error`.

## JSON tool use

For models without native function calling, or when you want a contract you can
validate, one JSON object per turn:

```python
from agentkit import ToolCallingAgent, ToolRegistry, demo_tools

agent = ToolCallingAgent(llm=model, tools=ToolRegistry(demo_tools()), max_steps=5)
run = agent.run("How many words are in our release note, and what is 15% of 8,450?")
```

```json
{"thought": "Count the words first.", "tool": "text_stats", "args": {"text": "..."}}
{"thought": "Both answers are in.", "final": "16 words in 3 sentences. 15% of 8,450 is 1,267.5."}
```

The agent tolerates markdown fences and prose around the JSON, and feeds tool
errors back as the next message.

## Planner + executor

```python
from agentkit import PlannerExecutor, ToolRegistry, demo_tools

engine = PlannerExecutor(planner=model, executor=model, tools=ToolRegistry(demo_tools()))
run = engine.run("What is happening with order A-1043 and what should I do about it?")

for step in run.plan:
    print(step.status, step.goal, "->", step.result)
```

The planner returns up to five steps as JSON, the executor runs them in order,
and a failed step triggers at most one replan with the failure in context
(`max_replans=1`). Every step keeps its own status and result.

## Multi-agent orchestration

```python
from agentkit import Orchestrator, ToolRegistry, Worker, demo_tools

registry = ToolRegistry(demo_tools())

billing = Worker("billing", "order status, totals and currency conversion",
                 llm=billing_model, tools=registry.subset(["lookup_order", "convert_currency"]))
writer = Worker("writer", "summaries and text statistics",
                llm=writer_model, tools=registry.subset(["text_stats"]))

orchestrator = Orchestrator([billing, writer], router=router_model)
run = orchestrator.run_parallel(
    ["Where is order A-1044 and what is it worth in USD?", "Summarise the release note."],
    merge=merge_model,
)
print(run.answer)
```

Workers get their own model, prompt and tool subset. `run_parallel` routes every
task first, then runs the workers concurrently on a thread pool, preserving the
order of results. `run` executes them one after another. An unknown worker name
falls back to the first worker instead of failing the whole run.

## Running against a real model

Any OpenAI-compatible endpoint works - OpenAI, Azure proxies, Groq, Together,
Ollama, vLLM, LM Studio:

```bash
export OPENAI_API_KEY=sk-...
export AGENTKIT_MODEL=gpt-4o-mini
export AGENTKIT_BASE_URL=https://api.openai.com/v1   # or http://localhost:11434/v1
python -m agentkit react --llm openai --task "Convert 8450 EGP to USD"
```

For a local model, leave `OPENAI_API_KEY` unset and point `AGENTKIT_BASE_URL` at
the local server.

## CLI

```
python -m agentkit [all|react|tool-use|planner|multi]
                  [--llm scripted|openai]
                  [--task TEXT]
                  [--trace PATH]
```

`--trace /tmp/run.json` writes the full trace. With `all`, each pattern writes
`/tmp/run.json.<pattern>.json`.

## Project layout

```
agentkit/
  llm.py               ScriptedLLM + OpenAI-compatible backend, JSON extraction
  tools.py             @tool decorator, JSON Schema generation, ToolRegistry
  demo_tools.py        deterministic demo tools (orders, FX, calculator, stats)
  memory.py            Trace and short-term Memory
  react.py             ReAct loop
  tool_use.py          JSON tool-call loop
  planner_executor.py  plan, execute, replan
  multi_agent.py       router, workers, parallel execution
  cli.py               command line entry point
examples/
  quickstart.py        ReAct agent end to end
  multi_agent_demo.py  two specialists, parallel, merged answer
tests/
  test_agentkit.py     37 offline tests
```

## Tests

```bash
python -m unittest discover -s tests -v
```

37 tests, no network and no API key: schema generation, argument validation,
error-as-value behaviour, all four patterns, step budgets, replanning, worker
routing, trace serialisation.

## Design notes

- **Errors are values.** A failing tool returns `ToolResult(ok=False, error=...)`
  and its text goes back to the model. A run dies only on a model error or a
  step budget, and it says which.
- **One trace format.** Every pattern writes the same `Trace`, so logs from
  four different patterns compare directly, and `trace.save()` gives you a JSON
  artifact for post-mortems.
- **Prompts are contracts.** Each pattern's system prompt states the exact reply
  format. Parsing is tolerant (fences, prose) but never guesses.
- **No hidden state.** No globals, no registries that mutate at import time, no
  telemetry. Construct an agent, call `run`, read the result.

## License

MIT. See [LICENSE](LICENSE).
