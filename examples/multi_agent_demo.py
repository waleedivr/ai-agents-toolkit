"""Route two tasks to two specialists and merge the answers."""

import json

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentkit import Orchestrator, ScriptedLLM, ToolRegistry, Worker, demo_tools

registry = ToolRegistry(demo_tools())

billing = Worker(
    name="billing",
    role="order status, totals and currency conversion",
    llm=ScriptedLLM(
        [
            json.dumps({"tool": "lookup_order", "args": {"order_id": "A-1044"}}),
            json.dumps(
                {
                    "tool": "convert_currency",
                    "args": {"amount": 11900, "source": "EGP", "target": "USD"},
                }
            ),
            json.dumps({"final": "A-1044 was delivered by Bosta on 2025-12-27; 11,900 EGP is about 238 USD."}),
        ]
    ),
    tools=registry.subset(["lookup_order", "convert_currency"]),
)

writer = Worker(
    name="writer",
    role="summaries and text statistics",
    llm=ScriptedLLM(
        [
            json.dumps(
                {
                    "tool": "text_stats",
                    "args": {"text": "Billing now exports to CSV. Reporting moves to the warehouse next week."},
                }
            ),
            json.dumps({"final": "Billing exports to CSV now; reporting moves to the warehouse next week."}),
        ]
    ),
    tools=registry.subset(["text_stats"]),
)

router = ScriptedLLM(
    [
        json.dumps({"worker": "billing", "task": "Where is order A-1044 and what is it worth in USD?"}),
        json.dumps({"worker": "writer", "task": "Summarise the release note."}),
    ]
)

orchestrator = Orchestrator([billing, writer], router=router)
run = orchestrator.run_parallel(
    ["Where is order A-1044 and what is it worth in USD?", "Summarise the release note."]
)

print(run.trace.render())
print("\nanswer:", run.answer)
for delegation in run.delegations:
    print(f"- {delegation.worker}: {delegation.answer} (success={delegation.success})")
