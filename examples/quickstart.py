"""Build a ReAct agent in ten lines and print its trace."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentkit import ReActAgent, ScriptedLLM, ToolRegistry, demo_tools

script = [
    'Thought: The order id is in the task.\nAction: lookup_order\nAction Input: {"order_id": "A-1042"}',
    'Thought: Convert the total to USD.\n'
    'Action: convert_currency\nAction Input: {"amount": 8450, "source": "EGP", "target": "USD"}',
    'Thought: Done.\nFinal Answer: A-1042 shipped with Aramex, 8,450 EGP (about 169 USD).',
]

agent = ReActAgent(llm=ScriptedLLM(script), tools=ToolRegistry(demo_tools()), max_steps=5)
run = agent.run("What is the status and USD value of order A-1042?")

print(run.trace.render())
print("\nanswer:", run.answer)
print("tool calls:", [call["tool"] for call in run.tool_calls])
