"""Offline test suite: no network, no API key, no flakiness.

    python -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from agentkit import (  # noqa: E402
    ChatCompletionsLLM,
    LLMError,
    Memory,
    Orchestrator,
    PlannerExecutor,
    ReActAgent,
    ScriptedLLM,
    ToolCallingAgent,
    ToolRegistry,
    Trace,
    Worker,
    demo_tools,
    extract_json,
    tool,
)
from agentkit.demo_tools import calculator, convert_currency, lookup_order  # noqa: E402


def registry():
    return ToolRegistry(demo_tools())


class TestToolSchema(unittest.TestCase):
    def test_schema_is_derived_from_signature(self):
        schema = calculator.schema()
        self.assertEqual(schema["type"], "function")
        self.assertEqual(schema["function"]["name"], "calculator")
        params = schema["function"]["parameters"]
        self.assertEqual(params["properties"]["expression"]["type"], "string")
        self.assertEqual(params["required"], ["expression"])

    def test_optional_argument_is_not_required(self):
        @tool("Add a value to a base.")
        def add(base: int, step: int = 1) -> int:
            """base: starting value
            step: how much to add"""
            return base + step

        params = add.parameters
        self.assertEqual(params["required"], ["base"])
        self.assertEqual(params["properties"]["step"]["type"], "integer")
        self.assertEqual(params["properties"]["step"]["default"], 1)
        self.assertEqual(params["properties"]["base"]["description"], "starting value")

    def test_signature_marks_optional_arguments(self):
        self.assertEqual(calculator.signature(), "calculator(expression: string)")


class TestToolRegistry(unittest.TestCase):
    def test_run_returns_value(self):
        result = registry().run("calculator", {"expression": "2 * (3 + 4)"})
        self.assertTrue(result.ok)
        self.assertEqual(result.value, 14)
        self.assertEqual(result.observation(), "14")

    def test_arguments_accept_json_string(self):
        result = registry().run("convert_currency", '{"amount": 100, "source": "USD", "target": "EGP"}')
        self.assertTrue(result.ok)
        self.assertEqual(result.value["converted"], 5000.0)

    def test_unknown_tool_is_an_error_value(self):
        result = registry().run("nope", {})
        self.assertFalse(result.ok)
        self.assertIn("unknown tool", result.error)
        self.assertTrue(result.observation().startswith("ERROR:"))

    def test_missing_and_unknown_arguments_are_rejected(self):
        self.assertIn("missing required argument", registry().run("calculator", {}).error)
        self.assertIn("unknown argument", registry().run("calculator", {"expr": "1+1"}).error)

    def test_tool_exception_becomes_error_value(self):
        result = registry().run("lookup_order", {"order_id": "A-0000"})
        self.assertFalse(result.ok)
        self.assertIn("KeyError", result.error)

    def test_subset_and_catalog(self):
        subset = registry().subset(["calculator", "now"])
        self.assertEqual(subset.names(), ["calculator", "now"])
        self.assertIn("calculator(expression: string)", subset.catalog())
        self.assertIn("Return the current UTC date", subset.catalog())

    def test_duplicate_registration_is_refused(self):
        with self.assertRaises(ValueError):
            registry().register(calculator)


class TestJsonExtraction(unittest.TestCase):
    def test_plain_object(self):
        self.assertEqual(extract_json('{"a": 1}'), {"a": 1})

    def test_fenced_block(self):
        self.assertEqual(extract_json('```json\n{"a": 2}\n```'), {"a": 2})

    def test_object_inside_prose(self):
        self.assertEqual(extract_json('sure: {"a": 3} hope that helps'), {"a": 3})

    def test_garbage_returns_none(self):
        self.assertIsNone(extract_json("no json here"))
        self.assertIsNone(extract_json(""))


class TestReAct(unittest.TestCase):
    def test_two_tool_calls_then_answer(self):
        llm = ScriptedLLM(
            [
                'Thought: look it up.\nAction: lookup_order\nAction Input: {"order_id": "A-1042"}',
                'Thought: convert.\n'
                'Action: convert_currency\nAction Input: {"amount": 8450, "source": "EGP", "target": "USD"}',
                "Thought: done.\nFinal Answer: 8,450 EGP is about 169 USD.",
            ]
        )
        run = ReActAgent(llm, registry(), max_steps=5).run("value of A-1042 in USD?")
        self.assertTrue(run.success)
        self.assertEqual(run.stopped_reason, "final_answer")
        self.assertEqual(len(run.tool_calls), 2)
        self.assertIn("169 USD", run.answer)
        self.assertEqual([step.kind for step in run.trace.steps].count("tool"), 2)

    def test_tool_error_is_fed_back_to_the_model(self):
        llm = ScriptedLLM(
            [
                'Action: lookup_order\nAction Input: {"order_id": "missing"}',
                'Thought: bad id, nothing to report.\nFinal Answer: no such order.',
            ]
        )
        run = ReActAgent(llm, registry(), max_steps=3).run("status of missing?")
        self.assertTrue(run.success)
        self.assertFalse(run.tool_calls[0]["ok"])
        second_prompt = llm.calls[1]["messages"][-1]["content"]
        self.assertIn("Observation: ERROR", second_prompt)

    def test_step_budget_is_enforced(self):
        llm = ScriptedLLM(['Action: now\nAction Input: {}'] * 5)
        run = ReActAgent(llm, registry(), max_steps=3).run("loop forever")
        self.assertFalse(run.success)
        self.assertEqual(run.stopped_reason, "step_budget_exhausted")
        self.assertEqual(len(run.tool_calls), 3)

    def test_json_reply_is_accepted_as_fallback(self):
        llm = ScriptedLLM([json.dumps({"final": "42"})])
        run = ReActAgent(llm, registry()).run("answer?")
        self.assertTrue(run.success)
        self.assertEqual(run.answer, "42")

    def test_unparseable_reply_stops_the_run(self):
        run = ReActAgent(ScriptedLLM(["I would rather chat."]), registry()).run("answer?")
        self.assertFalse(run.success)
        self.assertEqual(run.stopped_reason, "unparseable_reply")


class TestToolCallingAgent(unittest.TestCase):
    def test_json_protocol(self):
        llm = ScriptedLLM(
            [
                json.dumps({"thought": "count", "tool": "text_stats", "args": {"text": "one two three"}}),
                json.dumps({"thought": "done", "final": "3 words"}),
            ]
        )
        run = ToolCallingAgent(llm, registry(), max_steps=4).run("count words")
        self.assertTrue(run.success)
        self.assertEqual(run.tool_calls[0]["value"]["words"], 3)
        self.assertEqual(run.answer, "3 words")

    def test_unknown_tool_is_reported_and_recoverable(self):
        llm = ScriptedLLM(
            [
                json.dumps({"tool": "delete_everything", "args": {}}),
                json.dumps({"final": "could not do it"}),
            ]
        )
        run = ToolCallingAgent(llm, registry(), max_steps=3).run("do the impossible")
        self.assertFalse(run.tool_calls[0]["ok"])
        self.assertTrue(run.success)


class TestPlannerExecutor(unittest.TestCase):
    def test_plan_runs_tools_then_summarises(self):
        plan = json.dumps(
            {
                "steps": [
                    {"goal": "look up A-1043", "tool": "lookup_order", "args": {"order_id": "A-1043"}},
                    {"goal": "explain next action", "tool": None, "args": {}},
                ]
            }
        )
        llm = ScriptedLLM([plan, json.dumps({"answer": "chase the payment"}), "Order A-1043 needs payment."])
        run = PlannerExecutor(llm, registry()).run("what about A-1043?")
        self.assertTrue(run.success)
        self.assertEqual([step.status for step in run.plan], ["done", "done"])
        self.assertEqual(run.answer, "Order A-1043 needs payment.")
        self.assertEqual(run.replans, 0)

    def test_failed_step_triggers_one_replan(self):
        bad_plan = json.dumps({"steps": [{"goal": "look up X-1", "tool": "lookup_order", "args": {"order_id": "X-1"}}]})
        good_plan = json.dumps({"steps": [{"goal": "look up A-1042", "tool": "lookup_order", "args": {"order_id": "A-1042"}}]})
        llm = ScriptedLLM([bad_plan, good_plan, "Order A-1042 has shipped."])
        run = PlannerExecutor(llm, registry(), max_replans=1).run("find the order")
        self.assertTrue(run.success)
        self.assertEqual(run.replans, 1)
        self.assertIn("shipped", run.answer)

    def test_empty_plan_stops_cleanly(self):
        run = PlannerExecutor(ScriptedLLM(["not json"]), registry()).run("anything")
        self.assertFalse(run.success)
        self.assertEqual(run.stopped_reason, "empty_plan")


class TestOrchestrator(unittest.TestCase):
    def _workers(self):
        billing = Worker(
            "billing",
            "orders and money",
            ScriptedLLM([json.dumps({"tool": "lookup_order", "args": {"order_id": "A-1042"}}), json.dumps({"final": "shipped"})]),
            registry().subset(["lookup_order"]),
        )
        writer = Worker(
            "writer",
            "text",
            ScriptedLLM([json.dumps({"tool": "text_stats", "args": {"text": "a b c"}}), json.dumps({"final": "3 words"})]),
            registry().subset(["text_stats"]),
        )
        return [billing, writer]

    def test_routes_to_the_right_worker(self):
        router = ScriptedLLM([json.dumps({"worker": "billing", "task": "status of A-1042"})])
        run = Orchestrator(self._workers(), router=router).run(["status of A-1042"])
        self.assertTrue(run.success)
        self.assertEqual(run.delegations[0].worker, "billing")
        self.assertEqual(run.answer, "shipped")

    def test_parallel_run_keeps_order_and_merges(self):
        router = ScriptedLLM(
            [
                json.dumps({"worker": "billing", "task": "status"}),
                json.dumps({"worker": "writer", "task": "count"}),
            ]
        )
        merge = ScriptedLLM(["combined answer"])
        run = Orchestrator(self._workers(), router=router).run_parallel(["status", "count"], merge=merge)
        self.assertEqual([item.worker for item in run.delegations], ["billing", "writer"])
        self.assertEqual(run.answer, "combined answer")
        self.assertTrue(run.success)

    def test_unknown_worker_falls_back_to_first(self):
        router = ScriptedLLM([json.dumps({"worker": "ghost", "task": "status"})])
        run = Orchestrator(self._workers(), router=router).run(["status"])
        self.assertEqual(run.delegations[0].worker, "billing")

    def test_duplicate_worker_names_refused(self):
        billing = self._workers()[0]
        with self.assertRaises(ValueError):
            Orchestrator([billing, billing], router=ScriptedLLM([]))


class TestMemoryAndTrace(unittest.TestCase):
    def test_memory_trims_window(self):
        memory = Memory(system="be brief", keep_last=2)
        for index in range(4):
            memory.add("user", f"m{index}")
        built = memory.build()
        self.assertEqual(built[0]["role"], "system")
        self.assertEqual([message["content"] for message in built[1:]], ["m2", "m3"])

    def test_trace_serialises_to_json(self):
        trace = Trace(goal="goal")
        trace.add("thought", "thinking")
        trace.add("tool", "calculator() -> 4", ok=True)
        payload = json.loads(trace.to_json())
        self.assertEqual(payload["goal"], "goal")
        self.assertEqual(len(payload["steps"]), 2)
        self.assertEqual(payload["steps"][1]["data"]["ok"], True)

    def test_trace_saves_to_disk(self):
        trace = Trace(goal="g")
        trace.add("final", "done")
        with tempfile.TemporaryDirectory() as folder:
            path = trace.save(os.path.join(folder, "trace.json"))
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(json.load(handle)["steps"][0]["content"], "done")


class TestBackends(unittest.TestCase):
    def test_scripted_llm_records_prompts(self):
        llm = ScriptedLLM(["hi"])
        llm.complete([{"role": "user", "content": "hello"}])
        self.assertEqual(llm.calls[0]["messages"][0]["content"], "hello")
        self.assertEqual(llm.remaining, 0)

    def test_scripted_llm_raises_when_exhausted(self):
        with self.assertRaises(LLMError):
            ScriptedLLM([]).complete([])

    def test_chat_completions_reads_environment(self):
        backend = ChatCompletionsLLM(model="m", api_key="k", base_url="http://localhost:1234/v1/")
        self.assertEqual(backend.base_url, "http://localhost:1234/v1")
        self.assertEqual(backend.model, "m")
        self.assertEqual(backend.api_key, "k")


class TestDemoTools(unittest.TestCase):
    def test_calculator_rejects_code(self):
        result = calculator.run({"expression": "__import__('os').system('true')"})
        self.assertFalse(result.ok)

    def test_convert_currency_validates_codes(self):
        self.assertFalse(convert_currency.run({"amount": 1, "source": "XXX", "target": "USD"}).ok)

    def test_lookup_order_normalises_id(self):
        self.assertTrue(lookup_order.run({"order_id": " a-1042 "}).ok)


if __name__ == "__main__":
    unittest.main(verbosity=2)
