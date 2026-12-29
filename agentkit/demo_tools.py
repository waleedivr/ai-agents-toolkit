"""Small, deterministic tools used by the examples and the tests.

They stand in for the real thing (a CRM lookup, a billing API, a search
index) so the patterns can be read and run without any credentials.
"""

from __future__ import annotations

import ast
import datetime as _dt
import operator
from typing import Any, Dict, List

from .tools import Tool, tool

_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float)):
            return node.value
        raise ValueError("only numbers are allowed")
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported expression")


@tool("Evaluate an arithmetic expression. Supports + - * / // % ** and parentheses.")
def calculator(expression: str) -> float:
    """expression: arithmetic expression such as (1200 * 1.14) + 30"""
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree)


_ORDERS: Dict[str, Dict[str, Any]] = {
    "A-1042": {"status": "shipped", "carrier": "Aramex", "eta": "2026-01-04", "total_egp": 8450},
    "A-1043": {"status": "awaiting_payment", "carrier": None, "eta": None, "total_egp": 2390},
    "A-1044": {"status": "delivered", "carrier": "Bosta", "eta": "2025-12-27", "total_egp": 11900},
}


@tool("Look up a customer order by its order id.")
def lookup_order(order_id: str) -> Dict[str, Any]:
    """order_id: order id such as A-1042"""
    record = _ORDERS.get(order_id.strip().upper())
    if record is None:
        raise KeyError(f"no order with id {order_id!r}")
    return {"order_id": order_id.strip().upper(), **record}


_FX = {"USD": 1.0, "EGP": 0.020, "EUR": 1.09, "SAR": 0.27, "AED": 0.27}


@tool("Convert an amount between currencies using fixed demo rates.")
def convert_currency(amount: float, source: str, target: str) -> Dict[str, Any]:
    """amount: amount to convert
    source: three-letter source currency code
    target: three-letter target currency code"""
    source, target = source.upper(), target.upper()
    for code in (source, target):
        if code not in _FX:
            raise ValueError(f"unsupported currency {code}; known: {', '.join(sorted(_FX))}")
    converted = amount * _FX[source] / _FX[target]
    return {"amount": amount, "source": source, "target": target, "converted": round(converted, 2)}


@tool("Return the current UTC date and time in ISO-8601 format.")
def now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()


@tool("Count words, sentences and characters in a piece of text.")
def text_stats(text: str) -> Dict[str, int]:
    """text: the text to analyse"""
    sentences = [chunk for chunk in text.replace("!", ".").replace("?", ".").split(".") if chunk.strip()]
    return {
        "characters": len(text),
        "words": len(text.split()),
        "sentences": len(sentences),
    }


def demo_tools() -> List[Tool]:
    """The default tool set used by the examples and tests."""
    return [calculator, lookup_order, convert_currency, now, text_stats]
