import ast
import operator
from datetime import datetime
from pathlib import Path
from agent.vector_store import search_docs

SANDBOX = Path("./sandbox").resolve()
SANDBOX.mkdir(exist_ok=True)

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def calculator(expression: str) -> str:
    def ev(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        raise ValueError("Unsupported expression")
    return str(ev(ast.parse(expression, mode="eval").body))


def current_time() -> str:
    return datetime.utcnow().isoformat() + "Z"


def read_file(path: str) -> str:
    p = (SANDBOX / path).resolve()
    if not str(p).startswith(str(SANDBOX)):
        return "ERROR: path escapes sandbox"
    if not p.exists():
        return f"ERROR: {path} not found"
    if p.stat().st_size > 200_000:
        return "ERROR: file too large"
    return p.read_text(encoding="utf-8", errors="ignore")


TOOLS = {
    "calculator": {
        "fn": calculator,
        "schema": {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate arithmetic expression.",
                "parameters": {
                    "type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"],
                },
            },
        },
    },
    "current_time": {
        "fn": current_time,
        "schema": {
            "type": "function",
            "function": {
                "name": "current_time",
                "description": "Get current UTC time in ISO format.",
                "parameters": {"type": "object", "properties": {}},
            },
        },
    },
    "read_file": {
        "fn": read_file,
        "schema": {
            "type": "function",
            "function": {
                "name": "read_file",
                "description": "Read UTF-8 text file from sandbox directory.",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}},
                    "required": ["path"],
                },
            },
        },
    },
    "search_docs": {
        "fn": search_docs,
        "schema": {
            "type": "function",
            "function": {
                "name": "search_docs",
                "description": (
                    "Search indexed documentation in Qdrant (hybrid dense+sparse). "
                    "Use for any question about the docs. "
                    "Always use top_k 3-5, never 1."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query_text": {"type": "string"},
                        "top_k": {
                            "type": "integer",
                            "description": (
                                "Number of chunks to return. Use 3-5. "
                                "Never use 1: one chunk is often insufficient."
                            ),
                            "default": 3,
                        },
                        "source": {"type": "string"},
                        "tenant_id": {"type": "string"},
                        "hybrid": {
                            "type": "boolean",
                            "description": "Use hybrid dense+sparse retrieval with RRF. Default true.",
                            "default": True,
                        },
                    },
                    "required": ["query_text"],
                },
            },
        },
    },
}