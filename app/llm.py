"""Client for the local model server (Ollama), and parsing of the tool calls it returns."""
import ast
import json
import re

import httpx

from .config import Settings


class LLMError(Exception):
    """The model server is unreachable, still loading, or returned an error."""


class OllamaClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None) -> None:
        self.s = settings
        self.http = httpx.Client(base_url=settings.ollama_url, timeout=settings.llm_timeout_s,
                                 transport=transport)

    def chat(self, messages: list[dict], tools: list[dict] | None = None, num_predict: int | None = None) -> dict:
        body = {"model": self.s.model, "messages": messages, "stream": False, "keep_alive": -1,
                "options": {"temperature": 0, "seed": 7, "num_ctx": self.s.num_ctx,
                            "num_predict": num_predict or self.s.num_predict}}
        if tools:
            body["tools"] = tools
        if self.s.think is not None:
            body["think"] = self.s.think
        try:
            response = self.http.post("/api/chat", json=body)
            response.raise_for_status()
            return response.json()["message"]
        except httpx.HTTPStatusError as error:
            raise LLMError(f"model server returned {error.response.status_code}: "
                           f"{error.response.text[:200]}") from error
        except (httpx.HTTPError, KeyError, ValueError) as error:
            raise LLMError(f"model server problem: {type(error).__name__}: {error}") from error

    def status(self) -> dict:
        """Is the server up, is the model downloaded, is it in memory?"""
        state = {"model_server": False, "model_downloaded": False, "model_loaded": False}
        try:
            for key, path in (("model_downloaded", "/api/tags"), ("model_loaded", "/api/ps")):
                response = self.http.get(path, timeout=5)
                response.raise_for_status()
                names = {m["name"] for m in response.json().get("models") or []}
                state["model_server"] = True
                state[key] = bool({self.s.model, f"{self.s.model}:latest"} & names)
        except (httpx.HTTPError, KeyError, ValueError):
            pass
        return state


def _loads(text: str):
    """JSON, or the Python-style dict that small models sometimes write."""
    try:
        return json.loads(text)
    except ValueError:
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError, MemoryError, RecursionError):
            return None


def _json_blocks(text: str) -> list[str]:
    """Every top-level {...} block, ignoring braces inside strings."""
    blocks, depth, start, quote, escaped = [], 0, 0, False, False
    for i, ch in enumerate(text):
        if quote:
            quote, escaped = not (ch == '"' and not escaped), ch == "\\" and not escaped
        elif ch == '"' and depth:
            quote = True
        elif ch == "{":
            start = i if depth == 0 else start
            depth += 1
        elif ch == "}" and depth:
            depth -= 1
            if depth == 0:
                blocks.append(text[start:i + 1])
    return blocks


def extract_calls(message: dict, tool_names) -> tuple[list[tuple[str, object]], str | None]:
    """Returns (calls, problem). Accepts native tool_calls, or a call the model typed as text."""
    calls = []
    for call in message.get("tool_calls") or []:
        function = call.get("function") or {}
        arguments = function.get("arguments", {})
        if isinstance(arguments, str):
            arguments = _loads(arguments) if arguments.strip() else {}
        calls.append((str(function.get("name", "")), arguments))
    if calls:
        return calls, None

    content = message.get("content") or ""
    for block in _json_blocks(content):
        parsed = _loads(block)
        if not isinstance(parsed, dict):
            continue
        parsed = parsed.get("function") if isinstance(parsed.get("function"), dict) else parsed
        name = parsed.get("name") or parsed.get("tool")
        if isinstance(name, str) and ("arguments" in parsed or "parameters" in parsed or name in tool_names):
            arguments = parsed.get("arguments", parsed.get("parameters", {}))
            calls.append((name, _loads(arguments) if isinstance(arguments, str) else arguments))
    if calls:
        return calls, None
    typed = "|".join(map(re.escape, tool_names))
    if "<tool_call" in content or re.search(rf"\b(?:{typed})\s*\(|^\s*[\[{{].*\"(?:name|arguments)\"", content, re.S):
        return [], "Your tool call could not be read. Call the tool again with valid JSON arguments."
    return [], None
