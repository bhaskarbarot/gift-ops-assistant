import json

import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.data import OpsData
from app.main import create_app
from app.sops import SopIndex
from app.store import Store
from app.tools import Toolbox, TurnContext


def call(name, **arguments):
    """A model reply that calls one tool."""
    return {"role": "assistant", "content": "",
            "tool_calls": [{"function": {"name": name, "arguments": arguments}}]}


def say(text):
    return {"role": "assistant", "content": text}


class FakeLLM:
    """Plays back scripted replies in place of the model, and records what it was sent."""

    def __init__(self):
        self.script, self.requests = [], []

    def chat(self, messages, tools=None, num_predict=None):
        if num_predict == 1:  # warm-up
            return say("")
        self.requests.append({"messages": json.loads(json.dumps(messages)), "tools": tools})
        return self.script.pop(0)

    def status(self):
        return {"model_server": True, "model_downloaded": True, "model_loaded": True}


@pytest.fixture
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("DB_PATH", str(tmp_path / "ops.db"))
    return Settings()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def client(settings, llm):
    with TestClient(create_app(settings, llm)) as c:
        yield c


@pytest.fixture
def ask(client, llm):
    def _ask(message, *replies, session="s1"):
        llm.script = list(replies)
        response = client.post("/chat", json={"session_id": session, "message": message})
        assert response.status_code == 200, response.text
        return response.json()
    return _ask


@pytest.fixture
def data(settings):
    return OpsData(settings.data_dir)


@pytest.fixture
def run_tool(settings, data):
    box = Toolbox(data, SopIndex(settings.data_dir / "sops"), Store(settings.db_path))

    def _run(name, arguments, message="", findings=(), last_answer=""):
        return box.run(name, arguments, TurnContext("s1", message, last_answer, findings=list(findings)))
    return _run
