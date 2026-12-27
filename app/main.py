"""HTTP API: POST /chat, GET /work-orders, GET /health."""
import logging
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from .agent import Agent
from .config import Settings
from .data import OpsData
from .llm import LLMError, OllamaClient
from .sops import SopIndex
from .store import Store
from .tools import Toolbox

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
log = logging.getLogger("api")


class ChatRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    session_id: str = Field(min_length=1, max_length=128)
    message: str = Field(min_length=1, max_length=2000)


class ToolCall(BaseModel):
    name: str
    arguments: object
    ok: bool
    result: str


class ChatResponse(BaseModel):
    session_id: str
    answer: str
    tool_calls: list[ToolCall]
    steps: int
    grounding: str


def create_app(settings: Settings | None = None, llm=None) -> FastAPI:
    settings = settings or Settings()
    llm = llm or OllamaClient(settings)
    data = OpsData(settings.data_dir)
    store = Store(settings.db_path)
    agent = Agent(settings, data, Toolbox(data, SopIndex(settings.data_dir / "sops"), store), store, llm)
    locks: dict[str, threading.Lock] = defaultdict(threading.Lock)

    def warm_up() -> None:
        for _ in range(60):
            try:
                agent.warm_up()
                log.info("model %s is loaded", settings.model)
                return
            except LLMError as error:
                log.warning("waiting for the model: %s", error)
                time.sleep(5)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        threading.Thread(target=warm_up, daemon=True).start()
        yield

    app = FastAPI(title="GIFT City Ops Assistant", lifespan=lifespan)

    @app.post("/chat", response_model=ChatResponse)
    def chat(request: ChatRequest):
        started = time.perf_counter()
        with locks[request.session_id]:  # two messages in one session run one after the other
            try:
                result = agent.run(request.session_id, request.message)
            except LLMError as error:
                raise HTTPException(503, f"The local model is not available. {error}") from error
        log.info("session=%s steps=%d tools=%s grounding=%s %.1fs", request.session_id, result.steps,
                 [c["name"] for c in result.tool_calls], result.grounding, time.perf_counter() - started)
        return {"session_id": request.session_id, **vars(result)}

    @app.get("/work-orders")
    def work_orders():
        return {"work_orders": store.list_work_orders()}

    @app.get("/health")
    def health(response: Response):
        state = llm.status()
        if not state["model_loaded"]:
            response.status_code = 503
        return {"status": "ok" if state["model_loaded"] else "loading", "model": settings.model, **state}

    return app
