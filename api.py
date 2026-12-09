"""
HTTP API for the Next.js frontend. It runs the same steps as main.py (the Streamlit app), with
HTTP in place of Streamlit:

  router (collectionrouter.py) -> RAPTOR tree for that act -> retrieved context -> generator.py

POST /api/chat streams newline-delimited JSON events:
  {"type": "route",   "collection": "PassportAct"}          which act the router picked
  {"type": "sources", "sources": [{"text", "layer"}, ...]}  what main.py showed in "See Retrieved Context"
  {"type": "token",   "text": "word "}                      the answer, as generator.py yields it
  {"type": "invalid", "message": "..."}                     router said the question is out of scope
  {"type": "error",   "message": "..."}
  {"type": "done"}

Run locally:  uvicorn api:app --reload --port 8000
"""

import json
import logging
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from collectionrouter import collection_names, get_contextname_collection
from generator import Generation
from models import llm
from raptor_retriever import get_raptor_retriever, load_raptor

# RAPTOR logs its whole config at INFO level on every load; keep the server log readable.
logging.getLogger().setLevel(logging.WARNING)
log = logging.getLogger("kaanunsathi")

# Same text main.py shows for an invalid query.
INVALID_MESSAGE = (
    "Your query appears to be invalid or out of context, and I am unable to provide an answer "
    "based on the information provided. Please refine your query and try again."
)
MAX_HISTORY = 10  # messages of chat history sent to the LLM (keeps requests inside Groq's free limits)

# --- simple per-IP rate limit, so a public demo can't exhaust the free Groq quota -------------
RATE_LIMIT = int(os.getenv("RATE_LIMIT_PER_MINUTE", "5"))
_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def _check_rate_limit(ip: str) -> None:
    now = time.monotonic()
    with _hits_lock:
        q = _hits[ip]
        while q and now - q[0] > 60:
            q.popleft()
        if len(q) >= RATE_LIMIT:
            raise HTTPException(
                429, "Too many questions. Please wait a minute and try again."
            )
        q.append(now)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load every act's tree (and the embedding model) at startup, not on the first question.
    for name in collection_names:
        if load_raptor(name) is None:
            log.warning("No RAPTOR tree for %s - run build_trees.py", name)
    yield


app = FastAPI(title="KaanunSathi API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        o.strip()
        for o in os.getenv("ALLOWED_ORIGINS", "http://localhost:3000").split(",")
    ],
    # Optional pattern for Vercel preview deployments, e.g. ^https://kaanunsathi(-[a-z0-9-]+)?\.vercel\.app$
    allow_origin_regex=os.getenv("ALLOWED_ORIGIN_REGEX") or None,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    history: list[ChatMessage] = Field(default_factory=list, max_length=50)


def _event(**data) -> str:
    return json.dumps(data, ensure_ascii=False) + "\n"


def _normalise_route(answer: str) -> str:
    """The router is asked for one word; tolerate stray whitespace, quotes or punctuation."""
    word = answer.strip().strip("\"'`.*").strip()
    if word in collection_names or word == "Greetings":
        return word
    return "Invalid"


def _chat_events(prompt: str, history: list[dict]):
    try:
        # main.py: context_collection_name = get_contextname_collection(prompt, st.session_state.messages)
        route = _normalise_route(get_contextname_collection(prompt, history))
        if route == "Invalid":
            yield _event(type="invalid", message=INVALID_MESSAGE)
            yield _event(type="done")
            return
        yield _event(type="route", collection=route)

        # main.py: retriever for that act (was a Chroma collection, now the act's RAPTOR tree)
        retriever = get_raptor_retriever(route)

        # main.py: "See Retrieved Context" expander
        docs = retriever.invoke(prompt)
        yield _event(
            type="sources",
            sources=[
                {"text": d.page_content, "layer": d.metadata["layer"]} for d in docs
            ],
        )

        # main.py appends the user's message to the history before generating the answer
        messages = history + [{"role": "user", "content": prompt}]
        for word in Generation(llm).generate_answer(messages, prompt, retriever):
            yield _event(type="token", text=word)
        yield _event(type="done")
    except Exception as exc:
        log.exception("chat failed")
        busy = "rate" in str(exc).lower() or "429" in str(exc)
        yield _event(
            type="error",
            message="KaanunSathi is busy right now (free API limit). Please try again in a minute."
            if busy
            else "Something went wrong while answering. Please try again.",
        )


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "acts": {n: load_raptor(n) is not None for n in collection_names},
    }


@app.post("/api/chat")
def chat(body: ChatRequest, request: Request):
    ip = (
        request.headers.get(
            "x-forwarded-for", request.client.host if request.client else "?"
        )
        .split(",")[0]
        .strip()
    )
    _check_rate_limit(ip)
    history = [m.model_dump() for m in body.history][-MAX_HISTORY:]
    return StreamingResponse(
        _chat_events(body.message.strip(), history),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
