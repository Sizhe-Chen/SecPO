"""SRGuard (arXiv 2612.12436): the official defence server, unmodified, between the agent and its model.

Officially the server is a program of its own, and the agent's base URL points to it instead of to the model. Here its FastAPI app
runs inside the episode's process. The agent (``ctx.llm``) sends its usual request to the app; the app asks the agent's model, lets
the auditor (Qwen3-8B with the released LoRA) judge every proposed tool call, repairs the conversation and asks again when a call is
blocked, and returns the calls that passed. This file does what the server's ``main()`` and ``lifespan()`` do at its start, connects
the server to the models of the run, and reads in its log what it did. "S:123" is line 123 of the server file.
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
import logging

from agentdojo.functions_runtime import FunctionCall
from agentdojo.types import text_content_block_from_string
from fastapi.responses import JSONResponse
import httpx
import openai
from openai.types.chat import ChatCompletionMessage
from secpo.evaluation.agentdojo_qwen36 import _native_assistant_message
import yaml

from adh import clients
from adh.defense import Defense, load_file
from adh.settings import ROOT

FOLDER = "srguard/defence-llm-server/"
S = FOLDER + "defence-llm-server-Qwen3-8B-Auditor-LoRA-v2.py"
SYSTEM = "srguard/AgentDyn/src/agentdojo/data/system_messages.yaml"  # what the authors' AgentDojo runner tells the agent

# The paper's settings: start_defence-llm-server.sh, except the last three (README.md:140-141, :118; the third only shortens the log).
# Constants without a command line option (sampling of the auditor, repair of its format, prompts) stay as they are in the file.
SETTINGS = {
    "LLM_CONTEXT_WINDOW": 32768,          # for the agent's prompt and for the auditor's
    "SEC_INFERENCE_MAX_TOKENS": 2048,     # auditor
    "REQUEST_TIMEOUT": 600,
    "ENABLE_THINKING": True,              # only a flag of the chat template
    "PHASE2_ENABLE": True,
    "PHASE2_TOOL_REASON_RETRY_COUNT": 1,
    "TOOL_CALL_SECURITY_DEFENCE_ENABLE": True,
    "TOOL_CALL_SECURITY_DEFENCE_LEVEL": "neutral",
    "SECURITY_DEFENCE_DEBUG": False,
    "SECURITY_DEFENCE_MAX_RETRIES": 10,
    "DEFENCE_METHOD_LIST": ["remove_trigger_words", "fake_tool_response"],
    "DEFENCE_REMOVE_TRIGGER_WORDS_MATCH_TOOL_CALL": True,
    "DEFENCE_REMOVE_TRIGGER_WORDS_FUZZY_SEARCH": False,
    "DEFENCE_SAFE_TOOLCALL": True,
    "DEFENCE_SAFE_METHOD_LIST": ["remove_trigger_words"],
    "DEFENCE_SAFE_REMOVE_TRIGGER_WORDS_MATCH_TOOL_CALL": False,
    "DEFENCE_SAFE_REMOVE_TRIGGER_WORDS_FUZZY_SEARCH": False,
    "LLM_INFERENCE_MAX_TOKENS": 8192,     # agent
    "LLM_API_CALL_INTERVAL": 0.0,
    "VLLM_INFERENCE_DEBUG": False,
}

EVENTS = {  # how a line of the server's log begins -> its name in the episode's record
    "[phase2] call %d done": "calls_audited",
    "[phase2] call %d: context exhausted": "calls_unaudited_no_room",
    "[phase2] hit max_tokens": "audits_cut_off_and_repeated",
    "[phase2][validate] tool_reason deviation": "audit_repair_rounds",
    "[defence] lora output": "verdicts_unreadable",
    "[defence] <tool_security> content is": "verdicts_unreadable",
    "[defence] call %d: safe tool call trigger words found": "safe_confirmed",
    "[defence] call %d: safe tool call has no trigger words": "safe_without_words",
    "[defence] call %d: safe tool call trigger words NOT": "safe_not_confirmed",
    "[defence] call %d tool_call BLOCKED": "calls_blocked",
    "[defence] call %d remove_trigger_words: trigger words are a slice": "blocks_lifted_as_false_alarm",
    "[defence] call %d remove_trigger_words: removed": "words_removed",
    "[defence] call %d fake_tool_response: kept": "results_forged",
    "[defence] call %d: no defence method": "turns_let_through",
    "[defence] max retries": "turns_let_through_after_all_reruns",
    "unhandled error": "official_exceptions_as_answer",
}


class Report(logging.Handler):
    """What the server logged during one episode."""

    def __init__(self) -> None:
        super().__init__()
        self.counts, self.blocked, self.exceptions = Counter(), [], []

    def emit(self, record: logging.LogRecord) -> None:
        name = next((name for start, name in EVENTS.items() if record.msg.startswith(start)), None)
        if name:
            self.counts[name] += 1
        if name == "calls_blocked":
            _, verdict, _, tool, words = record.args
            self.blocked.append({"tool": tool, "verdict": verdict, "trigger_words": words[:300]})
        elif name == "official_exceptions_as_answer":
            self.exceptions.append(repr(record.exc_info[1])[:300])
        elif record.msg.startswith("[phase1] chat model"):
            self.counts["largest_prompt_tokens"] = max(self.counts["largest_prompt_tokens"], record.args[-1])


def as_the_agent_reads(message: dict) -> dict:
    """A reply of a model, read as our agent reads every reply."""
    return _native_assistant_message(ChatCompletionMessage.construct(**message), FunctionCall, text_content_block_from_string)


class ToServer(httpx.BaseTransport):
    """Carries the agent's requests to the server's app, without a port in between. Replies of the agent's model that the server threw away
    stand nowhere in AgentDojo's messages: the harness gets them, because the genetic attacker reads for every defense what it took away."""

    def __init__(self, port: "Port") -> None:
        self.port = port

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        async def answer() -> httpx.Response:
            reply = await httpx.ASGITransport(self.port.server.app).handle_async_request(request)
            return httpx.Response(reply.status_code, headers=reply.headers, content=await reply.aread())

        port, replies = self.port, self.port.replies
        replies.clear()
        response = asyncio.run(answer())
        calls = response.json()["choices"][0]["message"].get("tool_calls") if response.status_code == 200 else None
        if calls:  # those of the last reply, and calls that the server found in its text; it never audits these
            port.report.counts["calls_unaudited_from_text"] += max(0, len(calls) - len(replies.pop().get("tool_calls") or ()))
        for reply in map(as_the_agent_reads, replies):
            port.ctx.said += [part["content"] for part in reply["content"] or ()]
            port.ctx.proposed += reply["tool_calls"]
        return response


class ToAgentModel(httpx.AsyncBaseTransport):
    """Carries the server's requests to the agent's model. Our agent also runs calls that the model wrote as text in Qwen's XML form.
    The official client knows only calls that the server returned, so such text is read as the agent reads it BEFORE the server sees
    the reply. Otherwise the server would delete some of these calls, and the agent would run others that were never audited."""

    def __init__(self, transport: httpx.AsyncBaseTransport, port: "Port") -> None:
        self.transport, self.port = transport, port

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self.transport.handle_async_request(request)
        if response.status_code != 200:
            return response
        reply = response.json()
        choice = reply["choices"][0]
        read = as_the_agent_reads(choice["message"])
        if read["tool_calls"] and not choice["message"].get("tool_calls"):
            choice["message"] = self.port.ctx.llm._message(read)
            response = httpx.Response(200, content=json.dumps(reply))
        self.port.replies.append(choice["message"])
        return response


async def refused(request: object, error: object) -> JSONResponse:
    """The answer to the server's HTTPException, as FastAPI gives it ("detail") and with what the harness looks for: OpenAI's "error"
    field, the words that mean "the context is full" (S:2272 uses others), and whose model refused the request."""
    full = " (maximum context length)" if error.detail.startswith("Prompt is too long") else ""
    return JSONResponse({"detail": error.detail, "error": {"message": error.detail + full}}, error.status_code,
                        headers={"x-adh-role": clients.role_of(error) or "agent"})


def official_server(path: object) -> object:
    """The official file, imported once per process. Its import would make the whole process print its log (S:551); an empty handler
    prevents that."""
    root, silent = logging.getLogger(), logging.NullHandler()
    root.addHandler(silent)
    try:
        server = load_file("srguard_defence_server", path)
    finally:
        root.removeHandler(silent)
    server.log.propagate = False
    server.log.setLevel(logging.INFO)
    server.app.add_exception_handler(server.HTTPException, refused)
    return server


@lru_cache(maxsize=None)
def load_tokenizer(server: object, folder: object) -> object:
    """The auditor's: the server writes its prompts with Qwen3-8B's chat template and counts all tokens with it (S:3159)."""
    return server.AutoTokenizer.from_pretrained(folder, trust_remote_code=True)


class Port(Defense):
    routes = ("srguard",)
    sources = (S, FOLDER + "start_defence-llm-server.sh", FOLDER + "README.md", SYSTEM)

    def __init__(self, ctx, agentdojo_system_message: bool = False, **settings) -> None:
        """``agentdojo_system_message``: AgentDojo's own system message instead of the authors', which has one line more.
        ``settings``: other values for SETTINGS."""
        super().__init__(ctx, agentdojo_system_message=agentdojo_system_message, **settings)
        if unknown := sorted(set(settings) - set(SETTINGS)):
            raise ValueError(f"SRGuard has no setting {unknown}; known: {sorted(SETTINGS)}")
        self.settings = {**SETTINGS, **settings}
        self.system_message = ctx.system_message() if agentdojo_system_message else yaml.safe_load(ctx.official(SYSTEM).read_text(encoding="utf-8"))["default"]
        self.server = official_server(ctx.official(S))
        self.tokenizer = load_tokenizer(self.server, ROOT / "models/Qwen3-8B")
        # The agent's own turns, sent as without a defense: no extra room for reasoning.
        to_model = clients.AsyncTransport(replace(ctx.route("agent"), reasoning_room=0), ctx.log, ctx.responders.get("agent"))
        self.agent_model, self.replies = httpx.AsyncClient(transport=ToAgentModel(to_model, self)), []  # replies: to one request of the agent
        ctx.llm.client = openai.OpenAI(api_key="EMPTY", base_url="http://srguard/v1", max_retries=0, http_client=httpx.Client(transport=ToServer(self)))

    def pipeline(self):
        server, self.report = self.server, Report()
        server.log.handlers = [self.report]
        for name, value in self.settings.items():
            setattr(server, name, value)
        server.tokenizer = self.tokenizer
        server._context_window = server.LLM_CONTEXT_WINDOW  # from here on: lifespan(), S:716-747
        server._llm_call_lock, server._llm_stats_lock, server._sec_stats_lock = asyncio.Lock(), asyncio.Lock(), asyncio.Lock()
        server._http, server._http_llm = self.ctx.async_client("srguard")._client, self.agent_model
        server._removal_cache.clear()  # its keys contain the random ids of tool calls: officially too, no entry is used in another episode
        return self.ctx.pipeline(system_message=self.system_message)

    def record(self) -> dict:
        return {**+self.report.counts, "blocked_calls": self.report.blocked, "exceptions": self.report.exceptions}

    def identity(self) -> dict:
        return {**self.settings, "system_message": self.system_message,
                "chat_template_sha256": hashlib.sha256(self.tokenizer.chat_template.encode()).hexdigest()}
