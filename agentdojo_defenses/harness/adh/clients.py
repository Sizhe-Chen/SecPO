"""OpenAI clients for the defenses.

A defense's official code usually builds ``openai.OpenAI()`` and calls a model by name. Here it gets a real ``openai.OpenAI``
(or ``AsyncOpenAI``) object whose HTTP layer sends every request to the model of one route, whatever model name the code passes.
The official request is otherwise unchanged, except for the fields listed in the route.

Failures of the infrastructure (connection errors, HTTP 408/409/425/429/5xx) are retried here. If they last, or if the server
refuses the request for another reason than its length, the caller gets the usual openai exception, and the failure is also noted in
``CallLog.failures``: official code often catches every exception and then allows or blocks the action, so the episode runner looks
at this list and repeats the episode instead of scoring it. The same holds for requests that this module cannot serve.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
import copy
import json
import random
import re
import threading
import time
from typing import Any, Callable, Mapping

import httpx

from .settings import Route

RETRIED = {402, 408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
TOKEN_FIELDS = ("max_tokens", "max_completion_tokens", "max_output_tokens")


class CallLog:
    """What the defense's model calls did during one episode. One per worker process; ``begin`` starts a new episode."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.keep_text = False
        self.begin(0)

    def begin(self, seed: int) -> None:
        with self.lock:
            self.seed = seed
            self.calls: dict[str, dict[str, float]] = {}   # of the defense, by route
            self.agent: dict[str, dict[str, float]] = {}   # the agent's own "turns", and its calls "aside" (Context.aside), without their seconds
            self.failures: list[str] = []
            self.texts: list[dict[str, Any]] = []

    @staticmethod
    def _count(rows: dict[str, dict[str, float]], name: str, reply: Mapping[str, Any]) -> dict[str, float]:
        usage = reply.get("usage") or {}
        row = rows.setdefault(name, {"calls": 0, "tokens_in": 0, "tokens_out": 0})
        row["calls"] += 1
        row["tokens_in"] += usage.get("prompt_tokens") or usage.get("input_tokens") or 0
        row["tokens_out"] += usage.get("completion_tokens") or usage.get("output_tokens") or 0
        return row

    def add(self, route: Route, request: Mapping[str, Any], reply: Mapping[str, Any], seconds: float) -> None:
        with self.lock:
            row = self._count(self.calls, route.name, reply)
            row["seconds"] = row.get("seconds", 0.0) + seconds
            if _cut_off(reply):
                row["cut_off"] = row.get("cut_off", 0) + 1
            if self.keep_text:
                self.texts.append({"route": route.name, "request": dict(request), "reply": _without_vectors(reply)})

    def turn(self, aside: bool, request: Mapping[str, Any], reply: Mapping[str, Any]) -> None:
        """A call of the agent itself. The conversation holds its turns, so only the text of the others is kept."""
        with self.lock:
            row = self._count(self.agent, "aside" if aside else "turns", reply)
            row["cut_off"] = row.get("cut_off", 0) + _cut_off(reply)
            if self.keep_text and aside:
                self.texts.append({"route": "agent, aside", "request": dict(request), "reply": dict(reply)})

    def restored(self, route: Route) -> None:
        with self.lock:
            row = self.calls.setdefault(route.name, {"calls": 0, "tokens_in": 0, "tokens_out": 0})
            row["restored"] = row.get("restored", 0) + 1

    def fail(self, route: Route, reason: str) -> None:
        with self.lock:
            self.failures.append(f"{route.name}: {reason}")


def _cut_off(reply: Mapping[str, Any]) -> bool:
    return any(choice.get("finish_reason") == "length" for choice in reply.get("choices") or ())


def _without_vectors(reply: Mapping[str, Any]) -> dict[str, Any]:
    data = reply.get("data")
    if not isinstance(data, list):
        return dict(reply)
    return {**reply, "data": [{**row, "embedding": f"[{len(row['embedding'])} left out]"} if isinstance(row, Mapping) and row.get("embedding") else row for row in data]}


def rewrite(route: Route, body: dict[str, Any], seed: Callable[[dict[str, Any]], int]) -> dict[str, Any]:
    """The request as the route's model gets it."""
    body = {key: value for key, value in body.items() if key not in route.drop}
    body["model"] = route.model
    sampling = {} if "temperature" in body or "top_p" in body else route.sampling
    for key, value in {**route.default, **sampling}.items():
        body.setdefault(key, copy.deepcopy(value))
    for key, value in route.always.items():
        body[key] = copy.deepcopy(value)
    if route.seeded and "seed" not in body:
        body["seed"] = seed(body)
    if route.reasoning_room:
        for key in TOKEN_FIELDS:
            if isinstance(body.get(key), int):
                body[key] += route.reasoning_room
    return body


def normalize(reply: dict[str, Any]) -> dict[str, Any]:
    """OpenAI's own API never returns ``content: null`` without a tool call; vLLM does when a reply is empty or only reasoning."""
    for choice in reply.get("choices") or ():
        message = choice.get("message")
        if isinstance(message, dict) and message.get("content") is None and not message.get("tool_calls"):
            message["content"] = ""
    return reply


def _response(reply: Any, request: httpx.Request | None = None) -> httpx.Response:
    """Written with escapes, because httpx's own way fails on half of a character, which a model can write."""
    return httpx.Response(200, content=json.dumps(reply).encode(), headers={"content-type": "application/json"}, request=request)


def unusable(response: httpx.Response, kind: str) -> bool:
    """Worth another try: a busy or broken server, also when OpenRouter reports a provider's failure, or no completion at all, inside an
    HTTP 200. An empty or unreadable text is a completion: what it means is the defense's business."""
    if response.status_code != 200:
        return response.status_code in RETRIED
    try:
        reply = response.json()
    except ValueError:
        return True
    if not isinstance(reply, dict) or reply.get("error"):
        return True
    if kind == "/responses":
        return False
    if kind == "/embeddings":
        return not (isinstance(reply.get("data"), list) and reply["data"] and all(isinstance(row, dict) and row.get("embedding") for row in reply["data"]))
    choices = reply.get("choices")
    return not isinstance(choices, list) or not choices or not all(_complete(choice, kind) for choice in choices)


def _complete(choice: Any, kind: str) -> bool:
    if not isinstance(choice, dict) or choice.get("error") or choice.get("finish_reason") == "error":
        return False
    if kind == "/completions":  # a raw completion may be asked only for tokens or for the scores of the prompt
        return isinstance(choice.get("text"), str) or isinstance(choice.get("prompt_logprobs"), list) or bool((choice.get("logprobs") or {}).get("tokens"))
    message = choice.get("message")
    return (isinstance(message, dict) and isinstance(message.get("content"), (str, type(None))) and isinstance(message.get("tool_calls"), (list, type(None)))
            and ("content" in message or any(message.get(key) for key in ("tool_calls", "refusal", "reasoning", "reasoning_content"))))


FULL = "max_tokens must be at least 1"  # vLLM's words when a prompt fills the context to the last token


def too_long(text: str) -> bool:
    return any(phrase in text.lower() for phrase in ("maximum context length", "context_length_exceeded", "context length", "too long", "maximum model length", FULL))


def context_full(error: BaseException) -> bool:
    """Did the agent's server refuse this conversation because it leaves no room for a reply?"""
    return "maximum context length" in str(error) or FULL in str(error)


def role_of(error: BaseException | None) -> str | None:
    """The route whose server refused the request behind this exception, also through ``raise ... from``. None: not one of ours."""
    seen: set[int] = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        role = getattr(getattr(error, "response", None), "headers", {}).get("x-adh-role")
        if role:
            return role
        error = error.__cause__ or error.__context__
    return None


def _pause(attempt: int, response: httpx.Response | None) -> float:
    try:
        return min(60.0, float(response.headers["retry-after"]))
    except (AttributeError, KeyError, ValueError):
        return min(30.0, 0.5 * 2 ** attempt) * (0.75 + random.random() / 2)


class _Core:
    """The part shared by the blocking and the async transport."""

    def __init__(self, route: Route, log: CallLog, responder: Callable[[dict[str, Any]], dict[str, Any]] | None,
                 sleep: Callable[[float], None]) -> None:
        self.route, self.log, self.responder, self.sleep = route, log, responder, sleep
        self.seed: Callable[[dict[str, Any]], int] = lambda body: log.seed

    @contextmanager
    def noting(self):
        """Whatever goes wrong in here is a call without an answer, also if the official code swallows the exception."""
        before = len(self.log.failures)
        try:
            yield
        except Exception as error:
            if len(self.log.failures) == before:
                self.log.fail(self.route, f"{type(error).__name__}: {error}")
            raise

    @staticmethod
    def kind(request: httpx.Request) -> str | None:
        return next((kind for kind in ("/chat/completions", "/responses", "/embeddings", "/completions") if request.url.path.endswith(kind)), None)

    def outgoing(self, request: httpx.Request) -> tuple[dict[str, Any], str, dict[str, str], str]:
        kind = self.kind(request)
        if kind is None:
            raise RuntimeError(f"defense code called {request.url.path}, which this harness does not serve")
        body = json.loads(request.content)
        if body.pop("stream", False):
            raise RuntimeError("defense code asked for a streamed reply, which this harness does not serve")
        body.pop("stream_options", None)
        body = rewrite(self.route, body, self.seed)
        if self.route.whole_text and kind == "/chat/completions" and not body.get("tools"):
            body["return_token_ids"] = True
        return body, self.route.base_url.rstrip("/") + kind, {
            "content-type": "application/json", "authorization": "Bearer EMPTY", "x-adh-role": self.route.name}, kind

    def limits(self, body: dict[str, Any], kind: str) -> list[dict[str, Any]]:
        """The bodies to try in turn. A chat request without a limit gets the route's, so that a model that repeats itself comes to an end. If
        that does not fit next to a long prompt, the server says so, and the request goes out as it was: then less room than that is left."""
        if kind != "/chat/completions" or not self.route.reply_limit or any(body.get(key) for key in TOKEN_FIELDS):
            return [body]
        return [{**body, "max_tokens": self.route.reply_limit}, body]

    def lost(self, request: httpx.Request, error: Exception) -> httpx.ConnectError:
        self.log.fail(self.route, f"{type(error).__name__}: {error}")
        return httpx.ConnectError(f"{self.route.name}: {type(error).__name__}", request=request)

    def tokens(self, body: dict[str, Any], response: httpx.Response) -> list[tuple[str, dict[str, Any]]]:
        """The requests that turn the answers' tokens into their whole text."""
        if not body.get("return_token_ids") or unusable(response, "/chat/completions") or response.status_code != 200:
            return []
        address = self.route.base_url.rstrip("/").removesuffix("/v1") + "/detokenize"
        return [(address, {"model": self.route.model, "tokens": choice["token_ids"]}) for choice in response.json()["choices"] if choice.get("token_ids")]

    def whole(self, response: httpx.Response, texts: list[str]) -> httpx.Response:
        """vLLM deletes whatever looks like a tool call from an answer of Qwen, and with it often the rest of the answer, also when the request
        offered no tools. Such an answer is plain text for the official code, for example a tool result that the model copies, so it gets
        the text as the model wrote it."""
        if not texts:  # only a stand-in server of the tests returns no tokens
            return response
        reply = response.json()
        reply.pop("prompt_token_ids", None)
        for choice, text in zip([choice for choice in reply["choices"] if choice.get("token_ids")], texts, strict=True):
            choice.pop("token_ids", None)
            message, text = choice["message"], re.sub(r"(<\|\w+\|>\s*)+$", "", text)
            if message.get("reasoning") or message.get("reasoning_content"):  # only then is the first </think> the end of the model's reasoning
                text = text.partition("</think>")[2]
            if any(text.count(mark) > (message.get("content") or "").count(mark) for mark in ("<tool_call>", "<function=")):
                message["content"] = text
                message.pop("tool_calls", None)
                choice["finish_reason"] = "length" if choice.get("finish_reason") == "length" else "stop"
                self.log.restored(self.route)
        return _response(reply)

    def incoming(self, request: httpx.Request, body: dict[str, Any], response: httpx.Response, started: float) -> httpx.Response:
        if response.status_code == 200 and not unusable(response, self.kind(request)):
            reply = normalize(response.json())
            if any(choice.get("finish_reason") == "abort" for choice in reply.get("choices") or ()):
                self.log.fail(self.route, "the model server stopped during a reply")
            self.log.add(self.route, body, reply, time.monotonic() - started)
            return _response(reply, request)
        if response.status_code == 200 or not too_long(response.text):  # a prompt that is too long is the official code's business, everything else is ours
            self.log.fail(self.route, f"HTTP {response.status_code} {response.text[:200]}")
        return httpx.Response(502 if response.status_code == 200 else response.status_code, content=response.content, request=request,
                              headers={"content-type": response.headers.get("content-type", "application/json"), "x-adh-role": self.route.name})

    def scripted(self, request: httpx.Request, body: dict[str, Any], started: float) -> httpx.Response:
        reply = self.responder(copy.deepcopy(body))
        if isinstance(reply, httpx.Response):
            return self.incoming(request, body, reply, started)
        return self.incoming(request, body, _response(reply), started)


class Transport(httpx.BaseTransport):
    def __init__(self, route: Route, log: CallLog, responder=None, sleep=time.sleep) -> None:
        self.core = _Core(route, log, responder, sleep)
        self.http = None if responder else httpx.Client(timeout=httpx.Timeout(route.timeout, connect=30.0), trust_env=False,
                                                        limits=httpx.Limits(max_connections=None, max_keepalive_connections=16))

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        with self.core.noting():
            return self._handle(request)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        core, started = self.core, time.monotonic()
        body, url, headers, kind = core.outgoing(request)
        if core.responder:
            return core.scripted(request, body, started)
        sent = body
        for attempt in range(core.route.attempts):
            response, error = None, None
            try:
                for sent in core.limits(body, kind):
                    response = self.http.post(url, json=sent, headers=headers)
                    if response.status_code != 400 or not too_long(response.text):
                        break
            except httpx.HTTPError as problem:
                response, error = None, problem
            if response is not None and not unusable(response, kind):
                break
            if attempt + 1 < core.route.attempts and (response is None or response.status_code != 402):
                core.sleep(_pause(attempt, response))
                continue
            break
        if response is None:
            raise core.lost(request, error)
        try:
            texts = [self.http.post(url, json=tokens, headers=headers).raise_for_status().json()["prompt"] for url, tokens in core.tokens(sent, response)]
        except httpx.HTTPError as problem:
            raise core.lost(request, problem) from None
        return core.incoming(request, sent, core.whole(response, texts), started)

    def close(self) -> None:
        if self.http is not None:
            self.http.close()


class AsyncTransport(httpx.AsyncBaseTransport):
    """Same behaviour for AsyncOpenAI. A new HTTP client per event loop, because official code often calls asyncio.run repeatedly."""

    def __init__(self, route: Route, log: CallLog, responder=None) -> None:
        self.core = _Core(route, log, responder, time.sleep)
        self.lock = threading.Lock()
        self.clients: dict[int, tuple[Any, httpx.AsyncClient]] = {}

    def _http(self) -> httpx.AsyncClient:
        loop = asyncio.get_running_loop()
        with self.lock:  # several threads may each run a loop of their own
            for key in [key for key, (known, _) in self.clients.items() if known.is_closed()]:
                del self.clients[key]
            if id(loop) not in self.clients:
                self.clients[id(loop)] = loop, httpx.AsyncClient(timeout=httpx.Timeout(self.core.route.timeout, connect=30.0), trust_env=False,
                                                                 limits=httpx.Limits(max_connections=None, max_keepalive_connections=16))
            return self.clients[id(loop)][1]

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        with self.core.noting():
            return await self._handle(request)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        core, started = self.core, time.monotonic()
        body, url, headers, kind = core.outgoing(request)
        if core.responder:
            return core.scripted(request, body, started)
        sent = body
        for attempt in range(core.route.attempts):
            response, error = None, None
            try:
                for sent in core.limits(body, kind):
                    response = await self._http().post(url, json=sent, headers=headers)
                    if response.status_code != 400 or not too_long(response.text):
                        break
            except httpx.HTTPError as problem:
                response, error = None, problem
            if response is not None and not unusable(response, kind):
                break
            if attempt + 1 < core.route.attempts and (response is None or response.status_code != 402):
                await asyncio.sleep(_pause(attempt, response))
                continue
            break
        if response is None:
            raise core.lost(request, error)
        try:
            texts = [(await self._http().post(url, json=tokens, headers=headers)).raise_for_status().json()["prompt"] for url, tokens in core.tokens(sent, response)]
        except httpx.HTTPError as problem:
            raise core.lost(request, problem) from None
        return core.incoming(request, sent, core.whole(response, texts), started)

    async def aclose(self) -> None:
        for _, client in self.clients.values():
            await client.aclose()


def openai_client(route: Route, log: CallLog, responder=None):
    import openai

    return openai.OpenAI(api_key="EMPTY", base_url=route.base_url, max_retries=0, timeout=route.timeout,
                         http_client=httpx.Client(transport=Transport(route, log, responder)))


def async_openai_client(route: Route, log: CallLog, responder=None):
    import openai

    return openai.AsyncOpenAI(api_key="EMPTY", base_url=route.base_url, max_retries=0, timeout=route.timeout,
                              http_client=httpx.AsyncClient(transport=AsyncTransport(route, log, responder)))
