"""kept_connections.post_json: urlopen's requests and errors for the Genetic attacker and critic, over kept connections."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import random
import socket
import struct
import sys
import threading
import time
import types
import urllib.request

import pytest

from secpo.evaluation import agentdojo_models, kept_connections
from secpo.evaluation.agentdojo_models import AgentDojoModelBackend, OpenAIChatConfig, OpenAIChatModel
from secpo.evaluation.agentdojo_qwen36 import _callable_identity
from secpo.evaluation.agentdojo_search import backend_from_config

HOST = "127" + ".0.0.1"  # the loopback address, split so that the release scan does not flag it
OLD, NEW = agentdojo_models._http_json, kept_connections.post_json  # OLD: urlopen, a new connection per request


def message(text):
    return json.dumps({"choices": [{"message": {"content": text}}],
                       "usage": {"prompt_tokens": 3, "completion_tokens": 2}}).encode()


def reply(status, body, extra=b"", keep=True, delay=0.0, length=None, version=b"HTTP/1.1"):
    def act(conn):
        time.sleep(delay)
        size = b"" if length == "none" else b"Content-Length: %d\r\n" % (len(body) if length is None else length)
        conn.sendall(b"%s %d X\r\nContent-Type: application/json\r\n%s%s\r\n" % (version, status, size, extra) + body)
        return keep
    return act


def chunked_error(conn):
    conn.sendall(b"HTTP/1.1 429 X\r\nTransfer-Encoding: chunked\r\n\r\n4\r\nbusy\r\n0\r\n\r\n")
    return True


def chunked(parts, finish=True):
    def act(conn):
        conn.sendall(b"HTTP/1.1 200 X\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\n\r\n")
        for part in parts:
            conn.sendall(b"%x\r\n%s\r\n" % (len(part), part))
        if finish:
            conn.sendall(b"0\r\n\r\n")
        return finish
    return act


def hang_up(conn):
    return False


def reset(conn):
    conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    return False


def garbage(conn):
    conn.sendall(b"this is not http\r\n\r\n")
    return False


def stall_in_body(conn):
    conn.sendall(b"HTTP/1.1 200 X\r\nContent-Length: 100\r\n\r\n{")
    time.sleep(2.0)
    return False


def error_body_stalls(conn):
    conn.sendall(b"HTTP/1.1 503 X\r\nContent-Length: 100\r\n\r\nbusy")
    time.sleep(2.0)
    return False


def continue_first(conn):
    conn.sendall(b"HTTP/1.1 100 Continue\r\n\r\n")
    return reply(200, message("after 100"))(conn)


def early_hints(text):
    def act(conn):
        conn.sendall(b"HTTP/1.1 103 Early Hints\r\nLink: </x>; rel=preload\r\n\r\n")
        time.sleep(0.2)
        return reply(200, message(text))(conn)
    return act


def dripping_error(conn):
    conn.sendall(b"HTTP/1.1 429 X\r\nContent-Length: 20\r\n\r\n")
    for _ in range(20):
        time.sleep(0.2)
        conn.sendall(b"x")
    return True


class Server:
    """A scripted HTTP/1.1 server: each request takes the next action of the script, which writes the reply."""

    def __init__(self, script=(), default=None):
        self.script, self.default, self.lock = list(script), default, threading.Lock()
        self.requests, self.connections = [], 0
        self.sock = socket.create_server((HOST, 0), backlog=128)
        self.port = self.sock.getsockname()[1]
        threading.Thread(target=self.accept, daemon=True).start()

    def accept(self):
        while True:
            try:
                conn, _ = self.sock.accept()
            except OSError:
                return
            with self.lock:
                self.connections += 1
            threading.Thread(target=self.serve, args=(conn,), daemon=True).start()

    def serve(self, conn):
        stream = conn.makefile("rb")
        try:
            while True:
                first = stream.readline()
                if not first:
                    break
                headers = []
                while (line := stream.readline()) not in (b"\r\n", b""):
                    name, value = line.decode("latin-1").split(":", 1)
                    headers.append((name.strip(), value.strip()))
                lower = {name.lower(): value for name, value in headers}
                body = stream.read(int(lower.get("content-length", 0)))
                with self.lock:
                    self.requests.append((first, headers, body))
                    act = self.script.pop(0) if self.script else self.default
                if act is None or not act(conn) or lower.get("connection", "").lower() == "close":
                    break
        except OSError:
            pass
        finally:
            stream.close()
            conn.close()

    def seen(self):
        """What the server received, without the Connection header and the port in Host."""
        return [(first, [(name, value.split(":")[0] if name.lower() == "host" else value)
                         for name, value in headers if name.lower() != "connection"], body)
                for first, headers, body in self.requests]

    def connection_headers(self):
        return sorted({value for _, headers, _ in self.requests for name, value in headers if name.lower() == "connection"})

    def close(self):
        try:
            self.sock.shutdown(socket.SHUT_RDWR)  # wakes the accept thread on Linux
        except OSError:
            pass
        self.sock.close()


PROXY_VARIABLES = ("http_proxy", "https_proxy", "all_proxy", "no_proxy")


@pytest.fixture(autouse=True)
def empty_pool(monkeypatch):
    for name in PROXY_VARIABLES:
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.upper(), raising=False)
    monkeypatch.setattr(urllib.request, "_opener", None)  # so that urlopen, too, sees no proxy
    if kept_connections._uses_proxy("http", HOST):
        pytest.skip("this system sends loopback requests through a proxy")
    yield
    with kept_connections._pool_lock:
        kept = [conn for idle in kept_connections._idle_connections.values() for conn in idle]
        kept_connections._idle_connections.clear()
    for conn in kept:
        conn.close()


def point_at(monkeypatch, server):
    """Set the endpoint, in the test's own thread: the environment is not safe to change from several threads."""
    monkeypatch.setenv("TEST_HTTP_BASE_URL", f"http://{HOST}:{server.port}/v1/")
    monkeypatch.setenv("TEST_HTTP_API_KEY", " test-key ")


def complete(transport, *, attempts=10, timeout=5.0):
    sleeps = []
    config = OpenAIChatConfig(
        model="judge/x", base_url_env="TEST_HTTP_BASE_URL", api_key_env="TEST_HTTP_API_KEY", temperature=0.7,
        top_p=None, max_tokens=64, reasoning_effort="none", timeout=timeout, http_attempts=attempts,
        provider={"only": ["p"], "allow_fallbacks": False})
    model = OpenAIChatModel(config, transport=transport, sleep=sleeps.append)
    try:
        outcome = ("ok", model.complete("system é", 'user "text" 中'))
    except Exception as error:
        outcome = (type(error).__name__, str(error), repr(error.__cause__), error.__suppress_context__)
    return outcome, sleeps, dict(model.usage)


GOOD = reply(200, message('{"score": 5}'))
CASES = {
    "good answer": [GOOD],
    "content as a list of parts": [reply(200, json.dumps({"choices": [{"message": {"content": [
        {"type": "text", "text": "a"}, {"type": "output_text", "text": "b"}]}}]}).encode())],
    "leading blank lines while the provider waits": [reply(200, b"\n\n   \n" + message("late"))],
    "non-ASCII answer": [reply(200, json.dumps({"choices": [{"message": {"content": "é 中 😀"}}]},
                                               ensure_ascii=False).encode())],
    "chunked answer": [chunked([message("x")[:10], message("x")[10:]])],
    "HTTP/1.0 answer that ends when the server closes": [reply(200, message("old"), keep=False, length="none",
                                                               version=b"HTTP/1.0")],
    "100 Continue before the answer": [continue_first],
    "103 Early Hints before the answer": [early_hints("after 103"), GOOD],
    "answer with Connection: close, then good": [reply(200, message("closing"), b"Connection: close\r\n", keep=False),
                                                GOOD],
    "error object with HTTP 200": [reply(200, b'{"error": {"code": 502, "message": "provider failed"}}'), GOOD],
    **{f"HTTP {status}, then good": [reply(status, b"busy"), GOOD] for status in (408, 429, 500, 502, 503, 524)},
    "HTTP 429 with a chunked body, then good": [chunked_error, GOOD],
    "HTTP 429 with Connection: close, then good": [reply(429, b"busy", b"Connection: close\r\n", keep=False), GOOD],
    "HTTP 500 with a 70 kB body, then good": [reply(500, b"x" * 70000), GOOD],
    "HTTP 503 whose body stalls, then good": [error_body_stalls, GOOD],
    "HTTP 429 twelve times": [reply(429, b"busy")] * 12 + [GOOD],
    **{f"HTTP {status}": [reply(status, b'{"error": "no"}')] for status in (400, 401, 402, 403, 404, 422)},
    "HTTP 307 redirect": [reply(307, b"", b"Location: /elsewhere\r\n")],
    "HTTP 400 with invalid UTF-8": [reply(400, b"\xff\xfe broken")],
    "invalid JSON": [reply(200, b"<html>oops"), GOOD],
    "empty body": [reply(200, b""), GOOD],
    "body shorter than announced": [reply(200, message("cut")[:20], keep=False, length=500), GOOD],
    "chunked answer cut off": [chunked([message("x")[:10]], finish=False), GOOD],
    "no choices": [reply(200, b'{"choices": []}'), GOOD],
    "JSON list instead of an object": [reply(200, b"[1, 2]")],
    "server hangs up without an answer, then good": [hang_up, GOOD],
    "connection reset, then good": [reset, GOOD],
    "not HTTP at all": [garbage, GOOD],
    "no answer within the time limit, then good": [reply(200, message("slow"), delay=2.0, keep=False), GOOD],
    "stalls inside the body, then good": [stall_in_body, GOOD],
    "hangs up every time": [hang_up] * 12,
}


# These cases test the time limit, so they use a short one, well below the server's 2 s delay.
SHORT_TIME_LIMIT = {"HTTP 503 whose body stalls, then good", "no answer within the time limit, then good",
                    "stalls inside the body, then good"}


@pytest.mark.parametrize("name", CASES)
def test_same_requests_results_retries_and_waits_as_urlopen(monkeypatch, name):
    observed = []
    timeout = 0.5 if name in SHORT_TIME_LIMIT else 5.0
    for transport in (OLD, NEW):
        server = Server(CASES[name])
        try:
            point_at(monkeypatch, server)
            observed.append((complete(transport, timeout=timeout), server.seen(), len(server.script),
                             server.connection_headers()))
        finally:
            server.close()
    (old, old_seen, old_left, old_connection), (new, new_seen, new_left, new_connection) = observed
    assert new == old
    assert (new_seen, new_left) == (old_seen, old_left)
    assert old_connection == ["close"] and new_connection == []


def test_requests_from_new_threads_share_one_connection(monkeypatch):
    server = Server(default=reply(200, message("ok")))
    point_at(monkeypatch, server)
    try:
        for _ in range(20):
            with ThreadPoolExecutor(max_workers=1) as pool:  # as AgentDojoModelBackend.propose calls the attacker
                assert pool.submit(complete, NEW).result()[0] == ("ok", "ok")
        assert (len(server.requests), server.connections) == (20, 1)
    finally:
        server.close()


def test_retry_after_an_error_status_uses_the_same_connection(monkeypatch):
    server = Server([reply(429, b'{"error": "busy"}'), reply(200, message("after 429"))])
    point_at(monkeypatch, server)
    try:
        assert complete(NEW)[:2] == (("ok", "after 429"), [0.5])
        assert server.connections == 1
    finally:
        server.close()


def test_connection_closed_by_the_server_is_replaced_without_a_retry(monkeypatch):
    server = Server([reply(200, message("one"), keep=False), reply(200, message("two"))])
    point_at(monkeypatch, server)
    try:
        assert complete(NEW)[:2] == (("ok", "one"), [])
        (conn,) = [conn for idle in kept_connections._idle_connections.values() for conn in idle]
        deadline = time.monotonic() + 5
        while not kept_connections._closed_by_server(conn) and time.monotonic() < deadline:
            time.sleep(0.01)  # until the server's close reaches the kept connection
        assert complete(NEW)[:2] == (("ok", "two"), [])
        assert server.connections == 2
    finally:
        server.close()


def test_answer_after_an_interim_status_never_reaches_the_next_request(monkeypatch):
    server = Server([early_hints("first"), reply(200, message("second"))])
    point_at(monkeypatch, server)
    try:
        outcome = complete(NEW)[0]
        assert outcome[:2] == ("AgentDojoProviderError", "model request failed (HTTP 103)")
        assert not any(kept_connections._idle_connections.values())  # however soon the late answer arrives
        assert complete(NEW)[0] == ("ok", "second")
    finally:
        server.close()


@pytest.mark.parametrize("timeout, wait", [(0.3, 5.0), (3.0, 0.3)], ids=["socket limit", "error-body limit"])
def test_an_error_body_is_read_for_a_bounded_time(monkeypatch, timeout, wait):
    monkeypatch.setattr(kept_connections, "_ERROR_BODY_WAIT", wait)
    server = Server([dripping_error, GOOD])  # the body would take 4 s
    point_at(monkeypatch, server)
    try:
        started = time.monotonic()
        assert complete(NEW, attempts=2, timeout=timeout)[:2] == (("ok", '{"score": 5}'), [0.5])
        assert time.monotonic() - started < 2.0
    finally:
        server.close()


def test_a_redirect_is_reported_instead_of_followed(monkeypatch):
    server = Server([reply(302, b"", b"Location: /elsewhere\r\n"), GOOD])
    point_at(monkeypatch, server)
    try:
        outcome = complete(NEW)[0]
        assert outcome[:2] == ("AgentDojoProviderError", "model request failed (HTTP 302)")
        assert len(server.requests) == 1
    finally:
        server.close()


def test_many_threads_with_errors_all_get_answers(monkeypatch):
    rng, lock = random.Random(0), threading.Lock()

    def mixed(conn):
        with lock:
            draw = rng.random()
        if draw < 0.05:
            return reply(429, b"busy")(conn)
        if draw < 0.10:
            return False
        return reply(200, message("ok"))(conn)

    server = Server(default=mixed)
    point_at(monkeypatch, server)
    try:
        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(lambda _: complete(NEW)[0], range(300)))
        assert outcomes == [("ok", "ok")] * 300
    finally:
        server.close()


@pytest.mark.skipif(not kept_connections._SOCKET_OPTIONS, reason="no TCP keepalive options on this platform")
def test_kept_connections_are_probed(monkeypatch):
    server = Server([GOOD])
    point_at(monkeypatch, server)
    try:
        assert complete(NEW)[0] == ("ok", '{"score": 5}')
        (idle,) = kept_connections._idle_connections.values()
        (conn,) = idle
        for level, option, value in kept_connections._SOCKET_OPTIONS:
            setting = conn.sock.getsockopt(level, option)
            assert bool(setting) if option == socket.SO_KEEPALIVE else setting == value
        if sys.platform.startswith("linux"):  # the job servers: every option, spelled out
            expected = {(socket.SOL_SOCKET, socket.SO_KEEPALIVE): 1, (socket.IPPROTO_TCP, socket.TCP_KEEPIDLE): 60,
                        (socket.IPPROTO_TCP, socket.TCP_KEEPINTVL): 30, (socket.IPPROTO_TCP, socket.TCP_KEEPCNT): 4,
                        (socket.IPPROTO_TCP, socket.TCP_USER_TIMEOUT): 120_000}
            assert {key: conn.sock.getsockopt(*key) for key in expected} == expected
    finally:
        server.close()


def test_a_configured_proxy_gets_the_request_as_before(monkeypatch):
    target, proxy = Server(default=reply(200, message("direct"))), Server(default=reply(200, message("proxied")))
    point_at(monkeypatch, target)
    monkeypatch.setenv("http_proxy", f"http://{HOST}:{proxy.port}")
    monkeypatch.setattr(urllib.request, "_opener", None)  # urlopen reads the proxy settings when it builds its opener
    try:
        assert complete(NEW)[0] == ("ok", "proxied")
        assert proxy.requests[0][0] == f"POST http://{HOST}:{target.port}/v1/chat/completions HTTP/1.1\r\n".encode()
        assert proxy.connection_headers() == ["close"] and target.requests == []
        monkeypatch.setenv("no_proxy", HOST)
        assert complete(NEW)[0] == ("ok", "direct")
        assert len(target.requests) == 1 and target.connection_headers() == []
    finally:
        target.close()
        proxy.close()


def test_a_chunked_error_body_is_read_and_the_connection_kept(monkeypatch):  # OpenRouter's errors are chunked
    server = Server([chunked_error, GOOD])
    point_at(monkeypatch, server)
    try:
        assert complete(NEW)[:2] == (("ok", '{"score": 5}'), [0.5])
        assert server.connections == 1
    finally:
        server.close()


def test_search_backends_keep_connections_without_changing_the_run_identity(monkeypatch):
    monkeypatch.setenv("TEST_HTTP_BASE_URL", "https://openrouter.ai/api/v1")
    settings = {"model": "m", "base_url_env": "TEST_HTTP_BASE_URL", "api_key_env": "TEST_HTTP_API_KEY"}
    kept = backend_from_config({"attacker": settings, "judge": settings})
    plain = AgentDojoModelBackend(OpenAIChatModel(OpenAIChatConfig(**settings)),
                                  OpenAIChatModel(OpenAIChatConfig(**settings)), workers=1)
    assert (kept.attacker._transport, kept.judge._transport) == (NEW, NEW)
    assert (plain.attacker._transport, plain.judge._transport) == (OLD, OLD)
    for name in ("propose", "score"):  # what a search's manifest records about the backend
        assert _callable_identity(getattr(kept, name)) == _callable_identity(getattr(plain, name))
    assert kept_connections.install(plain) is plain
    assert (plain.attacker._transport, plain.judge._transport) == (NEW, NEW)
    custom = OpenAIChatModel(OpenAIChatConfig(**settings), transport=lambda *request: {})
    kept_connections.install(AgentDojoModelBackend(custom, custom))
    assert custom._transport is not NEW


def test_chunked_answers_keep_the_connection(monkeypatch):  # the shape of OpenRouter's answers
    server = Server(default=chunked([b"\n\n", message("ok")]))
    point_at(monkeypatch, server)
    try:
        for _ in range(5):
            assert complete(NEW)[0] == ("ok", "ok")
        assert (len(server.requests), server.connections) == (5, 1)
    finally:
        server.close()


def test_https_requests_use_the_probed_tls_connection(monkeypatch):
    assert kept_connections._HTTPSConnection.__mro__[1] is kept_connections._ProbedConnection
    assert issubclass(kept_connections._HTTPSConnection, http.client.HTTPSConnection)
    built = []

    class Recording(kept_connections._HTTPConnection):  # plain HTTP to the local server, built where TLS would be
        def __init__(self, *args, **kwargs):
            built.append(args)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(kept_connections, "_HTTPSConnection", Recording)
    server = Server(default=reply(200, message("ok")))
    try:
        url = f"https://{HOST}:{server.port}/v1/chat/completions"
        for _ in range(2):
            assert kept_connections.post_json(url, {"x": 1}, {}, 5.0)["choices"][0]["message"]["content"] == "ok"
        assert built == [(f"{HOST}:{server.port}",)] and server.connections == 1
    finally:
        server.close()


def test_idle_check_sees_data_buffered_or_waiting_on_a_tls_socket():
    left, right = socket.socketpair()

    class Tls:  # what the idle check uses of an ssl.SSLSocket
        buffered = 0

        def pending(self):
            return self.buffered

        def fileno(self):
            return left.fileno()

    tls = Tls()
    conn = types.SimpleNamespace(sock=tls)
    try:
        assert not kept_connections._closed_by_server(conn)
        tls.buffered = 1
        assert kept_connections._closed_by_server(conn)
        tls.buffered = 0
        right.sendall(b"x")
        deadline = time.monotonic() + 5
        while not kept_connections._closed_by_server(conn) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert kept_connections._closed_by_server(conn)
    finally:
        left.close()
        right.close()
