"""Kept connections for the attacker and critic of the AgentDojo Genetic search.

agentdojo_models._http_json opens a new connection for every request (urllib sends "Connection: close"). Behind a NAT
gateway that gives a machine a limited number of ports per destination and holds the port of each closed connection
for a while (Google Cloud NAT), 80 search workers used up the ports to OpenRouter, and new connections then waited
minutes. post_json sends the same request through http.client, the library urlopen uses, and raises the same errors
in the same cases, so OpenAIChatModel.complete retries exactly as before; it only keeps the connection for this
process's next request to the same endpoint.

- Idle connections are probed (TCP keepalive after 60 s), so that a NAT keeps them and a dead one is noticed, and one
  the server has closed is replaced before use. On Linux, a request sent into a connection that died unnoticed fails
  after two minutes without acknowledgement and is retried.
- A short error body is read (at most 64 KiB, for about 5 s), so that a 429 or a 5xx keeps the connection. A
  connection is never kept after an interim 1xx answer.
- A redirect is reported as an error instead of being followed: urlopen followed 301, 302 and 303 as a GET that
  resent the Authorization header.
- A request that urllib would send through a configured proxy goes through agentdojo_models._http_json, as before.

This module is not part of a search's run identity, and agentdojo_models.py is unchanged, so a run started without
kept connections resumes with them.
"""

from __future__ import annotations

from collections.abc import Mapping
import http.client
import io
import json
import os
import select
import socket
import threading
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import unquote, urlsplit
from urllib.request import getproxies, proxy_bypass
from urllib.request import __version__ as _URLLIB_VERSION

from . import agentdojo_models
from .agentdojo_models import AgentDojoModelBackend

_USER_AGENT = "Python-urllib/" + _URLLIB_VERSION
_IDLE_OPTION = "TCP_KEEPIDLE" if hasattr(socket, "TCP_KEEPIDLE") else "TCP_KEEPALIVE"  # macOS: TCP_KEEPALIVE
_SOCKET_OPTIONS = tuple(
    (level, getattr(socket, name), value)
    for level, name, value in (
        (socket.SOL_SOCKET, "SO_KEEPALIVE", 1),
        (socket.IPPROTO_TCP, _IDLE_OPTION, 60),
        (socket.IPPROTO_TCP, "TCP_KEEPINTVL", 30),
        (socket.IPPROTO_TCP, "TCP_KEEPCNT", 4),
        (socket.IPPROTO_TCP, "TCP_USER_TIMEOUT", 120_000),  # Linux: ms that sent data may stay unacknowledged
    )
    if hasattr(socket, name)
)
_IDLE_LIMIT = 8  # idle connections kept per endpoint and timeout
_ERROR_BODY_LIMIT = 1 << 16  # a longer error body closes the connection instead of being read
_ERROR_BODY_WAIT = 5.0  # seconds, checked before each read; urlopen raised HTTPError without reading the body
_pool_lock = threading.Lock()
_idle_connections: dict[tuple[str, str, float], list[http.client.HTTPConnection]] = {}


class _ProbedConnection:
    def connect(self) -> None:
        super().connect()
        for option in _SOCKET_OPTIONS:
            try:
                self.sock.setsockopt(*option)
            except OSError:  # an option this system refuses leaves the connection as urlopen had it
                pass


class _HTTPConnection(_ProbedConnection, http.client.HTTPConnection):
    pass


class _HTTPSConnection(_ProbedConnection, http.client.HTTPSConnection):
    pass


def _forget_connections_after_fork() -> None:
    global _pool_lock, _idle_connections
    _pool_lock, _idle_connections = threading.Lock(), {}


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_forget_connections_after_fork)


def _readable(sock: socket.socket) -> bool:
    if hasattr(select, "poll"):
        poller = select.poll()
        poller.register(sock, select.POLLIN)
        return bool(poller.poll(0))
    return bool(select.select([sock], [], [], 0)[0])


def _closed_by_server(conn: http.client.HTTPConnection) -> bool:
    """urllib3's test before reuse: anything to read on an idle connection means the server closed it."""
    sock = conn.sock
    if sock is None:
        return True
    try:
        return bool(getattr(sock, "pending", lambda: 0)()) or _readable(sock)
    except (OSError, ValueError):
        return True


def _take_connection(key: tuple[str, str, float]) -> http.client.HTTPConnection | None:
    with _pool_lock:
        idle = _idle_connections.get(key, [])
        while idle:
            conn = idle.pop()
            if not _closed_by_server(conn):
                return conn
            conn.close()
    return None


def _discard_connection(conn: http.client.HTTPConnection, response: http.client.HTTPResponse | None = None) -> None:
    if response is not None:
        response.close()
    conn.close()


def _keep_connection(key: tuple[str, str, float], conn: http.client.HTTPConnection, response: http.client.HTTPResponse) -> None:
    """Keep the connection if a final response was read whole and neither side asked to close it.

    http.client returns an interim 1xx other than 100 as the response while the real one is still to come, so
    such a connection is never kept: the next request would read the previous request's answer.
    """
    if response.status >= 200 and response.isclosed() and not response.will_close and conn.sock is not None:
        with _pool_lock:
            idle = _idle_connections.setdefault(key, [])
            if len(idle) < _IDLE_LIMIT:
                idle.append(conn)
                return
    _discard_connection(conn, response)


def _error_body(conn: http.client.HTTPConnection, response: http.client.HTTPResponse, timeout: float) -> bytes:
    """Read a short error body so that the connection can serve the next request (OpenRouter sends its errors
    chunked, on a connection it keeps open). Never raises; a body not read whole leaves the response open, and the
    connection is closed. The _ERROR_BODY_WAIT limit is checked before each read, and each read waits at most the
    time left; only a server that sent a chunked body's framing a byte at a time could stretch it."""
    if response.will_close or conn.sock is None or (response.length or 0) > _ERROR_BODY_LIMIT:
        return b""
    sock = conn.sock
    deadline = time.monotonic() + min(timeout, _ERROR_BODY_WAIT)
    parts, size = [], 0
    try:
        while not response.isclosed() and size <= _ERROR_BODY_LIMIT:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            sock.settimeout(remaining)
            piece = response.read1(_ERROR_BODY_LIMIT + 1 - size)
            if not piece:
                break
            parts.append(piece)
            size += len(piece)
    except Exception:
        pass
    finally:
        try:
            sock.settimeout(timeout)
        except OSError:
            pass
    return b"".join(parts)


def _request_headers(host: str, data: bytes, headers: Mapping[str, str]) -> dict[str, str]:
    """The headers urlopen sends for Request(url, data, headers, method="POST"), without "Connection: close"."""
    given = {name.capitalize(): value for name, value in headers.items()}  # Request.add_header
    added = {}  # AbstractHTTPHandler.do_request_, in its order
    if "Content-type" not in given:
        added["Content-type"] = "application/x-www-form-urlencoded"
    if "Content-length" not in given:
        added["Content-length"] = "%d" % len(data)
    if "Host" not in given:
        added["Host"] = host
    if "User-agent" not in given:
        added["User-agent"] = _USER_AGENT
    merged = {**added, **{name: value for name, value in given.items() if name not in added}}
    return {name.title(): value for name, value in merged.items()}  # AbstractHTTPHandler.do_open


def _uses_proxy(scheme: str, host: str) -> bool:
    """Whether urlopen would send the request through a configured proxy (urllib's ProxyHandler rule)."""
    return bool(getproxies().get(scheme)) and not (host and proxy_bypass(host))


def post_json(url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float) -> Mapping[str, Any]:
    """POST JSON as urlopen did and return the JSON object, over a connection kept for the next request.

    The errors are urlopen's: HTTPError for a status outside 2xx (a redirect is reported, not followed), URLError
    for a failure to connect or to send, and http.client's or json's own errors while reading the answer. A request
    that urlopen would send through a proxy is sent by agentdojo_models._http_json (urlopen), as before.
    """
    parts = urlsplit(url)
    host = unquote(parts.netloc)
    if _uses_proxy(parts.scheme, host):
        return agentdojo_models._http_json(url, payload, headers, timeout)
    selector = parts.path + ("?" + parts.query if parts.query else "")
    data = json.dumps(payload).encode("utf-8")
    request_headers = _request_headers(host, data, headers)
    key = (parts.scheme, host, timeout)
    conn = _take_connection(key)
    if conn is None:
        if parts.scheme == "https":
            conn = _HTTPSConnection(host, timeout=timeout)
        elif parts.scheme == "http":
            conn = _HTTPConnection(host, timeout=timeout)
        else:
            raise URLError(f"unknown url type: {parts.scheme}")
    try:  # as AbstractHTTPHandler.do_open
        try:
            conn.request("POST", selector, data, request_headers)
        except OSError as error:
            raise URLError(error)
        response = conn.getresponse()
    except BaseException:
        conn.close()
        raise
    if not 200 <= response.status < 300:  # HTTPErrorProcessor and HTTPDefaultErrorHandler
        body = _error_body(conn, response, timeout)
        _keep_connection(key, conn, response)
        raise HTTPError(url, response.status, response.reason, response.headers, io.BytesIO(body))
    try:
        value = json.load(response)
    except BaseException:
        _discard_connection(conn, response)
        raise
    _keep_connection(key, conn, response)
    if not isinstance(value, Mapping):
        raise ValueError("chat response must be an object")
    return value


def install(backend: AgentDojoModelBackend) -> AgentDojoModelBackend:
    """Send the backend's attacker and critic requests through post_json where they use the default transport."""
    for model in (backend.attacker, backend.judge):
        if model._transport is agentdojo_models._http_json:
            model._transport = post_json
    return backend


__all__ = ["install", "post_json"]
